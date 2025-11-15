import argparse
import os
from typing import List, Dict
import numpy as np
import pandas as pd
import rasterio

from .config import PATHS, STUDY_AREA, GRID, TRAINING
from .utils import get_logger, save_dataframe_csv, infer_feature_names_from_stack, stack_arrays_to_tiff
from .data_acquisition import (
    download_soilgrids_layers,
    download_worldclim_bioclim,
    download_era5_evapotranspiration,
    download_srtm_dem,
    build_gee_composites,
)
from .processing import harmonize_inputs_to_grid
from .features import compute_ndvi, compute_evi, compute_savi, compute_slope_aspect_curvature
from .modeling import train_and_select_models
from .modeling.evaluation import evaluate_models_and_save, permutation_importance_report, apply_model_to_stack


logger = get_logger(__name__)


def _collect_raw_inputs() -> Dict[str, str]:
    layers = {}
    layers.update(download_soilgrids_layers())
    layers.update(download_worldclim_bioclim())
    layers.update(download_era5_evapotranspiration())
    srtm = download_srtm_dem()
    if srtm:
        layers["srtm_dem"] = srtm
    layers.update(build_gee_composites())
    return layers


def _harmonize_all(raw_layers: Dict[str, str]) -> Dict[str, str]:
    paths = list(raw_layers.values())
    harmonized = harmonize_inputs_to_grid(paths, out_dir=PATHS.processed_dir)
    # Map back by guessing keys from filenames
    keyed = {}
    for h in harmonized:
        k = os.path.splitext(os.path.basename(h))[0].replace("_grid", "").lower()
        keyed[k] = h
    return keyed


def _build_stack_and_table(h_layers: Dict[str, str]) -> str:
    """From harmonized rasters, compute indices and stack to a covariate GeoTIFF."""
    # Mandatory pieces
    required = ["soc", "bdod", "clay", "silt", "sand"]
    for r in required:
        if not any(r in k for k in h_layers.keys()):
            logger.warning(f"Missing expected SoilGrids layer: {r}")

    # Use Sentinel-2 bands for indices if available
    s2_red = h_layers.get("s2_red")
    s2_nir = h_layers.get("s2_nir")
    s2_blue = h_layers.get("s2_blue")
    l8_tirs = h_layers.get("l8_tirs")  # optional LST source
    s1_vv = h_layers.get("s1_vv")
    s1_vh = h_layers.get("s1_vh")
    dem_path = h_layers.get("srtm_dem")

    # Start with existing harmonized continuous covariates
    band_arrays = []
    band_names = []

    def add_band(path: str, name: str):
        if path and os.path.exists(path):
            with rasterio.open(path) as src:
                band_arrays.append(src.read(1).astype(np.float32))
                band_names.append(name)
        else:
            logger.warning(f"Covariate missing: {name}")

    # Soil
    for key in list(h_layers.keys()):
        if "soc" in key:
            soc_path = h_layers[key]
            add_band(soc_path, "target_soc")
            break
    for pref in ["bdod", "clay", "silt", "sand", "phh2o"]:
        for k, v in h_layers.items():
            if k.startswith(pref):
                add_band(v, f"soil_{pref}")
                break

    # Climate
    for k, v in h_layers.items():
        if k.startswith("clim_bio"):
            add_band(v, f"clim_{k.split('_')[-1]}")
    if "era5_et" in h_layers:
        add_band(h_layers["era5_et"], "era5_et")

    # RS
    if s2_red and s2_nir:
        with rasterio.open(s2_red) as r, rasterio.open(s2_nir) as n:
            red = r.read(1).astype(np.float32)
            nir = n.read(1).astype(np.float32)
            ndvi = compute_ndvi(red, nir)
            savi = compute_savi(red, nir)
            band_arrays.extend([ndvi, savi])
            band_names.extend(["idx_ndvi", "idx_savi"])
            if s2_blue:
                with rasterio.open(s2_blue) as b:
                    blue = b.read(1).astype(np.float32)
                    evi = compute_evi(blue, red, nir)
                    band_arrays.append(evi)
                    band_names.append("idx_evi")
    if l8_tirs:
        add_band(l8_tirs, "l8_tirs")
    if s1_vv:
        add_band(s1_vv, "s1_vv")
    if s1_vh:
        add_band(s1_vh, "s1_vh")

    # Topo
    if dem_path and os.path.exists(dem_path):
        with rasterio.open(dem_path) as src:
            dem = src.read(1).astype(np.float32)
            # pixel size in target CRS meters
            px = GRID.target_resolution_m
            slope, aspect, plan_c, profile_c = compute_slope_aspect_curvature(dem, px)
            band_arrays.extend([dem, slope, aspect, plan_c, profile_c])
            band_names.extend(["dem_elev", "topo_slope", "topo_aspect", "topo_plan_curv", "topo_profile_curv"])

    # Build stack
    if not band_arrays:
        raise RuntimeError("No covariate arrays available to build stack.")
    # Use profile from the first added band
    with rasterio.open(h_layers[next(iter(h_layers))]) as template:
        profile = template.profile.copy()
        profile.update({"count": 1, "dtype": "float32"})
    stack_path = os.path.join(PATHS.stacks_dir, "covariates_stack.tif")
    stack_arrays_to_tiff(band_arrays, profile, stack_path, band_names=band_names)
    logger.info(f"Saved covariate stack: {stack_path} with {len(band_names)} bands.")
    return stack_path


def _stack_to_dataframe(stack_path: str) -> pd.DataFrame:
    """Convert stack to a 2D dataframe, separating target from predictors by name."""
    with rasterio.open(stack_path) as src:
        arr = src.read().astype(np.float32)  # B,H,W
        bands, height, width = arr.shape
        X = arr.reshape(bands, -1).T  # N, B
        names = infer_feature_names_from_stack(stack_path)
    df = pd.DataFrame(X, columns=names)
    # Drop nodata rows
    df = df.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    return df


def _feature_management(df: pd.DataFrame) -> (pd.DataFrame, List[str], str):
    """Correlation filtering and standardization. Returns df_final, feature_cols, target_col."""
    assert "target_soc" in df.columns, "Stack must include 'target_soc' for supervised learning."
    target_col = "target_soc"
    feature_cols = [c for c in df.columns if c != target_col]
    # Correlation filter
    corr = df[feature_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.85)]
    kept = [c for c in feature_cols if c not in to_drop]
    logger.info(f"Correlation filter removed {len(to_drop)} features; kept {len(kept)}.")
    # Standardization
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    df_scaled = df.copy()
    df_scaled[kept] = scaler.fit_transform(df_scaled[kept])
    return df_scaled[[target_col] + kept], kept, target_col


def run_pipeline(args: argparse.Namespace):
    if args.acquire or args.run_all:
        logger.info("Acquisition stage")
        raw_layers = _collect_raw_inputs()
        logger.info(f"Acquired/enumerated {len(raw_layers)} raw layers.")
    else:
        raw_layers = _collect_raw_inputs()

    if args.harmonize or args.run_all:
        logger.info("Harmonization stage")
        h_layers = _harmonize_all(raw_layers)
    else:
        h_layers = _harmonize_all(raw_layers)

    if args.features or args.run_all:
        logger.info("Feature/stack stage")
        stack_path = _build_stack_and_table(h_layers)
    else:
        stack_path = os.path.join(PATHS.stacks_dir, "covariates_stack.tif")
        if not os.path.exists(stack_path):
            stack_path = _build_stack_and_table(h_layers)

    df = _stack_to_dataframe(stack_path)
    df_final, feature_cols, target_col = _feature_management(df)

    if args.train or args.run_all:
        logger.info("Training stage")
        results = train_and_select_models(df_final, feature_cols, target_col)
        metrics_path = evaluate_models_and_save(results)
        # Permutation importance for best integrated model (prefer RF)
        # Recreate test split deterministically to compute importance on test subset
        from sklearn.model_selection import train_test_split
        from .modeling.evaluation import _pick_best_integrated_rf
        y_bins = pd.qcut(df_final[target_col], q=10, duplicates="drop", labels=False)
        df_tr, df_te = train_test_split(
            df_final, test_size=TRAINING.test_size, random_state=TRAINING.random_seed, stratify=y_bins
        )
        best_key, best = _pick_best_integrated_rf(results)
        feat_names = best["features"]
        X_test = df_te[feat_names].values
        y_test = df_te[target_col].values
        permutation_importance_report(results, X_test, y_test, feat_names)
        # Save models if needed (pickle RF/DT; Keras saved via its API). To keep concise, skip here.
    else:
        results = {}

    if args.apply or args.run_all:
        # Try to find best RF integrated model in results; otherwise skip
        from .modeling.evaluation import _pick_best_integrated_rf
        if not results:
            logger.warning("No trained models in memory; re-running training for application.")
            results = train_and_select_models(df_final, feature_cols, target_col)
        best_key, best = _pick_best_integrated_rf(results)
        model = best["model"]
        pred_path = os.path.join(PATHS.outputs_dir, "soc_prediction.tif")
        std_path = os.path.join(PATHS.outputs_dir, "soc_prediction_std.tif")
        apply_model_to_stack(model, stack_path, pred_path, std_path)
        logger.info(f"Saved prediction to {pred_path} and std to {std_path}")


def main():
    parser = argparse.ArgumentParser(description="SOC Prediction Pipeline for Kazakhstan")
    parser.add_argument("--run-all", action="store_true", help="Run all stages")
    parser.add_argument("--acquire", action="store_true", help="Run data acquisition")
    parser.add_argument("--harmonize", action="store_true", help="Run raster harmonization")
    parser.add_argument("--features", action="store_true", help="Build features and covariate stack")
    parser.add_argument("--train", action="store_true", help="Train models and evaluate")
    parser.add_argument("--apply", action="store_true", help="Apply best model to full stack and export GeoTIFFs")

    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()


