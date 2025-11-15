import os
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import rasterio

from sklearn.inspection import permutation_importance

from ..config import PATHS
from ..utils import get_logger, save_dataframe_csv, infer_feature_names_from_stack, write_raster


logger = get_logger(__name__)


def evaluate_models_and_save(results: Dict[str, Dict[str, Any]]) -> str:
    """Save a summary CSV of model metrics (already saved in train). Return path."""
    rows = []
    for k, v in results.items():
        m = v["metrics"]
        rows.append({"model": k, "algo": v["algo"], "scenario": v["scenario"], "r2": m["r2"], "rmse": m["rmse"], "mae": m["mae"]})
    df = pd.DataFrame(rows).sort_values(by="r2", ascending=False)
    path = os.path.join(PATHS.outputs_dir, "metrics_summary.csv")
    save_dataframe_csv(df, path)
    return path


def _pick_best_integrated_rf(results: Dict[str, Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    best_key = None
    best_val = None
    best_r2 = -1e9
    for k, v in results.items():
        if v["algo"] != "rf" or v["scenario"] != "integrated":
            continue
        r2 = v["metrics"]["r2"]
        if r2 > best_r2:
            best_r2 = r2
            best_key = k
            best_val = v
    if best_key is None:
        # Fallback: best overall
        for k, v in results.items():
            r2 = v["metrics"]["r2"]
            if r2 > best_r2:
                best_r2 = r2
                best_key = k
                best_val = v
    assert best_key is not None and best_val is not None
    return best_key, best_val


def permutation_importance_report(results: Dict[str, Dict[str, Any]], X_test: np.ndarray, y_test: np.ndarray, feature_names: List[str]) -> str:
    """Compute permutation importance for the best integrated model (prefer RF)."""
    best_key, best = _pick_best_integrated_rf(results)
    model = best["model"]
    logger.info(f"Computing permutation importance for best model: {best_key}")
    r = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
    imp_df = pd.DataFrame({"feature": feature_names, "importance_mean": r.importances_mean, "importance_std": r.importances_std})
    imp_df = imp_df.sort_values(by="importance_mean", ascending=False)
    out_path = os.path.join(PATHS.outputs_dir, "best_model_permutation_importance.csv")
    save_dataframe_csv(imp_df, out_path)
    return out_path


def apply_model_to_stack(model: Any, stack_path: str, out_pred_path: str, out_std_path: str = None) -> Tuple[str, str]:
    """Apply a trained model to a covariate stack GeoTIFF. If model is RF, also compute std."""
    with rasterio.open(stack_path) as src:
        profile = src.profile.copy()
        # Read by chunks to control memory if needed; here read all
        X = src.read().astype(np.float32)  # bands, H, W
        bands, height, width = X.shape
        X2 = X.reshape(bands, -1).T  # N, bands

    y_pred = model.predict(X2).reshape(height, width).astype(np.float32)
    profile.update({"count": 1, "dtype": "float32"})
    write_raster(out_pred_path, y_pred[np.newaxis, :, :], profile)

    out_std = None
    if out_std_path is not None:
        try:
            # If RF: std across trees
            trees = getattr(model, "estimators_", None)
            if trees is not None:
                preds = np.stack([t.predict(X2) for t in trees], axis=0)  # n_trees, N
                std_map = preds.std(axis=0).reshape(height, width).astype(np.float32)
                write_raster(out_std_path, std_map[np.newaxis, :, :], profile)
                out_std = out_std_path
        except Exception:
            pass
    return out_pred_path, out_std


