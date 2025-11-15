from dataclasses import dataclass
from typing import Dict, List, Tuple, Any
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold, train_test_split, RandomizedSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from ..config import TRAINING, PATHS, FEATURE_GROUPS
from ..utils import get_logger, save_dataframe_csv
from .mlp_wrapper import build_mlp_regressor


logger = get_logger(__name__)


def _r2_rmse_mae(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def _bin_for_stratification(y: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Return stratification bins for a continuous target."""
    quantiles = np.linspace(0, 1, n_bins + 1)
    bins = np.unique(np.quantile(y, quantiles))
    # Ensure strictly increasing
    bins = np.unique(bins)
    labels = np.digitize(y, bins=bins[1:-1], right=True)
    return labels


def _select_features_by_prefix(columns: List[str], prefixes: Tuple[str, ...]) -> List[str]:
    sel = []
    for c in columns:
        if any(c.startswith(p) for p in prefixes):
            sel.append(c)
    return sel


def _scenario_feature_sets(columns: List[str]) -> Dict[str, List[str]]:
    soil = _select_features_by_prefix(columns, FEATURE_GROUPS.soil_prefixes)
    climate = _select_features_by_prefix(columns, FEATURE_GROUPS.climate_prefixes)
    rs_topo = _select_features_by_prefix(columns, FEATURE_GROUPS.rs_topo_prefixes)
    integrated = soil + climate + rs_topo
    return {
        "soil": soil,
        "climate": climate,
        "rs_topo": rs_topo,
        "integrated": integrated,
    }


def _train_dt(X: np.ndarray, y: np.ndarray) -> Any:
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("model", DecisionTreeRegressor(random_state=TRAINING.random_seed)),
        ]
    )
    param_dist = {
        "model__max_depth": [5, 10, 20, None],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 5, 10],
    }
    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=20,
        cv=KFold(n_splits=TRAINING.k_folds, shuffle=True, random_state=TRAINING.random_seed),
        n_jobs=TRAINING.n_jobs,
        scoring="neg_mean_squared_error",
        random_state=TRAINING.random_seed,
        verbose=0,
    )
    search.fit(X, y)
    return search.best_estimator_


def _train_rf(X: np.ndarray, y: np.ndarray) -> Any:
    model = RandomForestRegressor(random_state=TRAINING.random_seed, n_jobs=TRAINING.n_jobs)
    param_dist = {
        "n_estimators": [200, 400, 800],
        "max_depth": [None, 20, 40],
        "max_features": ["sqrt", 0.3, 0.5, 0.7],
        "min_samples_leaf": [1, 2, 4],
    }
    search = RandomizedSearchCV(
        model,
        param_distributions=param_dist,
        n_iter=20,
        cv=KFold(n_splits=TRAINING.k_folds, shuffle=True, random_state=TRAINING.random_seed),
        n_jobs=TRAINING.n_jobs,
        scoring="neg_mean_squared_error",
        random_state=TRAINING.random_seed,
        verbose=0,
    )
    search.fit(X, y)
    return search.best_estimator_


def _train_mlp(X: np.ndarray, y: np.ndarray) -> Any:
    import tensorflow as tf  # type: ignore
    from tensorflow.keras.wrappers.scikit_learn import KerasRegressor  # type: ignore

    def builder(hidden1=256, hidden2=128, dropout=0.1, lr=1e-3):
        return build_mlp_regressor(input_dim=X.shape[1], hidden_layers=(hidden1, hidden2), dropout_rate=dropout, learning_rate=lr)

    reg = KerasRegressor(build_fn=builder, epochs=50, batch_size=256, verbose=0)
    param_dist = {
        "hidden1": [128, 256, 512],
        "hidden2": [64, 128, 256],
        "dropout": [0.0, 0.1, 0.2],
        "lr": [1e-4, 5e-4, 1e-3],
        "epochs": [40, 60, 80],
        "batch_size": [128, 256, 512],
    }
    search = RandomizedSearchCV(
        reg,
        param_distributions=param_dist,
        n_iter=10,
        cv=KFold(n_splits=TRAINING.k_folds, shuffle=True, random_state=TRAINING.random_seed),
        n_jobs=1,  # TF doesn't like multi-process by default
        scoring="neg_mean_squared_error",
        random_state=TRAINING.random_seed,
        verbose=0,
    )
    search.fit(X, y)
    return search.best_estimator_


def train_and_select_models(df: pd.DataFrame, feature_cols: List[str], target_col: str) -> Dict[str, Dict[str, Any]]:
    """Train DT/RF/MLP across 4 scenarios; evaluate on holdout test set, return models and metrics."""
    # Split
    y_bins = _bin_for_stratification(df[target_col].values, n_bins=10)
    df_train, df_test = train_test_split(
        df, test_size=TRAINING.test_size, random_state=TRAINING.random_seed, stratify=y_bins
    )
    df_train, df_val = train_test_split(
        df_train, test_size=TRAINING.val_size / (1.0 - TRAINING.test_size), random_state=TRAINING.random_seed
    )

    # Scenario features
    scenarios = _scenario_feature_sets(feature_cols)

    results: Dict[str, Dict[str, Any]] = {}
    for algo in ["dt", "rf", "mlp"]:
        for scen_name, cols in scenarios.items():
            if not cols:
                logger.warning(f"Scenario {scen_name} has no features; skipping for {algo}.")
                continue
            X_train = df_train[cols].values
            y_train = df_train[target_col].values
            X_test = df_test[cols].values
            y_test = df_test[target_col].values

            logger.info(f"Training {algo.upper()} on scenario '{scen_name}' with {len(cols)} features ...")
            if algo == "dt":
                model = _train_dt(X_train, y_train)
                y_pred = model.predict(X_test)
            elif algo == "rf":
                model = _train_rf(X_train, y_train)
                y_pred = model.predict(X_test)
            else:
                model = _train_mlp(X_train, y_train)
                y_pred = model.predict(X_test).reshape(-1)

            metrics = _r2_rmse_mae(y_test, y_pred)
            key = f"{algo}_{scen_name}"
            results[key] = {
                "model": model,
                "scenario": scen_name,
                "algo": algo,
                "metrics": metrics,
                "features": cols,
            }
            logger.info(f"{key} -> R2={metrics['r2']:.3f}, RMSE={metrics['rmse']:.3f}, MAE={metrics['mae']:.3f}")

    # Save summary
    summary_rows = []
    for k, v in results.items():
        m = v["metrics"]
        summary_rows.append({"model": k, "algo": v["algo"], "scenario": v["scenario"], "r2": m["r2"], "rmse": m["rmse"], "mae": m["mae"]})
    summary_df = pd.DataFrame(summary_rows).sort_values(by=["r2"], ascending=False)
    save_dataframe_csv(summary_df, os.path.join(PATHS.outputs_dir, "metrics_summary.csv"))

    return results


