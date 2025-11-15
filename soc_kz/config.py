import os
from dataclasses import dataclass
from typing import Tuple, List


@dataclass(frozen=True)
class StudyArea:
    """Kazakhstan bounding box in WGS84 (min_lon, min_lat, max_lon, max_lat)."""
    bbox_wgs84: Tuple[float, float, float, float] = (46.5, 40.6, 87.3, 55.4)


@dataclass(frozen=True)
class Grid:
    """Common grid definition: CRS and pixel size."""
    target_crs: str = "EPSG:3857"  # meters
    target_resolution_m: int = 250


@dataclass(frozen=True)
class Paths:
    root: str = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir: str = os.path.join(root, "data")
    raw_dir: str = os.path.join(data_dir, "raw")
    processed_dir: str = os.path.join(data_dir, "processed")
    stacks_dir: str = os.path.join(data_dir, "stacks")
    models_dir: str = os.path.join(root, "models")
    outputs_dir: str = os.path.join(root, "outputs")
    logs_dir: str = os.path.join(root, "logs")


@dataclass(frozen=True)
class Training:
    random_seed: int = 42
    n_jobs: int = -1
    k_folds: int = 10
    test_size: float = 0.15
    val_size: float = 0.15


@dataclass(frozen=True)
class FeaturesGroups:
    """Feature group names used in scenarios; band naming will follow these prefixes."""
    soil_prefixes: Tuple[str, ...] = ("soil_",)
    climate_prefixes: Tuple[str, ...] = ("clim_", "era5_")
    rs_topo_prefixes: Tuple[str, ...] = ("s2_", "l8_", "s1_", "dem_", "topo_", "idx_")


STUDY_AREA = StudyArea()
GRID = Grid()
PATHS = Paths()
TRAINING = Training()
FEATURE_GROUPS = FeaturesGroups()


def ensure_directories() -> List[str]:
    """Create required directories if missing. Returns created or existing paths."""
    dirs = [
        PATHS.data_dir,
        PATHS.raw_dir,
        PATHS.processed_dir,
        PATHS.stacks_dir,
        PATHS.models_dir,
        PATHS.outputs_dir,
        PATHS.logs_dir,
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    return dirs


# Ensure directories on import for smoother UX
ensure_directories()


