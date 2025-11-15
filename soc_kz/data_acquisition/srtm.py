import os
from typing import Optional

from ..config import PATHS
from ..utils import get_logger


logger = get_logger(__name__)


def download_srtm_dem(out_dir: Optional[str] = None) -> Optional[str]:
    """Enumerate SRTM DEM (30 m). Place in `data/raw/srtm` and return its path."""
    if out_dir is None:
        out_dir = os.path.join(PATHS.raw_dir, "srtm")
    os.makedirs(out_dir, exist_ok=True)

    for fname in os.listdir(out_dir):
        if fname.lower().endswith(".tif"):
            path = os.path.join(out_dir, fname)
            logger.info(f"Found SRTM DEM: {path}")
            return path
    logger.warning(f"No SRTM DEM found in {out_dir}.")
    return None


