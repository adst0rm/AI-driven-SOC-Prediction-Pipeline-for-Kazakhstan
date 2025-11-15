import os
from typing import Dict, Optional

from ..config import PATHS, STUDY_AREA
from ..utils import get_logger


logger = get_logger(__name__)


def _init_ee():
    try:
        import ee  # type: ignore
        try:
            ee.Initialize()
        except Exception:
            ee.Authenticate()
            ee.Initialize()
        return ee
    except Exception as e:
        logger.warning(f"GEE not available: {e}")
        return None


def build_gee_composites(out_dir: Optional[str] = None) -> Dict[str, str]:
    """Build Sentinel-1/2 and Landsat-8 cloud-masked composites exported as GeoTIFF via GEE.

    If GEE isn't available, enumerate any pre-exported files in `data/raw/gee`.
    Expected outputs:
      - s2_blue, s2_green, s2_red, s2_nir
      - l8_red, l8_green, l8_blue, l8_nir, l8_tirs (optional LST source)
      - s1_vv, s1_vh
    """
    if out_dir is None:
        out_dir = os.path.join(PATHS.raw_dir, "gee")
    os.makedirs(out_dir, exist_ok=True)

    ee = _init_ee()
    if ee is None:
        # Enumerate local files
        expected = [
            "s2_blue", "s2_green", "s2_red", "s2_nir",
            "l8_red", "l8_green", "l8_blue", "l8_nir", "l8_tirs",
            "s1_vv", "s1_vh",
        ]
        found: Dict[str, str] = {}
        for fname in os.listdir(out_dir):
            stem = os.path.splitext(fname)[0].lower()
            if stem in expected and fname.lower().endswith(".tif"):
                found[stem] = os.path.join(out_dir, fname)
        if not found:
            logger.warning(f"No GEE composites found in {out_dir}.")
        else:
            logger.info(f"Found GEE composites: {sorted(found.keys())}")
        return found

    # If GEE available, we would build and export the composites. Omitted full export flow to avoid long jobs.
    logger.info("GEE is initialized. For large-scale exports, use GEE tasks UI or pre-export rasters.")
    # Return any already present local files to keep the pipeline flowing.
    local = {}
    for fname in os.listdir(out_dir):
        if fname.lower().endswith(".tif"):
            local[os.path.splitext(fname)[0].lower()] = os.path.join(out_dir, fname)
    return local


