import os
from typing import Dict, Optional

from ..config import PATHS
from ..utils import get_logger


logger = get_logger(__name__)


def download_worldclim_bioclim(out_dir: Optional[str] = None) -> Dict[str, str]:
    """Enumerate or download WorldClim v2.1 bioclimatic rasters. Placeholder enumerator.

    Place bioclim GeoTIFFs in `data/raw/worldclim`. Returned dict key format: 'clim_bio01'..
    """
    if out_dir is None:
        out_dir = os.path.join(PATHS.raw_dir, "worldclim")
    os.makedirs(out_dir, exist_ok=True)

    found: Dict[str, str] = {}
    for fname in os.listdir(out_dir):
        low = fname.lower()
        if not low.endswith(".tif"):
            continue
        # Look for bioXX pattern
        for i in range(1, 20):
            tag = f"bio{str(i).zfill(2)}"
            if tag in low:
                found[f"clim_{tag}"] = os.path.join(out_dir, fname)
    if not found:
        logger.warning(f"No WorldClim bioclim rasters found in {out_dir}.")
    else:
        logger.info(f"Found WorldClim bioclim layers: {len(found)}")
    return found


def download_era5_evapotranspiration(out_dir: Optional[str] = None) -> Dict[str, str]:
    """Enumerate ERA5 evapotranspiration rasters. Placeholder enumerator.

    Place rasters in `data/raw/era5`. Return key 'era5_et'.
    """
    if out_dir is None:
        out_dir = os.path.join(PATHS.raw_dir, "era5")
    os.makedirs(out_dir, exist_ok=True)

    for fname in os.listdir(out_dir):
        if fname.lower().endswith(".tif"):
            logger.info(f"Found ERA5 ET: {fname}")
            return {"era5_et": os.path.join(out_dir, fname)}
    logger.warning(f"No ERA5 ET raster found in {out_dir}.")
    return {}


