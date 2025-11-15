import os
from typing import List, Dict, Optional

from ..config import PATHS
from ..utils import get_logger


logger = get_logger(__name__)


def download_soilgrids_layers(out_dir: Optional[str] = None) -> Dict[str, str]:
    """Placeholder for SoilGrids 2.0 download of key layers for SOC modeling.

    Returns a dict of layer_name -> local_path. If you've pre-downloaded layers,
    place them in `data/raw/soilgrids` and this function will simply enumerate them.
    Expected filenames contain these substrings:
      - clay, silt, sand, bdod (bulk density), phh2o, soc (baseline)
    """
    if out_dir is None:
        out_dir = os.path.join(PATHS.raw_dir, "soilgrids")
    os.makedirs(out_dir, exist_ok=True)

    # Network download is not implemented to avoid throttling; enumerate local files
    expected_keys = ["clay", "silt", "sand", "bdod", "phh2o", "soc"]
    found: Dict[str, str] = {}
    for fname in os.listdir(out_dir):
        low = fname.lower()
        if not low.endswith(".tif"):
            continue
        for key in expected_keys:
            if key in low and key not in found:
                found[key] = os.path.join(out_dir, fname)

    if len(found) < len(expected_keys):
        missing = [k for k in expected_keys if k not in found]
        logger.warning(f"Missing SoilGrids layers in {out_dir}: {missing}")
    else:
        logger.info(f"Found SoilGrids layers: {sorted(found.keys())}")

    return found


