import os
from typing import List, Tuple

from ..config import GRID, STUDY_AREA, PATHS
from ..utils import warp_to_grid, get_logger


logger = get_logger(__name__)


def harmonize_inputs_to_grid(input_paths: List[str], out_dir: str = None) -> List[str]:
    """Reproject and resample inputs to the common grid."""
    if out_dir is None:
        out_dir = PATHS.processed_dir
    os.makedirs(out_dir, exist_ok=True)

    outputs: List[str] = []
    for path in input_paths:
        base = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(out_dir, f"{base}_grid.tif")
        logger.info(f"Harmonizing {path} -> {out_path}")
        try:
            warp_to_grid(
                src_path=path,
                dst_path=out_path,
                target_crs=GRID.target_crs,
                resolution_m=GRID.target_resolution_m,
                bbox_wgs84=STUDY_AREA.bbox_wgs84,
            )
            outputs.append(out_path)
        except Exception as e:
            logger.error(f"Failed to harmonize {path}: {e}")
    return outputs


