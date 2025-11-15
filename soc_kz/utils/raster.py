from typing import Tuple, List, Optional
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling, calculate_default_transform, transform_bounds
from rasterio.enums import Resampling as ResamplingEnum


def read_raster(path: str) -> Tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read()
        profile = src.profile.copy()
    return arr, profile


def write_raster(path: str, array: np.ndarray, profile: dict) -> str:
    meta = profile.copy()
    meta.update(
        {
            "count": array.shape[0],
            "dtype": array.dtype,
            "compress": "deflate",
            "tiled": True,
            "predictor": 2 if np.issubdtype(array.dtype, np.floating) else 1,
        }
    )
    with rasterio.open(path, "w", **meta) as dst:
        dst.write(array)
    return path


def _compute_grid_from_bbox(target_crs: str, resolution_m: float, bbox_wgs84: Tuple[float, float, float, float]):
    """Return (dst_transform, width, height, dst_bounds) for requested grid."""
    minx, miny, maxx, maxy = bbox_wgs84
    dst_bounds = transform_bounds("EPSG:4326", target_crs, minx, miny, maxx, maxy, densify_pts=21)
    left, bottom, right, top = dst_bounds
    width = int(np.ceil((right - left) / resolution_m))
    height = int(np.ceil((top - bottom) / resolution_m))
    transform = from_origin(left, top, resolution_m, resolution_m)
    return transform, width, height, dst_bounds


def warp_to_grid(
    src_path: str,
    dst_path: str,
    target_crs: str,
    resolution_m: float,
    bbox_wgs84: Tuple[float, float, float, float],
    resampling: ResamplingEnum = Resampling.bilinear,
    dst_nodata: Optional[float] = None,
):
    """Reproject, resample, and crop a raster to a common grid."""
    with rasterio.open(src_path) as src:
        dst_transform, width, height, _ = _compute_grid_from_bbox(target_crs, resolution_m, bbox_wgs84)
        dst_profile = src.profile.copy()
        dst_profile.update(
            {
                "crs": target_crs,
                "transform": dst_transform,
                "width": width,
                "height": height,
            }
        )
        if dst_nodata is not None:
            dst_profile["nodata"] = dst_nodata

        dst = np.zeros((src.count, height, width), dtype=src.dtypes[0])
        for b in range(1, src.count + 1):
            reproject(
                source=rasterio.band(src, b),
                destination=dst[b - 1],
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=target_crs,
                resampling=resampling,
                dst_nodata=dst_profile.get("nodata", None),
            )

    return write_raster(dst_path, dst, dst_profile)


def stack_arrays_to_tiff(band_arrays: List[np.ndarray], template_profile: dict, out_path: str, band_names: Optional[List[str]] = None) -> str:
    """Stack 2D arrays (same shape) into a multi-band GeoTIFF based on a template profile."""
    assert len(band_arrays) > 0, "No arrays provided to stack."
    height, width = band_arrays[0].shape
    for arr in band_arrays:
        assert arr.shape == (height, width), "All arrays must have the same shape."
    stack = np.stack(band_arrays, axis=0)

    profile = template_profile.copy()
    profile.update({"count": stack.shape[0], "dtype": stack.dtype})
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(stack)
        if band_names and len(band_names) == stack.shape[0]:
            for idx, name in enumerate(band_names, start=1):
                dst.set_band_description(idx, name)
    return out_path


def infer_feature_names_from_stack(stack_path: str) -> List[str]:
    with rasterio.open(stack_path) as src:
        names = []
        for i in range(1, src.count + 1):
            desc = src.descriptions[i - 1]
            names.append(desc if desc else f"band_{i}")
    return names


