from typing import Tuple
import numpy as np


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = np.where(b == 0, np.nan, b)
    return a / denom


def compute_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Normalized Difference Vegetation Index."""
    return _safe_div(nir - red, nir + red).astype(np.float32)


def compute_evi(blue: np.ndarray, red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Enhanced Vegetation Index; constants per standard formulation."""
    G, C1, C2, L = 2.5, 6.0, 7.5, 1.0
    return (G * (nir - red) / (nir + C1 * red - C2 * blue + L)).astype(np.float32)


def compute_savi(red: np.ndarray, nir: np.ndarray, L: float = 0.5) -> np.ndarray:
    """Soil-Adjusted Vegetation Index."""
    return ((nir - red) * (1 + L) / (nir + red + L)).astype(np.float32)


def compute_slope_aspect_curvature(dem: np.ndarray, pixel_size: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute slope (deg), aspect (deg), plan and profile curvature using 3x3 finite differences.

    Returns: slope_deg, aspect_deg, plan_curv, profile_curv
    """
    # Sobel-like kernels
    dzdx = (np.roll(dem, -1, axis=1) - np.roll(dem, 1, axis=1)) / (2 * pixel_size)
    dzdy = (np.roll(dem, -1, axis=0) - np.roll(dem, 1, axis=0)) / (2 * pixel_size)

    slope_rad = np.arctan(np.hypot(dzdx, dzdy))
    slope_deg = np.degrees(slope_rad).astype(np.float32)
    aspect_rad = np.arctan2(-dzdx, dzdy)
    aspect_deg = (np.degrees(aspect_rad) + 360) % 360
    aspect_deg = aspect_deg.astype(np.float32)

    # Second derivatives
    d2zdx2 = (np.roll(dem, -1, axis=1) - 2 * dem + np.roll(dem, 1, axis=1)) / (pixel_size ** 2)
    d2zdy2 = (np.roll(dem, -1, axis=0) - 2 * dem + np.roll(dem, 1, axis=0)) / (pixel_size ** 2)
    d2zdxdy = (
        np.roll(np.roll(dem, -1, axis=0), -1, axis=1)
        - np.roll(np.roll(dem, -1, axis=0), 1, axis=1)
        - np.roll(np.roll(dem, 1, axis=0), -1, axis=1)
        + np.roll(np.roll(dem, 1, axis=0), 1, axis=1)
    ) / (4 * pixel_size ** 2)

    p = dzdx
    q = dzdy
    r = d2zdx2
    t = d2zdy2
    s = d2zdxdy
    # Curvatures following standard cartographic formulas
    denom = (p ** 2 + q ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        plan_curv = (q ** 2 * r - 2 * p * q * s + p ** 2 * t) / (denom * np.sqrt(denom))
        profile_curv = (p ** 2 * r + 2 * p * q * s + q ** 2 * t) / (denom * (1 + denom) ** 1.5)

    plan_curv = np.where(np.isfinite(plan_curv), plan_curv, np.nan).astype(np.float32)
    profile_curv = np.where(np.isfinite(profile_curv), profile_curv, np.nan).astype(np.float32)

    return slope_deg, aspect_deg, plan_curv, profile_curv


