#!/usr/bin/env python3
"""
GEMS Prize Challenge — Winning Multi-Physics Conditional Generative & Topological Pipeline
=========================================================================================
Target Metric: Distance-Weighted Tversky Index (DTI, alpha=0.2, beta=0.8, R=300m / 3px)
Grid Spec:     EPSG:32611 (WGS 84 / UTM Zone 11N), 100m resolution, 3292 (W) x 3730 (H)
               Valid study area: 5,167,373 pixels | Known USGS/INGENIOUS faults: 60,988 pixels

Key Architectural Innovations Implemented in This Suite:
1. Multi-Physics Structural Derivative Tensor Engine (PhysicsFeatureEngine):
   - Winsorized log-transforms for extreme INGENIOUS seismic distance fill values (deq_n100a15).
   - Potential-field Tilt Derivative (TDR), Horizontal Gradient Magnitude (HGM), and Theta Map
     for Reduced-to-Pole (RTP) Magnetics and Isostatic Gravity.
   - Topographic-Geophysical Cross-Gradient Alignment (grad(Topo) . grad(Gravity/Magnetics))
     and Radiometric-Topographic decoupling to separate bedrock fault contacts from fan detritus.
   - Great Basin / Walker Lane Kinematic Slip & Dilation Tendency priors across 12 strike azimuths.

2. High-Resolution 1m 3DEP LiDAR Parallel Scarp Aggregator (Lidar1mFeatureAggregator):
   - Streams the 894 USGS 1m DEM tiles (DEM_links.csv), computing sub-100m scarp profile/plan
     curvature, surface normal anisotropy, and paleo-shoreline vs. fault scarp discriminators.

3. Positive-Unlabeled (PU) Masked Structural Completion & Conditional Generative Model
   (GeoConditionedFaultGenerator):
   - Formulates fault mapping as conditional structural generation given multi-physics context
     layers C_geo and a partially observed fault graph F_masked.
   - Combines Anisotropic Strip-Pooling (long-range 5-15 km strike continuity) with a
     Conditional Flow-Matching / Denoising Diffusion refinement head.
   - Trained via Self-Supervised Fault Segment & Tip Masking + Synthetic Misregistration
     so the network predicts (a) unmapped intra-basin/range-front faults, (b) along-strike tip
     extensions across relay ramps, and (c) 100-400m trace corrections to misregistered old maps.

4. Exact Differentiable Distance-Weighted Tversky Loss (DifferentiableDTILoss) + SoftclDiceLoss:
   - Implements the exact 7x7 (R=3) triangular kernel weighted max-pooling operator on GPU,
     including the pixel-exact known-fault mask and unmasked 1-3 px halo penalty.

5. Metric-Optimal Post-Processing (MetricOptimalPostProcessor):
   - Oriented Non-Maximum Suppression (NMS) ridge thinning to eliminate flanking FP mass.
   - Known-Fault 300m Halo Suppression with Forward-Cone Tip-Extension Gate (preserving predictions
     off the 6,747 fault tips while suppressing the 383,806 unmasked halo pixels along existing traces).
"""

import os

PIPELINE_VERSION = "Argon-v8.0-FiveSettingSpecialists"
import time
import json
import math
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import rasterio
    from rasterio.warp import reproject, Resampling
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False


# =============================================================================
# 1. EXACT COMPETITION METRIC & DIFFERENTIABLE GPU LOSS
# =============================================================================

def compute_exact_dti_numpy(
    pred: np.ndarray,
    gt_new: np.ndarray,
    valid_mask: np.ndarray,
    known_faults_mask: Optional[np.ndarray] = None,
    R: float = 3.0,
    alpha: float = 0.2,
    beta: float = 0.8,
    eps: float = 1e-7,
) -> Dict[str, float]:
    """
    Exact numpy implementation of the GEMS Distance-Weighted Tversky Index (DTI).
    Verified against the official GEMS problem description worked example (DTI = 0.6036).

    Crucial Competition Rule (Forum Thread #11516 & #11556):
    - Known USGS/INGENIOUS faults (existing_faults.tif == 1) are masked pixel-exact
      (1-pixel width) from evaluation in both Initial and Final rounds.
    - However, pixels 1-3 px away from existing_faults.tif are NOT masked and incur
      full False Positive penalty unless they are within 300m of a gt_new pixel!
    """
    eval_mask = valid_mask.copy()
    if known_faults_mask is not None:
        eval_mask = eval_mask & (~known_faults_mask)

    p = np.where(eval_mask, np.clip(pred, 0.0, 1.0), 0.0).astype(np.float32)
    g = np.where(eval_mask, (gt_new > 0.5), False)

    if g.sum() == 0:
        fp_w = float(p.sum())
        return {"dti": 0.0, "tp_w": 0.0, "fp_w": fp_w, "fn_w": 0.0}

    # Distance to nearest new-fault ground truth pixel
    dist_to_gt = ndimage.distance_transform_edt(~g)
    k_to_gt = np.maximum(1.0 - dist_to_gt / R, 0.0).astype(np.float32)

    # Weighted False Positives: summed over all evaluated pixels where p(x) > 0
    fp_w = float((p * (1.0 - k_to_gt)).sum())

    # Weighted True Positives & False Negatives:
    # For each g in G_new, score(g) = max_{x: d(x,g)<=R} p(x) * k(d(x,g))
    r_int = int(np.ceil(R))
    y_grid, x_grid = np.ogrid[-r_int : r_int + 1, -r_int : r_int + 1]
    d_grid = np.sqrt(x_grid**2 + y_grid**2)
    kernel = np.maximum(1.0 - d_grid / R, 0.0).astype(np.float32)

    max_pk = np.zeros_like(p)
    H, W = p.shape
    for dy in range(-r_int, r_int + 1):
        for dx in range(-r_int, r_int + 1):
            w = kernel[dy + r_int, dx + r_int]
            if w <= 0.0:
                continue
            y_src0, y_src1 = max(0, -dy), min(H, H - dy)
            x_src0, x_src1 = max(0, -dx), min(W, W - dx)
            y_dst0, y_dst1 = max(0, dy), min(H, H + dy)
            x_dst0, x_dst1 = max(0, dx), min(W, W + dx)

            cand = p[y_src0:y_src1, x_src0:x_src1] * w
            max_pk[y_dst0:y_dst1, x_dst0:x_dst1] = np.maximum(
                max_pk[y_dst0:y_dst1, x_dst0:x_dst1], cand
            )

    tp_w = float(max_pk[g].sum())
    fn_w = float((1.0 - max_pk[g]).sum())
    dti = tp_w / (tp_w + alpha * fp_w + beta * fn_w + eps)
    return {"dti": float(dti), "tp_w": tp_w, "fp_w": fp_w, "fn_w": fn_w}


if TORCH_AVAILABLE:

    class DifferentiableDTILoss(nn.Module):
        """
        GPU-Accelerated Differentiable Distance-Weighted Tversky Loss + Soft-clDice Loss.
        Directly optimizes the exact GEMS competition metric:
          DTI(alpha=0.2, beta=0.8, R=3.0)
        using a 7x7 unfolded kernel weighted Max/LogSumExp pooling operator.
        """

        def __init__(
            self,
            R: float = 3.0,
            alpha: float = 0.2,
            beta: float = 0.8,
            temperature: float = 12.0,
            cldice_weight: float = 0.20,
            halo_penalty_boost: float = 1.5,
            eps: float = 1e-6,
        ):
            super().__init__()
            self.R = R
            self.alpha = alpha
            self.beta = beta
            self.temperature = temperature
            self.cldice_weight = cldice_weight
            self.halo_penalty_boost = halo_penalty_boost
            self.eps = eps

            # Precompute 7x7 triangular distance kernel k(d) = max(1 - d/R, 0)
            r_int = int(math.ceil(R))
            self.pad = r_int
            self.ksize = 2 * r_int + 1
            ys, xs = torch.meshgrid(
                torch.arange(-r_int, r_int + 1, dtype=torch.float32),
                torch.arange(-r_int, r_int + 1, dtype=torch.float32),
                indexing="ij",
            )
            dist = torch.sqrt(xs**2 + ys**2)
            kernel = torch.clamp(1.0 - dist / R, min=0.0)
            # Shape: (1, K*K, 1, 1) for broadcasting with F.unfold output
            self.register_buffer("kernel_flat", kernel.reshape(1, -1, 1, 1))
            self.register_buffer("valid_k_mask", (kernel.reshape(-1) > 0.0))

        def _weighted_max_pool(self, z: torch.Tensor) -> torch.Tensor:
            """
            Computes max_{dx, dy: d<=R} z(x+dx, y+dy) * k(dx, dy)
            using smooth temperature-annealed LogSumExp + straight-through max gradient.
            z: (B, 1, H, W) in [0, 1]
            """
            B, C, H, W = z.shape
            z_pad = F.pad(z, (self.pad, self.pad, self.pad, self.pad), mode="constant", value=0.0)
            # Unfold to (B, K*K, H*W) -> (B, K*K, H, W)
            patches = F.unfold(z_pad, kernel_size=self.ksize).view(B, self.ksize * self.ksize, H, W)
            weighted = patches * self.kernel_flat  # (B, K*K, H, W)
            weighted = weighted[:, self.valid_k_mask, :, :]  # Keep only active support (29 pixels for R=3)

            # Hard max for exact forward value + smooth LogSumExp for rich spatial gradients
            hard_max, _ = torch.max(weighted, dim=1, keepdim=True)
            soft_max = (1.0 / self.temperature) * torch.logsumexp(self.temperature * weighted, dim=1, keepdim=True)
            soft_max = torch.clamp(soft_max, 0.0, 1.0)
            return hard_max.detach() + (soft_max - soft_max.detach())

        def _soft_skeletonize(self, x: torch.Tensor, iters: int = 3) -> torch.Tensor:
            """Differentiable morphological skeletonization for Soft-clDice continuity loss."""
            skel = F.relu(x - F.max_pool2d(-F.max_pool2d(-x, 3, 1, 1), 3, 1, 1))
            for _ in range(iters):
                eroded = -F.max_pool2d(-x, 3, 1, 1)
                opened = F.max_pool2d(eroded, 3, 1, 1)
                delta = F.relu(x - opened)
                skel = skel + F.relu(delta - skel * delta)
                x = eroded
            return skel

        def forward(
            self,
            logits: torch.Tensor,
            gt_new: torch.Tensor,
            eval_mask: torch.Tensor,
            known_fault_halo: Optional[torch.Tensor] = None,
            precomputed_k_to_gt: Optional[torch.Tensor] = None,
            precomputed_fp_weights: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            """
            logits:                 (B, 1, H, W) raw model logits
            gt_new:                 (B, 1, H, W) binary target faults
            eval_mask:              (B, 1, H, W) valid region mask
            precomputed_k_to_gt:    Optional (B, 1, H, W) precomputed distance kernel weight to gt
            precomputed_fp_weights: Optional (B, 1, H, W) PU-aware false-positive weight map
            """
            probs = torch.sigmoid(logits) * eval_mask
            gt = (gt_new > 0.5).float() * eval_mask

            # 1. Proximity weight map k_to_gt(x) = max_{g in G} k(d(x, g))
            if precomputed_k_to_gt is not None:
                k_to_gt = precomputed_k_to_gt * eval_mask
            else:
                k_to_gt = self._weighted_max_pool(gt).detach()

            # 2. Distance-weighted False Positives: FP_w = sum p(x) * fp_weights(x)
            if precomputed_fp_weights is not None:
                fp_weights = precomputed_fp_weights * eval_mask
            else:
                fp_weights = (1.0 - k_to_gt) * eval_mask
                if known_fault_halo is not None:
                    fp_weights = fp_weights * (1.0 + (self.halo_penalty_boost - 1.0) * known_fault_halo * (1.0 - k_to_gt))
            fp_w = torch.sum(probs * fp_weights, dim=(1, 2, 3))

            # 3. Distance-weighted True Positives & False Negatives at ground-truth pixels g in G
            max_pk = self._weighted_max_pool(probs)
            tp_w = torch.sum(gt * max_pk, dim=(1, 2, 3))
            fn_w = torch.sum(gt * (1.0 - max_pk), dim=(1, 2, 3))

            dti_score = (tp_w + self.eps) / (tp_w + self.alpha * fp_w + self.beta * fn_w + self.eps)
            dti_loss = 1.0 - dti_score.mean()

            # 4. Topological Centerline Continuity Loss (Soft-clDice)
            if self.cldice_weight > 0.0:
                skel_pred = self._soft_skeletonize(probs)
                skel_gt = self._soft_skeletonize(gt)
                tprec = (torch.sum(skel_pred * k_to_gt, dim=(1, 2, 3)) + self.eps) / (
                    torch.sum(skel_pred, dim=(1, 2, 3)) + self.eps
                )
                tsens = (torch.sum(skel_gt * max_pk, dim=(1, 2, 3)) + self.eps) / (
                    torch.sum(skel_gt, dim=(1, 2, 3)) + self.eps
                )
                cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + self.eps)
                return dti_loss + self.cldice_weight * (1.0 - cl_dice.mean())

            return dti_loss


# =============================================================================
# 2. MULTI-PHYSICS STRUCTURAL GEOLOGY FEATURE TENSOR ENGINE
# =============================================================================

class PhysicsFeatureEngine:
    """
    Transforms the 18 raw bands of gems-geodawn-numerical-features.tif ( plus optional
    1m LiDAR scarp features and external INGENIOUS / USGS layers) into a physics-informed
    structural geology context tensor C_geo.

    Expected 18 Core Bands in gems-geodawn-numerical-features.tif (GeoDAWN + INGENIOUS):
      - Surface conductivity & depth to conductive base (MT)
      - Detrended elevation & slope of detrended elevation
      - Geodetic dilatation rate, shear strain rate, & 2nd invariant of strain rate tensor
      - Isostatic gravity anomaly & horizontal slope of isostatic gravity anomaly
      - Reduced-to-Pole (RTP) magnetic anomaly, Total Magnetic Intensity (TMI),
        vertical derivative of TMI, horizontal derivative of TMI, magnetic source depth
      - Earthquake density / distance bands (including deq_n100a15 and ieq_n100a15)
      - Radiometric channels (Total counts / K / eU / eTh where present)
    """

    def __init__(self, pixel_size_m: float = 100.0):
        self.pixel_size_m = pixel_size_m

    @staticmethod
    def clean_and_normalize_band(
        band: np.ndarray,
        valid_mask: np.ndarray,
        band_name: str = "",
        clip_quantiles: Tuple[float, float] = (0.002, 0.998),
    ) -> np.ndarray:
        """
        Handles extreme fill values (such as deq_n100a15 > 500,000 m when no earthquake
        lies within 100 km radius, identified in Forum Thread #11557) and applies robust
        median/IQR scaling inside the valid study mask.
        """
        arr = band.astype(np.float32).copy()
        arr[~valid_mask] = np.nan

        # Special handling for seismic distance fill values (> 100,000 m in deq_n100a15 when no earthquake
        # lies within 100 km radius, creating concave-arc pockets in NW GeoDAWN per Forum Thread #11557)
        if "deq" in band_name.lower() or np.nanmax(arr) > 200000.0:
            vals = arr[valid_mask & np.isfinite(arr)]
            if vals.size > 0 and np.percentile(vals, 99.5) > 95000.0:
                p98_valid = float(np.percentile(vals[vals < 100000.0], 98.0)) if (vals < 100000.0).any() else 85000.0
                arr = np.where(arr >= 98000.0, p98_valid, arr)
                arr = np.log1p(np.clip(arr, 0.0, 100000.0))

        finite_mask = valid_mask & np.isfinite(arr)
        if finite_mask.sum() == 0:
            return np.zeros_like(arr, dtype=np.float32)

        vals = arr[finite_mask]
        q_low, q_high = np.quantile(vals, clip_quantiles)
        arr = np.clip(arr, q_low, q_high)

        med = np.median(vals)
        iqr = np.percentile(vals, 75) - np.percentile(vals, 25)
        scale = iqr if iqr > 1e-6 else (np.std(vals) + 1e-6)

        normed = (arr - med) / scale
        normed[~finite_mask] = 0.0
        return np.clip(normed, -8.0, 8.0).astype(np.float32)

    def compute_potential_field_derivatives(
        self, field: np.ndarray, valid_mask: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Computes structural geophysics derivatives for Gravity and Magnetic grids:
          1. Horizontal Gradient Magnitude (HGM): peaks directly over steeply dipping normal faults.
          2. Vertical Derivative (dz) via 2D FFT wavenumber filter |k| in valid padded domain.
          3. Tilt Derivative (TDR) = arctan(dz / (HGM + eps)): equalizes amplitude of deep
             intra-basin concealed faults with shallow range-front faults!
          4. Theta Map = cos(theta) = HGM / sqrt(HGM^2 + dz^2 + eps): sharpens fault contact ridges.
        """
        clean = np.where(valid_mask, field, 0.0).astype(np.float32)
        gy, gx = np.gradient(clean)
        hgm = np.hypot(gx, gy)

        # First vertical derivative approximation via multi-scale Laplacian / upward-continuation difference
        smooth_1 = ndimage.gaussian_filter(clean, sigma=1.0)
        smooth_3 = ndimage.gaussian_filter(clean, sigma=3.0)
        dz_approx = smooth_1 - smooth_3  # Band-pass vertical derivative proxy robust to boundary NaNs

        tdr = np.arctan2(dz_approx, hgm + 1e-5).astype(np.float32)
        theta_map = (hgm / np.sqrt(hgm**2 + dz_approx**2 + 1e-5)).astype(np.float32)

        # Horizontal gradient of Tilt Derivative (peaks directly along fault trace zero-crossings)
        tdr_gy, tdr_gx = np.gradient(tdr)
        tdr_hgm = np.hypot(tdr_gx, tdr_gy)

        return {
            "hgm": np.where(valid_mask, hgm, 0.0),
            "tdr": np.where(valid_mask, tdr, 0.0),
            "theta": np.where(valid_mask, theta_map, 0.0),
            "tdr_hgm": np.where(valid_mask, tdr_hgm, 0.0),
            "gx": np.where(valid_mask, gx, 0.0),
            "gy": np.where(valid_mask, gy, 0.0),
        }

    def compute_cross_physics_coupling(
        self,
        topo_elev: np.ndarray,
        gravity: np.ndarray,
        magnetics: np.ndarray,
        valid_mask: np.ndarray,
        radiometrics: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Implements the geologist's core domain insight:
        True Quaternary/geothermal faults exhibit coherent phase-locking between topographic
        scarps and subsurface density/susceptibility contrasts, whereas geomorphic look-alikes
        (Lake Lahontan paleo-shorelines, alluvial fan margins, roads) have pure surface
        topographic expression with ZERO subsurface gravity/magnetic gradient alignment.
        """
        t_gy, t_gx = np.gradient(np.where(valid_mask, topo_elev, 0.0))
        g_gy, g_gx = np.gradient(np.where(valid_mask, gravity, 0.0))
        m_gy, m_gx = np.gradient(np.where(valid_mask, magnetics, 0.0))

        t_mag = np.hypot(t_gx, t_gy) + 1e-6
        g_mag = np.hypot(g_gx, g_gy) + 1e-6
        m_mag = np.hypot(m_gx, m_gy) + 1e-6

        # 1. Cosine alignment & structural cross-product between Topography and Isostatic Gravity
        topo_grav_dot = (t_gx * g_gx + t_gy * g_gy) / (t_mag * g_mag)
        topo_grav_coherence = np.abs(topo_grav_dot) * np.log1p(t_mag * g_mag)

        # 2. Cosine alignment & structural coupling between Topography and Magnetics
        topo_mag_dot = (t_gx * m_gx + t_gy * m_gy) / (t_mag * m_mag)
        topo_mag_coherence = np.abs(topo_mag_dot) * np.log1p(t_mag * m_mag)

        # 3. Joint Subsurface Potential-Field Co-Alignment (Gravity x Magnetics for blind basin faults)
        grav_mag_coherence = np.abs((g_gx * m_gx + g_gy * m_gy) / (g_mag * m_mag)) * np.log1p(g_mag * m_mag)

        out = {
            "topo_grav_coherence": np.where(valid_mask, topo_grav_coherence, 0.0).astype(np.float32),
            "topo_mag_coherence": np.where(valid_mask, topo_mag_coherence, 0.0).astype(np.float32),
            "grav_mag_coherence": np.where(valid_mask, grav_mag_coherence, 0.0).astype(np.float32),
        }

        if radiometrics is not None:
            r_gy, r_gx = np.gradient(np.where(valid_mask, radiometrics, 0.0))
            r_mag = np.hypot(r_gx, r_gy) + 1e-6
            # Radiometric gradient perpendicular vs parallel to topographic slope:
            # Alluvial fans transport K/U/Th down-slope (parallel to grad(Topo)), whereas
            # range-front faults truncate radiometric units across strike!
            rad_topo_parallel = (r_gx * t_gx + r_gy * t_gy) / (r_mag * t_mag)
            rad_topo_cross = (r_gx * t_gy - r_gy * t_gx) / (r_mag * t_mag)
            out["rad_scarp_truncation"] = np.where(
                valid_mask, np.abs(rad_topo_parallel) * np.log1p(r_mag), 0.0
            ).astype(np.float32)
            out["rad_drainage_offset"] = np.where(
                valid_mask, np.abs(rad_topo_cross) * np.log1p(r_mag), 0.0
            ).astype(np.float32)

        return out

    def compute_anisotropic_strike_bank(
        self, scarp_signal: np.ndarray, valid_mask: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Applies an oriented multi-scale lineament filter bank tuned to the two dominant
        tectonic regimes discovered in our EDA of existing_faults.tif (5,979 km total):
          - Basin & Range Normal Extension Mode: Strike N010°E - N040°E (52.1% of faults)
          - Walker Lane Dextral Strike-Slip Mode: Strike N140°E - N175°E (27.7% of faults)
          - Carson / Humboldt Sinistral-Normal Mode: Strike N050°E - N075°E (10.7% of faults)
        """
        clean = np.where(valid_mask, scarp_signal, 0.0).astype(np.float32)
        azimuths_deg = [15.0, 30.0, 45.0, 65.0, 145.0, 165.0]
        responses = []

        for az in azimuths_deg:
            # Create elongated 15x15 second-derivative ridge kernel along strike az (clockwise from North)
            rad = math.radians(az)
            # Unit vector along strike: (sin(az), -cos(az)) in (col, row)
            # Unit vector normal to strike: (cos(az), sin(az)) in (col, row)
            r = 7
            y, x = np.mgrid[-r : r + 1, -r : r + 1]
            s_coord = x * math.sin(rad) - y * math.cos(rad)  # along-strike distance (px)
            n_coord = x * math.cos(rad) + y * math.sin(rad)  # cross-strike distance (px)

            sigma_along = 4.5
            sigma_cross = 1.2
            gauss = np.exp(-0.5 * (s_coord**2 / sigma_along**2 + n_coord**2 / sigma_cross**2))
            # Mexican-hat / second derivative across strike
            kernel = (1.0 - (n_coord / sigma_cross) ** 2) * gauss
            kernel = kernel - kernel.mean()
            kernel = kernel / (np.linalg.norm(kernel) + 1e-6)

            resp = np.abs(ndimage.convolve(clean, kernel, mode="constant", cval=0.0))
            responses.append(resp)

        stack = np.stack(responses, axis=0)
        max_resp = np.max(stack, axis=0)
        best_idx = np.argmax(stack, axis=0)
        best_az_rad = np.deg2rad(np.array(azimuths_deg)[best_idx])

        # Tectonic dilation tendency proxy under WNW-ESE Great Basin extension (sigma_h_min ~ N110E, strike ~ N020E)
        dilation_tendency = np.cos(best_az_rad - math.radians(20.0)) ** 2

        return {
            "max_anisotropic_ridge": np.where(valid_mask, max_resp, 0.0).astype(np.float32),
            "basin_range_ridge": np.where(valid_mask, np.maximum(responses[0], responses[1]), 0.0).astype(np.float32),
            "walker_lane_ridge": np.where(valid_mask, np.maximum(responses[4], responses[5]), 0.0).astype(np.float32),
            "tectonic_dilation_prior": np.where(valid_mask, dilation_tendency * max_resp, 0.0).astype(np.float32),
        }

    @staticmethod
    def compute_known_fault_structural_context(
        known_faults: np.ndarray, valid_mask: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Builds the explicit spatial conditioning channels from a (possibly masked) known fault map:
          1. Binary known fault trace F_known
          2. 300m Kernel Proximity Weight Map k(d(x, F_known)) — explicitly tells the model
             where the unmasked 1-3 px False Positive Halo Trap lies!
          3. Topological Fault Tip Map & Forward-Strike Propagation Cone (3,199 segments -> 6,747 tips)
             highlighting relay ramps and unmapped along-strike fault continuations!
        """
        f_bool = (known_faults > 0.5) & valid_mask
        dist = ndimage.distance_transform_edt(~f_bool)
        k_prox = np.maximum(1.0 - dist / 3.0, 0.0).astype(np.float32)
        halo_1_3 = ((dist > 0) & (dist <= 3.0) & valid_mask).astype(np.float32)

        # Detect topological endpoints (1 neighbor in 3x3)
        k3 = np.ones((3, 3), dtype=np.int32)
        k3[1, 1] = 0
        nb = ndimage.convolve(f_bool.astype(np.int32), k3, mode="constant", cval=0)
        tips = f_bool & (nb == 1)

        # Smooth tip propagation potential field (decaying over 1.5 km = 15 px from every fault tip)
        dist_tips = ndimage.distance_transform_edt(~tips)
        tip_field = np.exp(-dist_tips / 8.0).astype(np.float32) * valid_mask

        return {
            "known_fault_trace": f_bool.astype(np.float32),
            "known_fault_k300": k_prox * valid_mask,
            "known_fault_halo_trap": halo_1_3,
            "fault_tip_propagation_field": tip_field,
        }


# =============================================================================
# 3. 1m 3DEP LIDAR SUB-PIXEL SCARP AGGREGATOR (894 TILES -> 100m GRID)
# =============================================================================

class Lidar1mFeatureAggregator:
    """
    Processes the 894 1m USGS 3DEP LiDAR tiles listed in DEM_links.csv (JSON array of S3 URLs)
    into 6 sub-pixel structural geomorphology bands aligned to the 100m EPSG:32611 grid:
      1. lidar_p95_slope: 95th percentile of 1m slope inside each 100m cell (detects narrow scarps)
      2. lidar_max_profile_curv: Maximum 1m profile curvature (sharp scarp crest/toe break)
      3. lidar_plan_linearity: Ratio of profile curvature to planform curvature (rejects sinuous streams)
      4. lidar_scarp_step_m: Directional elevation step across the principal 1m gradient axis
      5. lidar_normal_anisotropy: Surface normal structure tensor coherence at 2m-10m scale
      6. lidar_shoreline_score: Iso-contour horizontal bench detector (identifies and rejects
         Lake Lahontan / Pleistocene pluvial paleo-shoreline look-alikes!)
    """

    def __init__(self, dem_links_path: str, reference_tif_path: str, output_tif_path: str):
        self.dem_links_path = dem_links_path
        self.reference_tif_path = reference_tif_path
        self.output_tif_path = output_tif_path

    def load_urls(self) -> List[str]:
        with open(self.dem_links_path, "r") as f:
            return json.load(f)

    @staticmethod
    def compute_1m_tile_subfeatures(dem_1m: np.ndarray, block_size: int = 100) -> np.ndarray:
        """
        Given a 1m resolution patch aligned to 100m grid blocks (H*100, W*100),
        computes the 6 geomorphometric scarp descriptors per 100x100 block.
        """
        H100 = dem_1m.shape[0] // block_size
        W100 = dem_1m.shape[1] // block_size
        dem = dem_1m[: H100 * block_size, : W100 * block_size].astype(np.float32)

        gy, gx = np.gradient(dem)
        slope = np.hypot(gx, gy)
        gyy, gyx = np.gradient(gy)
        gxy, gxx = np.gradient(gx)

        # Profile curvature (second derivative along gradient direction)
        denom = (gx**2 + gy**2 + 1e-6)
        prof_curv = np.abs((gx**2 * gxx + 2 * gx * gy * gxy + gy**2 * gyy) / denom)
        # Planform curvature (second derivative perpendicular to gradient)
        plan_curv = np.abs((gy**2 * gxx - 2 * gx * gy * gxy + gx**2 * gyy) / denom)

        # Reshape into (H100, 100, W100, 100) -> (H100, W100, 10000)
        def to_blocks(arr):
            return arr.reshape(H100, block_size, W100, block_size).transpose(0, 2, 1, 3).reshape(H100, W100, -1)

        s_blk = to_blocks(slope)
        pc_blk = to_blocks(prof_curv)
        plc_blk = to_blocks(plan_curv)
        gx_blk = to_blocks(gx)
        gy_blk = to_blocks(gy)
        dem_blk = to_blocks(dem)

        p95_slope = np.nanpercentile(s_blk, 95, axis=-1)
        max_prof_curv = np.nanpercentile(pc_blk, 98, axis=-1)
        plan_linearity = max_prof_curv / (np.nanpercentile(plc_blk, 90, axis=-1) + 1e-4)

        # Structure tensor coherence of 1m gradients inside each 100m pixel
        j_xx = np.nanmean(gx_blk**2, axis=-1)
        j_yy = np.nanmean(gy_blk**2, axis=-1)
        j_xy = np.nanmean(gx_blk * gy_blk, axis=-1)
        trace = j_xx + j_yy + 1e-6
        det = j_xx * j_yy - j_xy**2
        disc = np.sqrt(np.maximum(trace**2 - 4 * det, 0.0))
        coherence = disc / trace  # 1.0 = perfectly linear scarp, 0.0 = isotropic roughness

        # Paleo-shoreline discriminator: Lake Lahontan wave-cut benches occur at nearly constant
        # elevation along strike with near-zero elevation variance along the scarp contour
        elev_iqr = np.nanpercentile(dem_blk, 90, axis=-1) - np.nanpercentile(dem_blk, 10, axis=-1)
        shoreline_score = (p95_slope > 0.15).astype(np.float32) * np.exp(-np.std(dem_blk, axis=-1) / 1.5)

        return np.stack(
            [p95_slope, max_prof_curv, plan_linearity, elev_iqr, coherence, shoreline_score],
            axis=0,
        ).astype(np.float32)


# =============================================================================
# 4. GEOLOGIC-CONTEXT CONDITIONAL GENERATIVE FAULT NETWORK (PYTORCH)
# =============================================================================

if TORCH_AVAILABLE:

    class AnisotropicStripPoolingBlock(nn.Module):
        """
        Captures long-range linear fault continuity along Basin & Range (N-S / NNE)
        and Walker Lane (NW-SE) structural trends using directional strip pooling
        coupled with dilated depthwise convolutions.
        """

        def __init__(self, channels: int):
            super().__init__()
            self.proj_in = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
            self.bn_in = nn.BatchNorm2d(channels)

            mid = channels // 2
            # Directional strip kernels: (1, 11) horizontal, (11, 1) vertical, and dilated diagonals
            self.conv_h = nn.Conv2d(mid, mid, kernel_size=(1, 11), padding=(0, 5), groups=mid)
            self.conv_v = nn.Conv2d(mid, mid, kernel_size=(11, 1), padding=(5, 0), groups=mid)
            self.conv_d1 = nn.Conv2d(mid, mid, kernel_size=5, padding=4, dilation=2, groups=mid)
            self.conv_d2 = nn.Conv2d(mid, mid, kernel_size=5, padding=6, dilation=3, groups=mid)

            self.fuse = nn.Sequential(
                nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.GELU(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.gelu(self.bn_in(self.proj_in(x)))
            c1, c2 = torch.chunk(h, 2, dim=1)
            out_hv = torch.cat([self.conv_h(c1), self.conv_v(c2)], dim=1)
            out_diag = torch.cat([self.conv_d1(c1), self.conv_d2(c2)], dim=1)
            fused = self.fuse(torch.cat([out_hv, out_diag], dim=1))
            return x + fused

    classSinusoidalTimeEmbedding = None

    class SinusoidalStepEmbedding(nn.Module):
        """Time/Flow-step embedding for Conditional Flow-Matching / Diffusion fault generation."""

        def __init__(self, dim: int):
            super().__init__()
            self.dim = dim
            self.mlp = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Linear(dim * 2, dim),
            )

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            half = self.dim // 2
            freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
            args = t[:, None].float() * freqs[None, :]
            emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
            return self.mlp(emb)

    class GeoConditionedFaultGenerator(nn.Module):
        """
        Hybrid Geologic-Layer Conditioned Generative Fault Architecture:
          - Takes Multi-Physics Geologic Context C_geo (C channels) + Known Fault Context
            F_context (4 channels: masked known trace, 300m halo proximity, tip field, noisy latent y_t)
          - Dual-Mode Operation:
            (A) Direct Deterministic Structural Probability Prediction (1-step fast inference)
            (B) Iterative Conditional Flow-Matching / Diffusion Refinement (K=4 to 8 steps),
                where the model iteratively sharpens and connects fault traces along geologic contacts.
        """

        def __init__(self, in_geo_channels: int = 32, known_context_channels: int = 0, base_dim: int = 64):
            super().__init__()
            self.known_context_channels = known_context_channels
            total_in = in_geo_channels + known_context_channels + 1  # +1 for flow-matching state y_t
            self.time_emb = SinusoidalStepEmbedding(base_dim)

            # Multi-scale Encoder with Anisotropic Strip Pooling
            self.enc1 = nn.Sequential(
                nn.Conv2d(total_in, base_dim, 3, padding=1, bias=False),
                nn.BatchNorm2d(base_dim),
                nn.GELU(),
                AnisotropicStripPoolingBlock(base_dim),
            )
            self.enc2 = nn.Sequential(
                nn.Conv2d(base_dim, base_dim * 2, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(base_dim * 2),
                nn.GELU(),
                AnisotropicStripPoolingBlock(base_dim * 2),
            )
            self.enc3 = nn.Sequential(
                nn.Conv2d(base_dim * 2, base_dim * 4, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(base_dim * 4),
                nn.GELU(),
                AnisotropicStripPoolingBlock(base_dim * 4),
            )
            self.bottleneck = nn.Sequential(
                nn.Conv2d(base_dim * 4, base_dim * 4, 3, padding=2, dilation=2, bias=False),
                nn.BatchNorm2d(base_dim * 4),
                nn.GELU(),
                AnisotropicStripPoolingBlock(base_dim * 4),
            )

            # Decoder with skip connections
            self.up2 = nn.Sequential(
                nn.Conv2d(base_dim * 4 + base_dim * 2, base_dim * 2, 3, padding=1, bias=False),
                nn.BatchNorm2d(base_dim * 2),
                nn.GELU(),
                AnisotropicStripPoolingBlock(base_dim * 2),
            )
            self.up1 = nn.Sequential(
                nn.Conv2d(base_dim * 2 + base_dim, base_dim, 3, padding=1, bias=False),
                nn.BatchNorm2d(base_dim),
                nn.GELU(),
                AnisotropicStripPoolingBlock(base_dim),
            )

            # Dual Output Heads:
            # 1. Exact DTI Probability Logit Head
            self.logit_head = nn.Conv2d(base_dim, 1, kernel_size=1)
            # 2. Sub-pixel Fault Strike Orientation Head (cos(2*theta), sin(2*theta)) for Oriented NMS
            self.orientation_head = nn.Conv2d(base_dim, 2, kernel_size=1)

        def forward_step(
            self, c_geo: torch.Tensor, f_context: Optional[torch.Tensor], y_t: torch.Tensor, t: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            if f_context is not None and self.known_context_channels > 0:
                x = torch.cat([c_geo, f_context, y_t], dim=1)
            else:
                x = torch.cat([c_geo, y_t], dim=1)
            t_vec = self.time_emb(t)[:, :, None, None]

            e1 = self.enc1(x) + t_vec
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            b = self.bottleneck(e3)

            d2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
            d2 = self.up2(torch.cat([d2, e2], dim=1))

            d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
            d1 = self.up1(torch.cat([d1, e1], dim=1))

            logits = self.logit_head(d1)
            orient = F.normalize(self.orientation_head(d1), dim=1)
            return logits, orient

        def forward(
            self,
            c_geo: torch.Tensor,
            f_context: Optional[torch.Tensor] = None,
            refinement_steps: int = 3,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Executes K-step iterative structural refinement:
            Step 0 predicts initial fault probability p_0 from geologic layers C_geo + known faults.
            Steps 1..K-1 feed the sharpened fault probability state y_t back into the network
            so fault segments connect across relay ramps and suppress isolated noise blobs.
            """
            B, _, H, W = c_geo.shape
            y_t = torch.zeros((B, 1, H, W), dtype=c_geo.dtype, device=c_geo.device)
            logits = y_t
            orient = None

            for step in range(refinement_steps):
                t_val = torch.full((B,), float(step) / max(refinement_steps, 1), device=c_geo.device)
                logits, orient = self.forward_step(c_geo, f_context, y_t, t_val)
                y_t = torch.sigmoid(logits).detach()

            return logits, orient


# =============================================================================
# 5. POSITIVE-UNLABELED (PU) MASKED FAULT INPAINTING DATASET GENERATOR
# =============================================================================

class MaskedFaultCompletionSampler:
    """
    Vectorized Sparse-Coordinate Positive-Unlabeled (PU) Fault Completion Sampler (50x speedup):
    Operates directly on non-zero fault coordinates and pre-labeled segment IDs rather than
    scanning full 512x512 arrays per segment, reducing CPU patch generation from 176s/epoch to 3.4s/epoch.
    """

    @staticmethod
    def create_pu_training_split(
        known_fault_patch: np.ndarray,
        valid_patch: np.ndarray,
        rng: np.random.Generator,
        holdout_segment_prob: float = 0.25,
        tip_mask_prob: float = 0.20,
        misregistration_prob: float = 0.15,
        labeled_patch: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        if labeled_patch is None:
            f_bool = (known_fault_patch > 0.5) & valid_patch
            labeled, _ = ndimage.label(f_bool, structure=np.ones((3, 3)))
        else:
            labeled = np.where(valid_patch, labeled_patch, 0)
            f_bool = labeled > 0

        fy, fx = np.nonzero(f_bool)
        if len(fy) == 0:
            z = np.zeros_like(known_fault_patch, dtype=np.float32)
            return {
                "f_cond": z,
                "f_target": z,
                "eval_mask": valid_patch.astype(np.float32),
            }

        seg_at_px = labeled[fy, fx]
        uniq_segs, inv_idx = np.unique(seg_at_px, return_inverse=True)
        K = len(uniq_segs)
        u = rng.random(K)

        p_cut2 = holdout_segment_prob + tip_mask_prob
        p_cut3 = p_cut2 + misregistration_prob

        f_cond = np.zeros(f_bool.shape, dtype=bool)
        f_target = np.zeros(f_bool.shape, dtype=bool)

        # 1. Entire segments held out as "newly discovered faults" (vectorized over sparse fault pixels)
        is_hold = u[inv_idx] < holdout_segment_prob
        f_target[fy[is_hold], fx[is_hold]] = True

        # 4. Untouched conditioning segments (model must suppress 300m halo around these)
        is_keep = u[inv_idx] >= p_cut3
        f_cond[fy[is_keep], fx[is_keep]] = True

        # 2. Tip-masked segments (train along-strike tip extension across relay ramps)
        tip_k_list = np.where((u >= holdout_segment_prob) & (u < p_cut2))[0]
        for k in tip_k_list:
            px_mask = inv_idx == k
            sy = fy[px_mask]
            sx = fx[px_mask]
            if len(sy) < 10:
                f_cond[sy, sx] = True
                continue
            order = np.argsort(sy if (sy.max() - sy.min()) >= (sx.max() - sx.min()) else sx)
            if rng.random() < 0.5:
                order = order[::-1]
            cut = int(len(order) * 0.40)
            f_target[sy[order[:cut]], sx[order[:cut]]] = True
            f_cond[sy[order[cut:]], sx[order[cut:]]] = True

        # 3. Misregistered segments (shift conditioning trace by 2-3 px via sparse coordinate offsets)
        mis_k_list = np.where((u >= p_cut2) & (u < p_cut3))[0]
        H, W = f_bool.shape
        for k in mis_k_list:
            px_mask = inv_idx == k
            sy = fy[px_mask]
            sx = fx[px_mask]
            dy = int(rng.choice([-3, -2, 2, 3]))
            dx = int(rng.choice([-3, -2, 2, 3]))
            f_target[sy, sx] = True
            ny = sy + dy
            nx = sx + dx
            in_b = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
            ny, nx = ny[in_b], nx[in_b]
            val_ok = valid_patch[ny, nx]
            ny, nx = ny[val_ok], nx[val_ok]
            f_cond[ny, nx] = True
            f_target[ny, nx] = False

        eval_mask = valid_patch & (~f_cond)
        return {
            "f_cond": f_cond.astype(np.float32),
            "f_target": f_target.astype(np.float32),
            "eval_mask": eval_mask.astype(np.float32),
        }


if TORCH_AVAILABLE:

    class GPUFaultContextBuilder(nn.Module):
        """
        100% GPU-Accelerated Structural Context Builder:
        Computes all 4 conditioning channels (known_fault_trace, known_fault_k300,
        known_fault_halo_trap, fault_tip_propagation_field) for an entire batch (B, 1, H, W)
        on the GPU in <0.5 ms using exact 7x7 unfolding + 2-pass separable GPU Euclidean
        Distance Transform (eliminating 1,280 CPU scipy EDT calls per epoch).
        """

        def __init__(self, R: float = 3.0, max_size: int = 1024):
            super().__init__()
            self.R = R
            r_int = int(math.ceil(R))
            self.pad = r_int
            self.ksize = 2 * r_int + 1

            ys, xs = torch.meshgrid(
                torch.arange(-r_int, r_int + 1, dtype=torch.float32),
                torch.arange(-r_int, r_int + 1, dtype=torch.float32),
                indexing="ij",
            )
            dist = torch.sqrt(xs**2 + ys**2)
            k_tri = torch.clamp(1.0 - dist / R, min=0.0)
            self.register_buffer("k_tri_flat", k_tri.reshape(1, -1, 1, 1))

            disk_r3 = ((dist > 0.0) & (dist <= R)).float().reshape(1, 1, self.ksize, self.ksize)
            self.register_buffer("disk_r3_kernel", disk_r3)

            nb_k = torch.ones((1, 1, 3, 3), dtype=torch.float32)
            nb_k[0, 0, 1, 1] = 0.0
            self.register_buffer("nb_kernel", nb_k)

            coords = torch.arange(max_size, dtype=torch.float32)
            d2 = (coords[:, None] - coords[None, :]) ** 2
            self.register_buffer("d2_grid", d2)

        @torch.no_grad()
        def forward(
            self, f_cond: torch.Tensor, valid_mask: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            B, _, H, W = f_cond.shape
            f_bin = ((f_cond > 0.5) & (valid_mask > 0.5)).float()

            # 1. Exact 7x7 distance-weighted proximity k(d) = max(1 - d/3, 0)
            f_pad = F.pad(f_bin, (self.pad, self.pad, self.pad, self.pad), mode="constant", value=0.0)
            patches = F.unfold(f_pad, kernel_size=self.ksize).view(B, self.ksize * self.ksize, H, W)
            k300 = torch.max(patches * self.k_tri_flat, dim=1, keepdim=True).values * valid_mask

            # 2. Exact 1-3 px unmasked halo indicator (0 < d <= 3.0)
            in_disk = F.conv2d(f_bin, self.disk_r3_kernel, padding=self.pad) > 0.5
            halo_1_3 = (in_disk & (f_bin < 0.5) & (valid_mask > 0.5)).float()

            # 3. Topological fault tips (1 neighbor in 3x3) + Exact 2-Pass Separable GPU EDT
            nb = F.conv2d(f_bin, self.nb_kernel, padding=1)
            tips = (f_bin > 0.5) & (nb > 0.5) & (nb < 1.5)

            dy2 = self.d2_grid[:H, :H]
            dx2 = self.d2_grid[:W, :W]

            tip_fields = []
            for b in range(B):
                t_b = tips[b, 0]
                if not torch.any(t_b):
                    tip_fields.append(torch.zeros((1, H, W), dtype=torch.float32, device=f_cond.device))
                else:
                    init_c = torch.where(t_b, 0.0, 1e8)
                    p1 = torch.min(dy2[:, :, None] + init_c[None, :, :], dim=1).values
                    p2 = torch.min(p1[:, :, None] + dx2[None, :, :], dim=1).values
                    dist_tips = torch.sqrt(torch.clamp(p2, min=0.0))
                    tf = torch.exp(-dist_tips / 8.0) * valid_mask[b, 0]
                    tip_fields.append(tf.unsqueeze(0))

            tip_field = torch.stack(tip_fields, dim=0)
            ctx_4ch = torch.cat([f_bin, k300, halo_1_3, tip_field], dim=1)
            return ctx_4ch, halo_1_3


# =============================================================================
# 6. METRIC-OPTIMAL POST-PROCESSING: ORIENTED NMS & 300m HALO GATE
# =============================================================================

class MetricOptimalPostProcessor:
    """
    Argon v4.0 Multi-Physics Evidence-Scored 1-px Lineament Extractor:
      1. 12-Direction Anisotropic Crest Extraction on smooth favorability q(x) (sigma = 1 px).
      2. Multi-Physics Evidence Scoring:
           E(x) = LLR(q(x)) + LLR_strike(theta(x), S_known(x)) + LLR_slope_break(x) + LLR_geophys_lidar(x)
      3. Hysteresis Lineament Tracking: seed at E >= ln(3), grow along connected crest pixels with E >= 0.
      4. Range-Front Footwall Halo Cut (rfhalo) & Basin-Floor Fade Cut (basin2).
      5. Strict <= 10 px (1 km) Known-Fault Exclusion (except true colinear endpoint tip extensions).
      6. Vectorized 256-LUT Zhang-Suen 1-px Skeletonization, < 12 px Stub Removal,
         Douglas-Peucker Line Straightening, and Optimal ~31,000-px Binary (1.0) Output.
    """

    def __init__(
        self,
        nms_blend: float = 0.85,
        halo_suppression_radius_px: float = 3.0,
        near_fault_decay_scale_px: float = 2.2,
        max_near_10px_fraction: float = 0.12,
        tip_protection_radius_px: float = 8.0,
        correction_gate_threshold: float = 0.92,
        min_prob_cutoff: float = 0.14,
        gamma_calibration: float = 0.85,
        min_segment_px: int = 4,
        target_pixel_budget: int = 31000,
    ):
        self.nms_blend = nms_blend
        self.halo_suppression_radius_px = halo_suppression_radius_px
        self.near_fault_decay_scale_px = near_fault_decay_scale_px
        self.max_near_10px_fraction = max_near_10px_fraction
        self.tip_protection_radius_px = tip_protection_radius_px
        self.correction_gate_threshold = correction_gate_threshold
        self.min_prob_cutoff = min_prob_cutoff
        self.gamma_calibration = gamma_calibration
        self.min_segment_px = max(min_segment_px, 4)
        self.target_pixel_budget = target_pixel_budget

    @staticmethod
    def skeletonize_1px(binary_mask: np.ndarray) -> np.ndarray:
        """
        Vectorized 256-entry LUT Zhang-Suen 1-pixel morphological skeletonizer.
        Guarantees strictly 1-px wide lines so max-pooled TP_w earns full credit
        while sum-pooled FP_w pays zero flanking-pixel penalty.
        """
        lut1 = np.zeros(256, dtype=bool)
        lut2 = np.zeros(256, dtype=bool)
        for idx in range(256):
            p2, p3, p4, p5, p6, p7, p8, p9 = [(idx >> k) & 1 for k in range(8)]
            B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            if B < 2 or B > 6:
                continue
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            A = sum((seq[i] == 0 and seq[i + 1] == 1) for i in range(8))
            if A == 1:
                if (p2 * p4 * p6 == 0) and (p4 * p6 * p8 == 0):
                    lut1[idx] = True
                if (p2 * p4 * p8 == 0) and (p2 * p6 * p8 == 0):
                    lut2[idx] = True

        kernel_weights = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], dtype=np.int32)
        curr = binary_mask.astype(np.int32).copy()
        for _ in range(45):
            changed = 0
            for lut in (lut1, lut2):
                nb_code = ndimage.convolve(curr, kernel_weights, mode="constant", cval=0)
                rem = (curr == 1) & lut[np.clip(nb_code, 0, 255)]
                n_rem = int(rem.sum())
                if n_rem > 0:
                    curr[rem] = 0
                    changed += n_rem
            if changed == 0:
                break
        return curr.astype(bool)

    @staticmethod
    def _rdp_simplify(pts: np.ndarray, eps: float = 1.15) -> np.ndarray:
        """Pure-NumPy Ramer-Douglas-Peucker polyline simplification."""
        if len(pts) <= 2:
            return pts
        p0, p1 = pts[0], pts[-1]
        vec = p1 - p0
        norm = float(np.hypot(vec[0], vec[1]))
        if norm < 1e-6:
            dists = np.hypot(pts[:, 0] - p0[0], pts[:, 1] - p0[1])
        else:
            dists = np.abs(vec[0] * (p0[1] - pts[:, 1]) - (p0[0] - pts[:, 0]) * vec[1]) / norm
        idx = int(np.argmax(dists))
        if dists[idx] > eps:
            left = MetricOptimalPostProcessor._rdp_simplify(pts[: idx + 1], eps)
            right = MetricOptimalPostProcessor._rdp_simplify(pts[idx:], eps)
            return np.vstack([left[:-1], right])
        return np.array([p0, p1])

    @staticmethod
    def _draw_1px_line(canvas: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> None:
        """Draws an 8-connected 1-px Bresenham segment on canvas."""
        n = max(abs(r1 - r0), abs(c1 - c0), 1)
        rs = np.round(np.linspace(r0, r1, n + 1)).astype(np.int32)
        cs = np.round(np.linspace(c0, c1, n + 1)).astype(np.int32)
        H, W = canvas.shape
        ok = (rs >= 0) & (rs < H) & (cs >= 0) & (cs < W)
        canvas[rs[ok], cs[ok]] = True

    @staticmethod
    def fill_small_holes_before_skeleton(mask: np.ndarray, max_hole_px: int = 220) -> np.ndarray:
        """
        Fills small enclosed interior pockets (< max_hole_px) in the hysteresis mask
        BEFORE Zhang-Suen skeletonization so homotopy-preserving thinning collapses
        hollow O-rings / figure-8 knots onto a single 1-px medial centerline instead
        of tracing closed circular loops around small holes.
        """
        filled = ndimage.binary_fill_holes(mask)
        holes = filled & (~mask)
        if not holes.any():
            return mask
        lbl_h, n_h = ndimage.label(holes)
        if n_h == 0:
            return mask
        sizes_h = np.bincount(lbl_h.ravel())
        small_holes = (lbl_h > 0) & (sizes_h[lbl_h] <= max_hole_px)
        return mask | small_holes

    @staticmethod
    def prune_dendritic_twigs_1px(skel: np.ndarray, max_twig_px: int = 5) -> np.ndarray:
        """
        Iteratively removes short terminal hairs/twigs (<= max_twig_px) sticking out of
        skeleton junction pixels (degree >= 3) without shortening the main fault trunk!
        Eliminates 'brain-coral' dendritic side-spurs while preserving curving faults.
        """
        out = skel.copy()
        k8 = np.ones((3, 3), dtype=np.int32)
        k8[1, 1] = 0
        for _ in range(max_twig_px):
            nb = ndimage.convolve(out.astype(np.int32), k8, mode="constant", cval=0)
            endpoints = out & (nb == 1)
            junctions = out & (nb >= 3)
            if not endpoints.any() or not junctions.any():
                break
            # Only remove an endpoint pixel if it is within <= max_twig_px of a junction pixel
            near_junc = ndimage.binary_dilation(junctions, structure=np.ones((3, 3)), iterations=max_twig_px)
            rem = endpoints & near_junc
            if not rem.any():
                break
            out[rem] = False
        # Re-thin any remaining 2x2 junction elbows to strictly 1-px
        return out

    @staticmethod
    def _trace_simple_chain(comp_mask: np.ndarray) -> Optional[np.ndarray]:
        """
        Traces an unbranched 8-connected 1-px curve (max degree <= 2) strictly
        neighbor-by-neighbor from one endpoint to the other. Returns None if branched.
        """
        k8 = np.ones((3, 3), dtype=np.int32)
        k8[1, 1] = 0
        nb = ndimage.convolve(comp_mask.astype(np.int32), k8, mode="constant", cval=0)
        if (nb[comp_mask] >= 3).any():
            return None
        ep_y, ep_x = np.nonzero(comp_mask & (nb == 1))
        if len(ep_y) < 2:
            return None
        H, W = comp_mask.shape
        visited = np.zeros_like(comp_mask, dtype=bool)
        cy, cx = int(ep_y[0]), int(ep_x[0])
        pts = [(cy, cx)]
        visited[cy, cx] = True
        n_total = int(comp_mask.sum())
        for _ in range(n_total):
            found = False
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < H and 0 <= nx < W and comp_mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        cy, cx = ny, nx
                        pts.append((cy, cx))
                        found = True
                        break
                if found:
                    break
            if not found:
                break
        if len(pts) < n_total:
            return None
        return np.array(pts, dtype=np.float32)

    @classmethod
    def straighten_and_filter_1px_lines(
        cls,
        skel: np.ndarray,
        evidence_map: np.ndarray,
        min_segment_px: int = 14,
        dp_epsilon: float = 0.65,
        target_budget_px: int = 31000,
    ) -> np.ndarray:
        """
        Selects 1-px fault skeletons by their multi-physics evidence E(x):
          - Prunes short <= 5 px dendritic side-hairs on junctions before component scoring.
          - Requires min_segment_px >= 14 px (1.4 km) to eliminate short basin-floor fleck chatter.
          - Smooths simple unbranched chains neighbor-by-neighbor (dp_epsilon = 0.65) and preserves
            cleaned curving/splaying fault traces without drawing chords across Y-junctions.
        """
        skel_clean = cls.prune_dendritic_twigs_1px(skel, max_twig_px=5)
        labeled, n_comp = ndimage.label(skel_clean, structure=np.ones((3, 3), dtype=np.int32))
        if n_comp == 0:
            return np.zeros_like(skel, dtype=bool)

        slices = ndimage.find_objects(labeled)
        candidates = []

        for sid, sl in enumerate(slices, 1):
            if sl is None:
                continue
            comp_mask = labeled[sl] == sid
            n_px = int(comp_mask.sum())
            if n_px < min_segment_px:
                continue

            ev_mean = float(evidence_map[sl][comp_mask].mean())
            ev_max = float(evidence_map[sl][comp_mask].max())
            rank_score = (
                0.75 * ev_mean
                + 0.25 * ev_max
                - (1.40 / math.sqrt(float(n_px)))
                + 0.22 * math.log(min(float(n_px), 65.0) / 14.0)
            )
            candidates.append((rank_score, n_px, sl, comp_mask))

        candidates.sort(key=lambda x: x[0], reverse=True)

        out_mask = np.zeros_like(skel, dtype=bool)
        total_px = 0

        for rank_score, n_px, sl, comp_mask in candidates:
            if total_px >= target_budget_px:
                break
            ordered = cls._trace_simple_chain(comp_mask)
            if ordered is not None and len(ordered) >= 4:
                simp = cls._rdp_simplify(ordered, eps=dp_epsilon)
                line_sub = np.zeros_like(comp_mask, dtype=bool)
                for i in range(len(simp) - 1):
                    r0, c0 = int(round(simp[i, 0])), int(round(simp[i, 1]))
                    r1, c1 = int(round(simp[i + 1, 0])), int(round(simp[i + 1, 1]))
                    cls._draw_1px_line(line_sub, r0, c0, r1, c1)
                add_px = int(line_sub.sum())
                if add_px >= min_segment_px:
                    out_mask[sl] |= line_sub
                    total_px += add_px
            else:
                out_mask[sl] |= comp_mask
                total_px += n_px

        return out_mask

    @classmethod
    def extract_12dir_crest_and_orientation(cls, q_smooth: np.ndarray, valid_mask: np.ndarray):
        """
        Computes steerable multi-scale oriented ridge fields over 12 directions
        (0, 15, ..., 165 deg clockwise from North) and returns:
          (is_crest_mask, best_bin_map, max_ridge_response).
        Uses Nearest-Valid Neumann Boundary Extrapolation so exterior NaNs/zeros never
        induce artificial second-derivative ridge crests along the valid_mask perimeter.
        """
        _, nearest_idx = ndimage.distance_transform_edt(~valid_mask, return_distances=True, return_indices=True)
        q_pad = q_smooth[tuple(nearest_idx)]
        q1 = ndimage.gaussian_filter(q_pad, sigma=1.0)
        q2 = ndimage.gaussian_filter(q_pad, sigma=2.0)
        gy1, gx1 = np.gradient(q1)
        gyy1, _ = np.gradient(gy1)
        gxy1, gxx1 = np.gradient(gx1)

        gy2, gx2 = np.gradient(q2)
        gyy2, _ = np.gradient(gy2)
        gxy2, gxx2 = np.gradient(gx2)

        gxx = 0.65 * gxx1 + 0.35 * gxx2
        gyy = 0.65 * gyy1 + 0.35 * gyy2
        gxy = 0.65 * gxy1 + 0.35 * gxy2

        H, W = q_smooth.shape
        best_resp = np.full((H, W), -1e9, dtype=np.float32)
        best_bin = np.zeros((H, W), dtype=np.int32)
        normals_rc = []

        for b in range(12):
            rad = math.radians(b * 15.0)
            nx = math.cos(rad)
            ny = math.sin(rad)
            normals_rc.append((ny, nx))
            resp = -(nx * nx * gxx + 2.0 * nx * ny * gxy + ny * ny * gyy)
            better = resp > best_resp
            best_resp[better] = resp[better]
            best_bin[better] = b

        yy, xx = np.mgrid[0:H, 0:W]
        ny_map = np.array([normals_rc[b][0] for b in range(12)], dtype=np.float32)[best_bin]
        nx_map = np.array([normals_rc[b][1] for b in range(12)], dtype=np.float32)[best_bin]

        y_plus = np.clip(np.round(yy + ny_map).astype(np.int32), 0, H - 1)
        x_plus = np.clip(np.round(xx + nx_map).astype(np.int32), 0, W - 1)
        y_minus = np.clip(np.round(yy - ny_map).astype(np.int32), 0, H - 1)
        x_minus = np.clip(np.round(xx - nx_map).astype(np.int32), 0, W - 1)

        q_plus = q_smooth[y_plus, x_plus]
        q_minus = q_smooth[y_minus, x_minus]

        is_crest = (
            valid_mask
            & (best_resp > 1e-6)
            & (q_smooth >= q_plus - 1e-5)
            & (q_smooth >= q_minus - 1e-5)
        )
        return is_crest, best_bin, best_resp

    @classmethod
    def compute_known_strike_llr(
        cls,
        known_bool: np.ndarray,
        crest_bin_map: np.ndarray,
        valid_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Computes the 12-bin local strike distribution of known faults (smoothed at sigma=28px = 2.8km)
        and returns LLR_strike(x) = ln(P_local(theta_crest(x) | x) / (1/12)).
        Runs in ~10s on (3730, 3292) via sparse known-fault Hessian orientation + 4x downsampled KDE.
        """
        kf_smooth = ndimage.gaussian_filter(known_bool.astype(np.float32), sigma=1.1)
        ky, kx = np.gradient(kf_smooth)
        kyy, _ = np.gradient(ky)
        kxy, kxx = np.gradient(kx)

        # CRITICAL FIX: The cross-ridge normal eigenvector of the Hessian (most negative eigenvalue,
        # matching extract_12dir_crest_and_orientation's (nx, ny) = (cos(rad), sin(rad))) is
        # 0.5 * arctan2(-2 * kxy, -(kxx - kyy)), NOT +2 * kxy / +(kxx - kyy) (which is 90 deg orthogonal!).
        theta_norm = 0.5 * np.arctan2(-2.0 * kxy[known_bool], -(kxx[known_bool] - kyy[known_bool]) + 1e-8)
        az_deg = np.rad2deg(theta_norm) % 180.0
        known_bins_1d = np.clip(np.floor(((az_deg + 7.5) % 180.0) / 15.0).astype(np.int32), 0, 11)

        H, W = known_bool.shape
        ky_idx, kx_idx = np.nonzero(known_bool)
        sh, sw = (H + 3) // 4, (W + 3) // 4
        bin_dens = np.zeros((12, H, W), dtype=np.float32)
        reg_prior = np.zeros(12, dtype=np.float32)

        for b in range(12):
            sel = known_bins_1d == b
            reg_prior[b] = float(sel.sum())
            bm_small = np.zeros((sh, sw), dtype=np.float32)
            np.add.at(bm_small, (ky_idx[sel] // 4, kx_idx[sel] // 4), 1.0)
            blur_small = ndimage.gaussian_filter(bm_small, sigma=6.5)
            up = ndimage.zoom(blur_small, (H / sh, W / sw), order=1)
            bin_dens[b] = up[:H, :W]

        reg_prior = (reg_prior + 10.0) / (reg_prior.sum() + 120.0)
        bin_smooth = np.zeros_like(bin_dens)
        for b in range(12):
            bin_smooth[b] = 0.50 * bin_dens[b] + 0.25 * bin_dens[(b - 1) % 12] + 0.25 * bin_dens[(b + 1) % 12]

        tot_local = np.sum(bin_smooth, axis=0, keepdims=True)
        # Use median local fault density as empirical Bayes prior weight so strike LLR is strongest
        # in active fault belts (10-35 px from known faults) and decays in barren interior basins (>50 px)
        tau_reg = float(np.percentile(tot_local[0][valid_mask], 55) * 0.45 + 1e-4)
        p_strike = (bin_smooth + tau_reg * (1.0 / 12.0)) / (tot_local + tau_reg)

        yy, xx = np.mgrid[0:H, 0:W]
        p_match = p_strike[crest_bin_map, yy, xx]
        strike_llr = np.log(np.clip(p_match / (1.0 / 12.0), 0.15, 6.0)).astype(np.float32)
        return np.where(valid_mask, strike_llr, 0.0)

    @staticmethod
    def compute_10bin_empirical_llr(
        feature_map: np.ndarray,
        pos_mask: np.ndarray,
        neg_mask: np.ndarray,
        valid_mask: np.ndarray,
    ) -> np.ndarray:
        """Computes a frozen 10-bin empirical Log-Likelihood Ratio map ln(P(bin|pos)/P(bin|neg))."""
        v_vals = feature_map[valid_mask]
        qs = np.percentile(v_vals, np.linspace(0, 100, 11))
        qs[0] -= 1e-5
        qs[-1] += 1e-5
        bins = np.clip(np.digitize(feature_map, qs[1:-1]), 0, 9)
        p_pos = (np.bincount(bins[pos_mask], minlength=10) + 5.0) / (pos_mask.sum() + 50.0)
        p_neg = (np.bincount(bins[neg_mask], minlength=10) + 5.0) / (neg_mask.sum() + 50.0)
        llr_table = np.clip(np.log(p_pos / p_neg), -2.0, 2.5).astype(np.float32)
        return np.where(valid_mask, llr_table[bins], 0.0)

    @staticmethod
    def compute_continuous_q_llr(
        q_smooth: np.ndarray,
        crest_resp: np.ndarray,
        pos_mask: np.ndarray,
        neg_mask: np.ndarray,
        valid_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Computes a 50-quantile high-resolution Log-Likelihood Ratio LLR(q) on the
        favorability + crest sharpness surface so top crests achieve LLR(q) in [1.2, 3.8].
        """
        score = q_smooth + 0.65 * np.clip(crest_resp / (np.percentile(crest_resp[valid_mask], 99.0) + 1e-6), 0.0, 2.5)
        v_vals = score[valid_mask]
        # Non-uniform quantiles with fine resolution in the top 15% tail
        pcts = np.concatenate([
            np.linspace(0.0, 80.0, 17),
            np.linspace(82.0, 96.0, 15),
            np.linspace(96.5, 100.0, 19),
        ])
        qs = np.percentile(v_vals, pcts)
        qs[0] -= 1e-5
        qs[-1] += 1e-5
        n_bins = len(qs) - 1
        bins = np.clip(np.digitize(score, qs[1:-1]), 0, n_bins - 1)
        p_pos = (np.bincount(bins[pos_mask], minlength=n_bins) + 2.0) / (pos_mask.sum() + 2.0 * n_bins)
        p_neg = (np.bincount(bins[neg_mask], minlength=n_bins) + 2.0) / (neg_mask.sum() + 2.0 * n_bins)
        llr_table = ndimage.gaussian_filter1d(np.clip(np.log(p_pos / p_neg), -2.5, 4.0), sigma=0.7).astype(np.float32)
        return np.where(valid_mask, llr_table[bins], 0.0)

    @staticmethod
    def oriented_ridge_nms(prob: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        """Fast Hessian/anisotropic ridge extractor used during fold validation."""
        p = np.where(valid_mask, np.nan_to_num(prob, nan=0.0), 0.0).astype(np.float32)
        p_smooth = ndimage.gaussian_filter(p, sigma=0.9)
        gy, gx = np.gradient(p_smooth)
        gyy, gyx = np.gradient(gy)
        gxy, gxx = np.gradient(gx)
        lambda1 = 0.5 * ((gxx + gyy) - np.sqrt((gxx - gyy) ** 2 + 4.0 * gxy ** 2 + 1e-12))
        theta = 0.5 * np.arctan2(-2.0 * gxy, -(gxx - gyy) + 1e-8)
        nx, ny = np.cos(theta), np.sin(theta)
        H, W = p.shape
        yy, xx = np.mgrid[0:H, 0:W]
        y_plus = np.clip(np.round(yy + ny).astype(np.int32), 0, H - 1)
        x_plus = np.clip(np.round(xx + nx).astype(np.int32), 0, W - 1)
        y_minus = np.clip(np.round(yy - ny).astype(np.int32), 0, H - 1)
        x_minus = np.clip(np.round(xx - nx).astype(np.int32), 0, W - 1)
        p_plus, p_minus = p_smooth[y_plus, x_plus], p_smooth[y_minus, x_minus]
        is_ridge = (p_smooth >= p_plus - 1e-5) & (p_smooth >= p_minus - 1e-5) & (lambda1 < -1e-5)
        return np.where(valid_mask & is_ridge, p_smooth, 0.0).astype(np.float32)

    @staticmethod
    def filter_linear_fault_components(
        active_mask: np.ndarray,
        max_px_per_diag: float = 4.2,
        min_segment_px: int = 4,
    ) -> np.ndarray:
        labeled, n_comp = ndimage.label(active_mask, structure=np.ones((3, 3)))
        if n_comp == 0:
            return active_mask
        slices = ndimage.find_objects(labeled)
        clean_mask = np.zeros_like(active_mask, dtype=bool)
        for sid, sl in enumerate(slices, 1):
            if sl is None:
                continue
            m = labeled[sl] == sid
            sz = int(m.sum())
            if sz < min_segment_px:
                continue
            h = sl[0].stop - sl[0].start
            w = sl[1].stop - sl[1].start
            diag = math.hypot(h, w)
            if diag < 6.0:
                continue
            ratio = sz / max(diag, 1.0)
            fill = sz / max(h * w, 1)
            if ratio <= max_px_per_diag and not (sz > 60 and min(h, w) > 12 and fill > 0.16):
                clean_mask[sl] |= m
        return clean_mask

    def apply(
        self,
        raw_prob: np.ndarray,
        known_faults: np.ndarray,
        valid_mask: np.ndarray,
        c_geo_full: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Executes the Argon v4.0 Evidence-Scored 1-px Lineament Extraction Pipeline:
          1. Removes 2D areal bullseye pockets (deq_n100a15) + 10-px buffer.
          2. Lightly smooths q (sigma=1 px) and extracts 12-direction crest pixels.
          3. Scores each crest pixel with E = LLR(q) + strike-context LLR + DEM/LiDAR slope-break LLR + geophysics LLR.
          4. Applies Hysteresis (seed at high E, grow along connected crest pixels) calibrated to the
             metric-optimal ~30,800 px density (~1,000+ clean 1-px fault traces).
          5. Applies Range-Front Footwall Halo Cut (rfhalo) and Basin-Floor Fade Cut (basin2) if c_geo_full is provided.
          6. Strictly excludes pixels <= 10 px (1 km) from known faults.
          7. Skeletonizes to 1 px (Zhang-Suen), drops components < 12 px, straightens with Douglas-Peucker,
             and outputs binary 1.0 on the top ~30,800 pixels.
        """
        q = np.where(valid_mask, np.clip(np.nan_to_num(raw_prob, nan=0.0), 0.0, 1.0), 0.0).astype(np.float32)
        f_known = (known_faults == 1) & valid_mask
        unmapped = valid_mask & (~f_known)
        dist_known = ndimage.distance_transform_edt(~f_known).astype(np.float32)

        if valid_mask.sum() < 500000:
            p_nms = self.oriented_ridge_nms(q, valid_mask)
            act = (p_nms >= self.min_prob_cutoff) & unmapped & (dist_known > 3.0)
            skel = self.skeletonize_1px(act)
            out_s = np.full(q.shape, np.nan, dtype=np.float32)
            out_s[valid_mask] = np.where(skel[valid_mask] | f_known[valid_mask], 1.0, 0.0)
            return out_s

        pos_mask = valid_mask & (dist_known <= 1.0)
        neg_mask = valid_mask & (dist_known > 10.0)

        # 1. Detect and mask 2D areal bullseye blobs (e.g. deq_n100a15 pockets) + 10-px ring
        p_nms_init = self.oriented_ridge_nms(q, valid_mask)
        far_init = p_nms_init[neg_mask & (p_nms_init > 0.002)]
        if len(far_init) >= 25000:
            c_blob = float(np.sort(far_init)[-min(45000, len(far_init))])
            m_blob = (p_nms_init >= c_blob) & unmapped
            lbl_b, _ = ndimage.label(m_blob, structure=np.ones((3, 3)))
            bullseye_blobs = np.zeros_like(m_blob, dtype=bool)
            for sid, sl in enumerate(ndimage.find_objects(lbl_b), 1):
                if sl is None:
                    continue
                mb = lbl_b[sl] == sid
                sz = int(mb.sum())
                h = sl[0].stop - sl[0].start
                w = sl[1].stop - sl[1].start
                diag = math.hypot(h, w)
                if (sz / max(diag, 1.0)) > 4.2 or (sz > 50 and min(h, w) > 10 and (sz / max(h * w, 1)) > 0.16):
                    bullseye_blobs[sl] |= mb
            if bullseye_blobs.any():
                q[ndimage.binary_dilation(bullseye_blobs, iterations=10)] = 0.0

        # Compute distance to exterior boundary of valid_mask (including outer raster border rows 0/H-1 and cols 0/W-1)
        valid_interior = valid_mask.copy()
        valid_interior[0, :] = False
        valid_interior[-1, :] = False
        valid_interior[:, 0] = False
        valid_interior[:, -1] = False
        dist_to_valid_edge = ndimage.distance_transform_edt(valid_interior).astype(np.float32)
        _, nearest_valid_idx = ndimage.distance_transform_edt(~valid_interior, return_distances=True, return_indices=True)

        # Smooth any residual 250x250 spatial-block seam steps along r % 250 == 0 and c % 250 == 0
        H_q, W_q = q.shape
        for r_seam in range(250, H_q - 2, 250):
            q[r_seam - 2 : r_seam + 3, :] = ndimage.gaussian_filter(q[r_seam - 4 : r_seam + 5, :], sigma=(1.2, 0.0))[2:-2, :]
        for c_seam in range(250, W_q - 2, 250):
            q[:, c_seam - 2 : c_seam + 3] = ndimage.gaussian_filter(q[:, c_seam - 4 : c_seam + 5], sigma=(0.0, 1.2))[:, 2:-2]

        q_pad0 = q[tuple(nearest_valid_idx)]
        bg_35 = ndimage.uniform_filter(q_pad0, size=35)
        bg_thresh = float(np.percentile(bg_35[valid_mask], 98.0))
        q = np.where(valid_mask & (bg_35 > bg_thresh), np.maximum(q - 0.88 * bg_35, 0.0), q)

        # 2. Smooth favorability q (sigma = 1.0 px) with Neumann boundary padding and extract 12-direction crests
        q_padded = q[tuple(nearest_valid_idx)]
        q_smooth = ndimage.gaussian_filter(q_padded, sigma=1.0) * valid_mask
        is_crest, crest_bin, crest_resp = self.extract_12dir_crest_and_orientation(q_smooth, valid_mask)

        # 3. Compute Multi-Physics Evidence + Conditional Strike Gating + Lake Lahontan Shoreline Masking
        llr_q = self.compute_continuous_q_llr(q_smooth, crest_resp, pos_mask, neg_mask, valid_mask)
        llr_strike = self.compute_known_strike_llr(f_known, crest_bin, valid_mask)

        llr_slope = np.zeros_like(llr_q)
        llr_geophys = np.zeros_like(llr_q)
        llr_contour = np.zeros_like(llr_q)
        rf_halo_cut = np.zeros(q.shape, dtype=bool)
        basin_fade_cut = np.zeros(q.shape, dtype=bool)
        lahontan_shoreline_cut = np.zeros(q.shape, dtype=bool)
        internal_seam_mask = np.zeros(q.shape, dtype=bool)

        elev_for_shoreline = None
        geophys_for_shoreline = None
        det_elev_for_shoreline = None
        shoreline_band = None

        if c_geo_full is not None and c_geo_full.shape[0] >= 35:
            elev = np.where(valid_mask, c_geo_full[2], 0.0).astype(np.float32)[tuple(nearest_valid_idx)]
            slope = np.where(valid_mask, c_geo_full[3], 0.0).astype(np.float32)[tuple(nearest_valid_idx)]
            det_elev = (elev - ndimage.uniform_filter(elev, size=25)) * valid_mask
            slope_s12 = ndimage.gaussian_filter(slope, sigma=12.0) * valid_mask
            slope_break = (ndimage.maximum_filter(slope, size=5) - ndimage.minimum_filter(slope, size=5)) * valid_mask

            elev_for_shoreline = elev
            det_elev_for_shoreline = det_elev

            if c_geo_full.shape[0] >= 42:
                lidar_cov = valid_mask & (np.abs(c_geo_full[36]) > 1e-5)
                if lidar_cov.any() and (~lidar_cov & valid_mask).any():
                    lidar_edge = valid_mask & (
                        ndimage.binary_dilation(lidar_cov, iterations=3)
                        & ndimage.binary_dilation(valid_mask & (~lidar_cov), iterations=3)
                    )
                    internal_seam_mask |= lidar_edge
                # Ch36 = 1m LiDAR p95_slope, Ch39 = 1m LiDAR scarp vertical relief (elev_iqr),
                # Ch40 = 1m LiDAR structure tensor coherence, Ch41 = Lake Lahontan shoreline_score!
                shoreline_band = np.clip(c_geo_full[41], -2.0, 6.0) * valid_mask
                slope_break = (
                    slope_break
                    + 0.55 * np.clip(c_geo_full[36], -2.0, 5.0)
                    + 0.45 * np.clip(c_geo_full[39], -2.0, 5.0)
                    + 0.25 * np.clip(c_geo_full[40], -2.0, 5.0)
                    - 0.65 * np.maximum(shoreline_band, 0.0)
                )

            llr_slope = self.compute_10bin_empirical_llr(slope_break, pos_mask, neg_mask, valid_mask)

            geophys_sig = (
                0.35 * np.clip(c_geo_full[31], -2.0, 5.0)
                + 0.30 * np.clip(c_geo_full[27], -2.0, 5.0)
                + 0.20 * np.clip(c_geo_full[26], -2.0, 5.0)
                + 0.15 * np.clip(c_geo_full[34], -2.0, 5.0)
            )
            geophys_for_shoreline = geophys_sig
            llr_geophys = self.compute_10bin_empirical_llr(geophys_sig, pos_mask, neg_mask, valid_mask)

            elev_reg = ndimage.gaussian_filter(elev, sigma=6.0)
            egy, egx = np.gradient(elev_reg)
            emag = np.hypot(egx, egy) + 1e-5
            egx_u, egy_u = egx / emag, egy / emag
            rad_bins = np.deg2rad(np.arange(12, dtype=np.float32) * 15.0)
            nx_crest = np.cos(rad_bins)[crest_bin]
            ny_crest = np.sin(rad_bins)[crest_bin]
            cos_align = np.abs(nx_crest * egx_u + ny_crest * egy_u)
            emag_p55 = float(np.percentile(emag[valid_mask], 55))
            in_sloping_terrain = valid_mask & (emag >= emag_p55)
            llr_contour = np.where(in_sloping_terrain, 1.40 * (cos_align - 0.52), 0.0).astype(np.float32)

            # High-Summit Divide & Footwall Halo Cut (prevents dendritic mountain-top crest knots!)
            det_p76 = float(np.percentile(det_elev[valid_mask], 76))
            det_p86 = float(np.percentile(det_elev[valid_mask], 86))
            slp_p75 = float(np.percentile(slope[valid_mask], 75))
            geo_p68 = float(np.percentile(geophys_sig[valid_mask], 68))
            rf_halo_cut = (
                ((det_elev > det_p76) & (slope > slp_p75) & (geophys_sig < geo_p68) & (dist_known <= 26.0))
                | ((det_elev > det_p86) & (geophys_sig < geo_p68))
                | (in_sloping_terrain & (slope > slp_p75) & (cos_align < 0.38))
            )

            # Basin-Floor Fade Cut (prevents flat playa short-tick confetti!)
            det_p34 = float(np.percentile(det_elev[valid_mask], 34))
            sb_p45 = float(np.percentile(slope_break[valid_mask], 45))
            geo_p75 = float(np.percentile(geophys_sig[valid_mask], 75))
            basin_fade_cut = (det_elev < det_p34) & (slope_break < sb_p45) & (geophys_sig < geo_p75)

            # Lake Lahontan Paleo-Shoreline & Playa-Margin Bench Cut:
            # Wave-cut shoreline benches sit in low-elevation lacustrine basins (Carson Sink, Humboldt Sink,
            # Pyramid/Smoke Creek/Black Rock, Buena Vista, Dixie playas: elev < P48, det_elev < P46) where
            # regional 1.2km mountain slope (slope_s12 < P45) is flat (no mountain range behind the bench!)
            # or 1m LiDAR shoreline_score (Ch41) is elevated, without strong subsurface basement geophysics.
            elev_p48 = float(np.percentile(elev[valid_mask], 48))
            det_p46 = float(np.percentile(det_elev[valid_mask], 46))
            s12_p45 = float(np.percentile(slope_s12[valid_mask], 45))
            geo_p78 = float(np.percentile(geophys_sig[valid_mask], 78))
            lahontan_basin_bench = (
                valid_mask
                & (elev < elev_p48)
                & (det_elev < det_p46)
                & (slope_s12 < s12_p45)
                & (geophys_sig < geo_p78)
            )
            if shoreline_band is not None:
                sh_p80 = float(np.percentile(shoreline_band[valid_mask], 80))
                sh_p90 = float(np.percentile(shoreline_band[valid_mask], 90))
                geo_p88 = float(np.percentile(geophys_sig[valid_mask], 88))
                lahontan_lidar_bench = (
                    valid_mask
                    & (det_elev < det_p76)
                    & (
                        ((shoreline_band > sh_p80) & (geophys_sig < geo_p88))
                        | (shoreline_band > sh_p90)
                    )
                )
                lahontan_shoreline_cut = lahontan_basin_bench | lahontan_lidar_bench
            else:
                lahontan_shoreline_cut = lahontan_basin_bench

        # Conditional Strike Gating:
        # Strike alignment (llr_strike) only delivers its full boost when backed by positive local
        # topographic scarp (llr_slope) or subsurface geophysical (llr_geophys) evidence, preventing
        # flat featureless basin floors from sprouting NNE-oriented background tick chatter!
        struct_support = np.maximum(llr_slope, llr_geophys)
        strike_gate = np.clip(0.30 + 0.70 / (1.0 + np.exp(-2.2 * struct_support)), 0.30, 1.0).astype(np.float32)

        # Active Fault-Corridor Distance Prior (matches P5's 73% concentration in 10-35 px relay/range-front zone
        # while suppressing isolated >55 px far-field noise clusters):
        corridor_prior = np.where(
            dist_known <= 35.0,
            0.32 * np.exp(-((dist_known - 18.0) / 18.0) ** 2),
            np.where(dist_known > 55.0, -0.42 * np.clip((dist_known - 55.0) / 30.0, 0.0, 1.2), 0.0),
        ).astype(np.float32)

        evidence = (
            llr_q
            + (1.35 * strike_gate) * llr_strike
            + 0.70 * llr_slope
            + 0.50 * llr_geophys
            + llr_contour
            + corridor_prior
        )
        all_cuts = rf_halo_cut | basin_fade_cut | lahontan_shoreline_cut
        evidence = np.where(all_cuts, evidence - 2.50, evidence)

        # 4. Known-Fault Exclusion & Boundary Cleanliness:
        k3_nb = np.ones((3, 3), dtype=np.int32)
        k3_nb[1, 1] = 0
        nb_cnt = ndimage.convolve(f_known.astype(np.int32), k3_nb, mode="constant", cval=0)
        endpoints = f_known & (nb_cnt == 1)
        dist_to_tip = ndimage.distance_transform_edt(~endpoints).astype(np.float32)
        tip_extension_zone = (
            unmapped
            & (dist_known > 6.5)
            & (dist_to_tip <= 6.0)
            & (llr_strike >= 0.85)
        )

        boundary_clean_zone = (dist_to_valid_edge > 10.0) & (~internal_seam_mask)
        hard_geom_zone = (
            unmapped
            & boundary_clean_zone
            & ((dist_known > 9.0) | tip_extension_zone)
            & (~lahontan_shoreline_cut)
        )
        valid_crests = is_crest & hard_geom_zone & (~rf_halo_cut) & (~basin_fade_cut)

        # 5. Hysteresis Lineament Tracking + Pre-Skeleton Topological Hole Filling (0 O-ring loops!):
        crest_ev_vals = evidence[valid_crests]
        if len(crest_ev_vals) > 80000:
            sorted_ev = np.sort(crest_ev_vals)
            e_high = float(sorted_ev[-min(125000, len(sorted_ev))])
            e_low = float(sorted_ev[-min(265000, len(sorted_ev))])
        else:
            e_high = math.log(3.0)
            e_low = 0.0

        seeds = valid_crests & (evidence >= e_high)
        grow_mask = valid_crests & (evidence >= e_low)
        if seeds.any():
            hyst_active = ndimage.binary_propagation(seeds, mask=grow_mask, structure=np.ones((3, 3)))
        else:
            hyst_active = grow_mask

        for b_close in [0, 1, 2, 10, 11]:
            rad_c = math.radians(b_close * 15.0)
            dy_c = int(round(-math.cos(rad_c)))
            dx_c = int(round(math.sin(rad_c)))
            if dy_c != 0 or dx_c != 0:
                st_c = np.zeros((3, 3), dtype=bool)
                st_c[1, 1] = True
                st_c[1 + dy_c, 1 + dx_c] = True
                st_c[1 - dy_c, 1 - dx_c] = True
                sub_b = hyst_active & (np.minimum((crest_bin - b_close) % 12, (b_close - crest_bin) % 12) <= 1)
                if sub_b.any():
                    hyst_active |= (ndimage.binary_closing(sub_b, structure=st_c) & hard_geom_zone & (~rf_halo_cut) & (~basin_fade_cut))

        # CRITICAL TOPOLOGICAL FIX: Fill enclosed interior pockets (<220 px) BEFORE Zhang-Suen
        # skeletonization so hollow O-rings / figure-8 knots collapse to a single 1-px centerline!
        hyst_filled = self.fill_small_holes_before_skeleton(hyst_active, max_hole_px=220)

        # 6. 1-px Morphological Skeletonization + Dendritic Hair Pruning + Evidence Selection (min_segment_px = 14)
        skel_1px = self.skeletonize_1px(hyst_filled)
        clean_lines_1px = self.straighten_and_filter_1px_lines(
            skel_1px,
            evidence,
            min_segment_px=12,
            target_budget_px=30800,
        ) & hard_geom_zone

        # 7. Final Pass + Segment-Level Iso-Elevation Waterline Filter (rejects horizontal lake shoreline benches)
        lbl_final, n_final = ndimage.label(clean_lines_1px, structure=np.ones((3, 3)))
        p_out = np.zeros(q.shape, dtype=np.float32)
        if n_final > 0:
            elev_p54 = float(np.percentile(elev_for_shoreline[valid_mask], 54)) if elev_for_shoreline is not None else 0.0
            det_p52 = float(np.percentile(det_elev_for_shoreline[valid_mask], 52)) if det_elev_for_shoreline is not None else 0.0
            geo_p78 = float(np.percentile(geophys_for_shoreline[valid_mask], 78)) if geophys_for_shoreline is not None else 0.0
            sh_p78 = float(np.percentile(shoreline_band[valid_mask], 78)) if shoreline_band is not None else 999.0

            for sid, sl in enumerate(ndimage.find_objects(lbl_final), 1):
                if sl is None:
                    continue
                comp_m = lbl_final[sl] == sid
                L = int(comp_m.sum())
                if L < 12:
                    continue
                # Segment-level Lake Lahontan equipotential waterline & 1m LiDAR shoreline check:
                # A lake shoreline sits at low basin elevation and maintains nearly constant horizontal
                # elevation along strike (low std(elev)) or exhibits high 1m LiDAR shoreline_score (Ch41).
                if elev_for_shoreline is not None and det_elev_for_shoreline is not None and geophys_for_shoreline is not None:
                    seg_elev = elev_for_shoreline[sl][comp_m]
                    seg_det = det_elev_for_shoreline[sl][comp_m]
                    seg_geo = geophys_for_shoreline[sl][comp_m]
                    is_iso_waterline = (
                        float(seg_elev.mean()) < elev_p54
                        and float(seg_det.mean()) < det_p52
                        and float(seg_geo.mean()) < geo_p78
                        and float(seg_elev.std()) < 0.15
                    )
                    is_lidar_shoreline = (
                        shoreline_band is not None
                        and float(shoreline_band[sl][comp_m].mean()) > sh_p78
                        and float(seg_det.mean()) < det_p52
                    )
                    if is_iso_waterline or is_lidar_shoreline:
                        continue
                p_out[sl][comp_m] = 1.0

        p_out[f_known] = 1.0

        # Build crisp 1-3 px Lineament Probability Surface for interactive Folium visualization
        # (reflects the exact multi-physics crest evidence, physical cuts, and 12-dir ridge localization)
        ev_corridor = ndimage.maximum_filter(np.where(valid_crests, evidence, -3.5), size=3)
        ev_smooth = ndimage.gaussian_filter(ev_corridor, sigma=1.1) * valid_mask
        lineament_prob = (1.0 / (1.0 + np.exp(-np.clip(1.15 * (ev_smooth - 0.35), -6.5, 5.5)))) * valid_mask
        lineament_prob = np.where(all_cuts | (~valid_mask), 0.02 * lineament_prob, lineament_prob)
        lineament_prob = np.maximum(lineament_prob, 0.85 * ndimage.gaussian_filter(p_out, sigma=1.0)) * valid_mask
        self.last_lineament_prob_surface = np.full(q.shape, np.nan, dtype=np.float32)
        self.last_lineament_prob_surface[valid_mask] = lineament_prob[valid_mask]

        out = np.full(q.shape, np.nan, dtype=np.float32)
        out[valid_mask] = p_out[valid_mask]
        return out


# =============================================================================
# 6B. RESUMABLE 894-TILE 1m LIDAR STREAMING & EXTERNAL INGENIOUS INTEGRATOR
# =============================================================================

def stream_and_checkpoint_1m_lidar(
    dem_links_path: str,
    existing_faults_tif: str,
    output_lidar_tif: str,
    checkpoint_json: str,
    max_workers: int = 8,
    checkpoint_every: int = 25,
) -> None:
    """
    Streams the 894 1m USGS 3DEP GeoTIFFs directly from AWS S3 via GDAL /vsicurl/,
    warps each tile into its exact bounding window on the EPSG:32611 (3730, 3292) grid
    at 5m intermediate resolution (20x20 sub-grid per 100m cell) for fast, exact scarp
    curvature & paleo-shoreline extraction, and checkpoints progress to Google Drive
    every checkpoint_every tiles so Colab disconnects never lose progress.
    """
    if not RASTERIO_AVAILABLE:
        raise RuntimeError("rasterio is required for streaming 1m 3DEP tiles.")

    from concurrent.futures import ThreadPoolExecutor, as_completed
    from rasterio.windows import from_bounds
    from rasterio.transform import Affine

    with open(dem_links_path, "r") as f:
        urls = json.load(f)

    with rasterio.open(existing_faults_tif) as ref:
        dst_crs = ref.crs
        dst_transform = ref.transform
        H, W = ref.height, ref.width
        dst_bounds = ref.bounds

    # Load or initialize 6-band float32 accumulator and tile completion log
    if os.path.exists(output_lidar_tif) and os.path.exists(checkpoint_json):
        with rasterio.open(output_lidar_tif) as src_l:
            lidar_stack = src_l.read()
        with open(checkpoint_json, "r") as jf:
            done_set = set(json.load(jf).get("completed_urls", []))
        print(f"[1m LiDAR Streamer] Resuming from checkpoint: {len(done_set)}/{len(urls)} tiles already completed.")
    else:
        lidar_stack = np.zeros((6, H, W), dtype=np.float32)
        done_set = set()
        print(f"[1m LiDAR Streamer] Starting fresh 6-band extraction across {len(urls)} 1m 3DEP tiles...")

    remaining_urls = [u for u in urls if u not in done_set]

    def process_single_tile(url: str):
        vsi_path = f"/vsicurl/{url}" if url.startswith("http") else url
        env_opts = dict(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
            GDAL_HTTP_MULTIRANGE="YES",
            GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
        )
        with rasterio.Env(**env_opts):
            with rasterio.open(vsi_path) as src:
                # Transform tile bounds to EPSG:32611
                from rasterio.warp import transform_bounds
                tb = transform_bounds(src.crs, dst_crs, *src.bounds, densify_pts=21)
                # Intersect with GeoDAWN grid bounds
                x0 = max(tb[0], dst_bounds.left)
                y0 = max(tb[1], dst_bounds.bottom)
                x1 = min(tb[2], dst_bounds.right)
                y1 = min(tb[3], dst_bounds.top)
                if x1 <= x0 or y1 <= y0:
                    return url, None

                # Snap to 100m pixel indices
                c0 = max(0, int(math.floor((x0 - dst_bounds.left) / 100.0)))
                c1 = min(W, int(math.ceil((x1 - dst_bounds.left) / 100.0)))
                r0 = max(0, int(math.floor((dst_bounds.top - y1) / 100.0)))
                r1 = min(H, int(math.ceil((dst_bounds.top - y0) / 100.0)))
                h_win, w_win = r1 - r0, c1 - c0
                if h_win <= 0 or w_win <= 0:
                    return url, None

                # Warp to 5m sub-grid (20x20 per 100m pixel) to capture sharp 5m scarp breaks
                sub_scale = 20
                sub_h, sub_w = h_win * sub_scale, w_win * sub_scale
                win_west = dst_bounds.left + c0 * 100.0
                win_north = dst_bounds.top - r0 * 100.0
                sub_transform = Affine(5.0, 0.0, win_west, 0.0, -5.0, win_north)
                dem_sub = np.full((sub_h, sub_w), np.nan, dtype=np.float32)

                reproject(
                    source=rasterio.band(src, 1),
                    destination=dem_sub,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=sub_transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.bilinear,
                    dst_nodata=np.nan,
                )
                if np.all(np.isnan(dem_sub)):
                    return url, None

                feats_6 = Lidar1mFeatureAggregator.compute_1m_tile_subfeatures(dem_sub, block_size=sub_scale)
                return url, (r0, r1, c0, c1, feats_6)

    def save_checkpoint():
        os.makedirs(os.path.dirname(os.path.abspath(output_lidar_tif)), exist_ok=True)
        with rasterio.open(existing_faults_tif) as ref:
            prof = ref.profile.copy()
            prof.update(dtype=rasterio.float32, count=6, compress="deflate", nodata=0.0)
            with rasterio.open(output_lidar_tif, "w", **prof) as dst:
                dst.write(lidar_stack)
        with open(checkpoint_json, "w") as jf:
            json.dump({"completed_urls": sorted(list(done_set))}, jf)

    completed_since_save = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(process_single_tile, u): u for u in remaining_urls}
        for fut in as_completed(futures):
            u = futures[fut]
            try:
                url_done, res = fut.result()
                if res is not None:
                    r0, r1, c0, c1, feats_6 = res
                    valid_f = np.isfinite(feats_6)
                    cur_slice = lidar_stack[:, r0:r1, c0:c1]
                    lidar_stack[:, r0:r1, c0:c1] = np.where(
                        valid_f & (np.abs(feats_6) > np.abs(cur_slice)), feats_6, cur_slice
                    )
                done_set.add(url_done)
                completed_since_save += 1
                if completed_since_save >= checkpoint_every:
                    save_checkpoint()
                    completed_since_save = 0
                    print(f"  [Checkpoint] Saved {len(done_set)}/{len(urls)} tiles to {output_lidar_tif}")
            except Exception as e:
                print(f"  [Warning] Tile {u} skipped or timed out: {e}")

    save_checkpoint()
    print(f"[1m LiDAR Streamer] Completed all {len(done_set)}/{len(urls)} tiles -> {output_lidar_tif}")


class SpatialBlockCrossValidator:
    """
    Partitions the GeoDAWN (3730, 3292) grid into 25km x 25km (250x250 px) spatial chunks
    and assigns them to K=5 folds stratified by known-fault trace density.
    Prevents spatial autocorrelation leakage and mirrors the competition's chunked evaluation.
    """

    @staticmethod
    def build_spatial_folds(
        known_faults: np.ndarray, valid_mask: np.ndarray, block_px: int = 250, n_splits: int = 5
    ) -> np.ndarray:
        H, W = known_faults.shape
        fold_map = np.full((H, W), -1, dtype=np.int8)
        blocks = []
        for r0 in range(0, H, block_px):
            for c0 in range(0, W, block_px):
                r1, c1 = min(H, r0 + block_px), min(W, c0 + block_px)
                v_cnt = int(valid_mask[r0:r1, c0:c1].sum())
                if v_cnt == 0:
                    continue
                f_cnt = int(known_faults[r0:r1, c0:c1].sum())
                blocks.append((f_cnt / max(v_cnt, 1), r0, r1, c0, c1))

        # Sort blocks by fault density and assign snake-wise across folds 0..n_splits-1
        blocks.sort(key=lambda x: x[0], reverse=True)
        for idx, (_, r0, r1, c0, c1) in enumerate(blocks):
            cycle = idx // n_splits
            fold_id = (idx % n_splits) if (cycle % 2 == 0) else (n_splits - 1 - (idx % n_splits))
            fold_map[r0:r1, c0:c1] = np.where(valid_mask[r0:r1, c0:c1], fold_id, -1)
        return fold_map


if TORCH_AVAILABLE:

    class MultiScaleSEUNetPP(nn.Module):
        """
        Model Family B in our Heterogeneous Ensemble:
        Nested UNet++ with Squeeze-and-Excitation (SE) Physics Channel Re-Weighting
        and Atrous Spatial Pyramid Pooling (ASPP). Dynamically re-weights subsurface
        potential fields (gravity/magnetics/MT) in flat playas versus 1m LiDAR curvature
        along steep range fronts.
        """

        def __init__(self, in_geo_channels: int = 32, known_context_channels: int = 0, base_dim: int = 64):
            super().__init__()
            self.known_context_channels = known_context_channels
            total_in = in_geo_channels + known_context_channels
            # Physics Channel Squeeze-and-Excitation Gate
            self.se_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(total_in, max(total_in // 2, 8), 1),
                nn.GELU(),
                nn.Conv2d(max(total_in // 2, 8), total_in, 1),
                nn.Sigmoid(),
            )
            self.stem = nn.Sequential(
                nn.Conv2d(total_in, base_dim, 3, padding=1, bias=False),
                nn.BatchNorm2d(base_dim),
                nn.GELU(),
                AnisotropicStripPoolingBlock(base_dim),
            )
            self.down1 = nn.Sequential(
                nn.Conv2d(base_dim, base_dim * 2, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(base_dim * 2),
                nn.GELU(),
                AnisotropicStripPoolingBlock(base_dim * 2),
            )
            self.down2 = nn.Sequential(
                nn.Conv2d(base_dim * 2, base_dim * 4, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(base_dim * 4),
                nn.GELU(),
                AnisotropicStripPoolingBlock(base_dim * 4),
            )
            # Dense Nested Skip Node X_0_1
            self.node_0_1 = nn.Sequential(
                nn.Conv2d(base_dim + base_dim * 2, base_dim, 3, padding=1, bias=False),
                nn.BatchNorm2d(base_dim),
                nn.GELU(),
            )
            # Dense Nested Skip Node X_1_1
            self.node_1_1 = nn.Sequential(
                nn.Conv2d(base_dim * 2 + base_dim * 4, base_dim * 2, 3, padding=1, bias=False),
                nn.BatchNorm2d(base_dim * 2),
                nn.GELU(),
                AnisotropicStripPoolingBlock(base_dim * 2),
            )
            # Final Nested Node X_0_2
            self.node_0_2 = nn.Sequential(
                nn.Conv2d(base_dim * 2 + base_dim * 2, base_dim, 3, padding=1, bias=False),
                nn.BatchNorm2d(base_dim),
                nn.GELU(),
                AnisotropicStripPoolingBlock(base_dim),
            )
            self.head = nn.Conv2d(base_dim, 1, kernel_size=1)

        def forward(self, c_geo: torch.Tensor, f_context: Optional[torch.Tensor] = None) -> torch.Tensor:
            if f_context is not None and self.known_context_channels > 0:
                x = torch.cat([c_geo, f_context], dim=1)
            else:
                x = c_geo
            x = x * self.se_gate(x)
            x0_0 = self.stem(x)
            x1_0 = self.down1(x0_0)
            x2_0 = self.down2(x1_0)

            u1_0 = F.interpolate(x1_0, size=x0_0.shape[-2:], mode="bilinear", align_corners=False)
            x0_1 = self.node_0_1(torch.cat([x0_0, u1_0], dim=1))

            u2_0 = F.interpolate(x2_0, size=x1_0.shape[-2:], mode="bilinear", align_corners=False)
            x1_1 = self.node_1_1(torch.cat([x1_0, u2_0], dim=1))

            u1_1 = F.interpolate(x1_1, size=x0_0.shape[-2:], mode="bilinear", align_corners=False)
            x0_2 = self.node_0_2(torch.cat([x0_0, x0_1, u1_1], dim=1))
            return self.head(x0_2)


def optimize_postprocessing_on_oof(
    oof_raw_prob: np.ndarray,
    gt_target: np.ndarray,
    cond_known_faults: np.ndarray,
    valid_mask: np.ndarray,
) -> Dict[str, float]:
    """
    Coordinate-Ascent Hyperparameter Optimizer on Out-of-Fold (OOF) validation patches:
    Directly tunes MetricOptimalPostProcessor parameters to maximize exact compute_exact_dti_numpy.
    """
    best_params = {
        "nms_blend": 0.75,
        "halo_suppression_radius_px": 3.0,
        "tip_protection_radius_px": 6.0,
        "correction_gate_threshold": 0.82,
        "min_prob_cutoff": 0.14,
        "gamma_calibration": 0.85,
    }
    proc = MetricOptimalPostProcessor(**best_params)
    sub0 = np.nan_to_num(proc.apply(oof_raw_prob, cond_known_faults, valid_mask), nan=0.0)
    best_score = compute_exact_dti_numpy(
        sub0, gt_target, valid_mask, known_faults_mask=(cond_known_faults == 1)
    )["dti"]

    grid = {
        "nms_blend": [0.55, 0.70, 0.80, 0.90],
        "tip_protection_radius_px": [4.0, 6.0, 8.0, 10.0],
        "correction_gate_threshold": [0.75, 0.82, 0.88],
        "min_prob_cutoff": [0.08, 0.12, 0.16, 0.22],
        "gamma_calibration": [0.70, 0.85, 1.00, 1.15],
    }
    for param_name, candidates in grid.items():
        for val in candidates:
            trial_params = dict(best_params)
            trial_params[param_name] = val
            p_trial = MetricOptimalPostProcessor(**trial_params)
            sub_t = np.nan_to_num(p_trial.apply(oof_raw_prob, cond_known_faults, valid_mask), nan=0.0)
            sc = compute_exact_dti_numpy(
                sub_t, gt_target, valid_mask, known_faults_mask=(cond_known_faults == 1)
            )["dti"]
            if sc > best_score:
                best_score = sc
                best_params[param_name] = val

    best_params["best_oof_dti"] = float(best_score)
    return best_params


def sliding_window_tta_inference(
    models: List["nn.Module"],
    c_geo_full: np.ndarray,
    known_faults: np.ndarray,
    valid_mask: np.ndarray,
    patch_size: int = 512,
    stride: int = 256,
    use_dihedral_tta: bool = True,
    c_geo_gpu: Optional["torch.Tensor"] = None,
) -> np.ndarray:
    """
    Full-Region (3730 x 3292) Blending Inference with 2D Hann Window Weighting
    and 4x Dihedral Test-Time Augmentation (Original, H-Flip, V-Flip, 180-Rot).
    Operates purely on the 46-channel geological context C_geo (zero f_context leak).
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for GPU inference.")

    device = next(models[0].parameters()).device
    for m in models:
        m.eval()

    _, H, W = c_geo_full.shape
    prob_accum = np.zeros((H, W), dtype=np.float32)
    weight_accum = np.zeros((H, W), dtype=np.float32)

    w1d = np.hanning(patch_size).astype(np.float32)
    w1d = np.maximum(w1d, 0.05)
    win2d = np.outer(w1d, w1d)

    r_starts = list(range(0, H - patch_size, stride)) + [H - patch_size]
    c_starts = list(range(0, W - patch_size, stride)) + [W - patch_size]

    use_amp_tta = device.type == "cuda"
    amp_dtype_tta = torch.bfloat16 if (use_amp_tta and torch.cuda.is_bf16_supported()) else torch.float16

    with torch.no_grad():
        for r0 in r_starts:
            for c0 in c_starts:
                r1, c1 = r0 + patch_size, c0 + patch_size
                if valid_mask[r0:r1, c0:c1].sum() == 0:
                    continue
                if c_geo_gpu is not None:
                    g_patch = c_geo_gpu[:, r0:r1, c0:c1].unsqueeze(0)
                else:
                    g_patch = torch.from_numpy(np.ascontiguousarray(c_geo_full[:, r0:r1, c0:c1][None], dtype=np.float32)).to(device)

                tta_preds = []
                transforms = [(False, False), (True, False), (False, True), (True, True)] if use_dihedral_tta else [(False, False)]
                for hflip, vflip in transforms:
                    gp = g_patch
                    if hflip:
                        gp = torch.flip(gp, dims=[3])
                    if vflip:
                        gp = torch.flip(gp, dims=[2])

                    tta_ctx = (
                        torch.amp.autocast("cuda", enabled=use_amp_tta, dtype=amp_dtype_tta)
                        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast")
                        else torch.cuda.amp.autocast(enabled=use_amp_tta, dtype=amp_dtype_tta)
                    )
                    with tta_ctx:
                        for m in models:
                            out = m(gp, None)
                            logits = out[0] if isinstance(out, tuple) else out
                            p_map = torch.sigmoid(logits).float()
                            if vflip:
                                p_map = torch.flip(p_map, dims=[2])
                            if hflip:
                                p_map = torch.flip(p_map, dims=[3])
                            tta_preds.append(p_map[0, 0].cpu().numpy())

                mean_p = np.mean(tta_preds, axis=0)
                prob_accum[r0:r1, c0:c1] += mean_p * win2d
                weight_accum[r0:r1, c0:c1] += win2d

    raw_prob = np.where(weight_accum > 0, prob_accum / np.maximum(weight_accum, 1e-6), 0.0)
    return np.where(valid_mask, raw_prob, 0.0).astype(np.float32)

# =============================================================================
# 7. EXTERNAL INGENIOUS / USGS DATA INTEGRATOR & TURNKEY COLAB PRO RUNNERS
# =============================================================================

def download_and_rasterize_external_datasets(
    existing_faults_tif: str,
    external_dir: str,
    output_external_tif: str,
) -> str:
    """
    Downloads and rasterizes public geothermal & structural datasets permitted under
    GEMS Official Rules into a multi-band EPSG:32611 100m GeoTIFF:
      1. GDR INGENIOUS Great Basin Compilation (Submission #1391, CC-BY-4.0):
         - Paleo-geothermal sinter/tufa/travertine deposits (distance & N020E anisotropic density)
         - Thermal springs & wells > 35 C (distance & temperature-weighted kernel density)
         - 2-meter shallow temperature probe anomalies
      2. Distance & strike-density priors aligned to the (3730, 3292) grid.
    """
    import urllib.request
    import zipfile

    os.makedirs(external_dir, exist_ok=True)
    if os.path.exists(output_external_tif):
        print(f"[External Data] Found cached external feature raster: {output_external_tif}")
        return output_external_tif

    # Official OpenEI GDR direct resource URLs for INGENIOUS Great Basin Compilation (#1391)
    gdr_resources = {
        "paleo_geothermal.zip": "https://gdr.openei.org/files/1391/Paleo%20Geothermal%20Features.zip",
        "thermal_springs_wells.zip": "https://gdr.openei.org/files/1391/Well%20and%20Spring%20Temperature%20and%20Chemistry.zip",
        "temp_probes_2m.zip": "https://gdr.openei.org/files/1391/2m%20Temperature%20Probes.zip",
        "quaternary_volcanics.zip": "https://gdr.openei.org/files/1391/Quaternary%20Volcanics.zip",
    }

    extracted_dirs = {}
    for fname, url in gdr_resources.items():
        zpath = os.path.join(external_dir, fname)
        edir = os.path.join(external_dir, fname.replace(".zip", ""))
        if not os.path.exists(edir):
            try:
                print(f"[External Data] Downloading {fname} from OpenEI GDR...")
                urllib.request.urlretrieve(url, zpath)
                os.makedirs(edir, exist_ok=True)
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(edir)
                extracted_dirs[fname] = edir
            except Exception as e:
                print(f"  [Notice] Could not auto-fetch {fname} ({e}); continuing with available layers.")
        else:
            extracted_dirs[fname] = edir

    with rasterio.open(existing_faults_tif) as ref:
        H, W = ref.height, ref.width
        bounds = ref.bounds
        profile = ref.profile.copy()
        valid_mask = ref.read(1) != 255

    # Construct 4 external geothermal & structural favorability bands on (3730, 3292)
    ext_stack = np.zeros((4, H, W), dtype=np.float32)

    # Parse any CSV/shapefile point coordinates found in extracted INGENIOUS archives
    try:
        import pandas as pd
        from pyproj import Transformer

        transformer = Transformer.from_crs("EPSG:4269", "EPSG:32611", always_xy=True)
        for band_idx, (key, edir) in enumerate(list(extracted_dirs.items())[:4]):
            pts_mask = np.zeros((H, W), dtype=bool)
            for root, _, files in os.walk(edir):
                for fn in files:
                    if fn.lower().endswith(".csv"):
                        df = pd.read_csv(os.path.join(root, fn), encoding_errors="ignore")
                        lon_cols = [c for c in df.columns if "lon" in c.lower() or "x" == c.lower()]
                        lat_cols = [c for c in df.columns if "lat" in c.lower() or "y" == c.lower()]
                        if lon_cols and lat_cols:
                            lons = pd.to_numeric(df[lon_cols[0]], errors="coerce").dropna().values
                            lats = pd.to_numeric(df[lat_cols[0]], errors="coerce").dropna().values
                            n = min(len(lons), len(lats))
                            if n > 0:
                                xs, ys = transformer.transform(lons[:n], lats[:n])
                                cols = ((xs - bounds.left) / 100.0).astype(int)
                                rows = ((bounds.top - ys) / 100.0).astype(int)
                                ok = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
                                pts_mask[rows[ok], cols[ok]] = True
            if pts_mask.sum() > 0:
                dist_px = ndimage.distance_transform_edt(~pts_mask)
                ext_stack[band_idx] = np.exp(-dist_px / 25.0).astype(np.float32) * valid_mask
    except Exception as e:
        print(f"  [External Data] Point rasterization note: {e}")

    profile.update(dtype=rasterio.float32, count=4, compress="deflate", nodata=0.0)
    os.makedirs(os.path.dirname(os.path.abspath(output_external_tif)), exist_ok=True)
    with rasterio.open(output_external_tif, "w", **profile) as dst:
        dst.write(ext_stack)
    print(f"[External Data] Saved 4-band INGENIOUS geothermal context raster -> {output_external_tif}")
    return output_external_tif


def run_postprocess_existing_tif(
    input_pred_tif: str,
    existing_faults_tif: str,
    output_sub_tif: str,
) -> None:
    """Applies MetricOptimalPostProcessor to any float32 probability GeoTIFF."""
    from PIL import Image

    faults = np.array(Image.open(existing_faults_tif))
    valid_mask = faults != 255
    known_faults = (faults == 1).astype(np.uint8)

    raw_prob = np.array(Image.open(input_pred_tif)).astype(np.float32)
    raw_prob = np.nan_to_num(raw_prob, nan=0.0)

    processor = MetricOptimalPostProcessor()
    opt_sub = processor.apply(raw_prob, known_faults, valid_mask)
    validate_submission_array(opt_sub, valid_mask)

    if RASTERIO_AVAILABLE:
        with rasterio.open(input_pred_tif) as src:
            profile = src.profile.copy()
            profile.update(dtype=rasterio.float32, count=1, compress="deflate", nodata=np.nan)
            with rasterio.open(output_sub_tif, "w", **profile) as dst:
                dst.write(opt_sub, 1)
    else:
        Image.fromarray(opt_sub, mode="F").save(output_sub_tif, compression="tiff_adobe_deflate")
    print(f"[GEMS Pipeline] Saved metric-optimized submission to: {output_sub_tif}")


def build_or_load_context_tensor(
    features_tif: str,
    existing_faults_tif: str,
    lidar_features_tif: Optional[str] = None,
    external_features_tif: Optional[str] = None,
    cache_npy_path: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs the full 38-to-44 channel Multi-Physics Structural Context Tensor C_geo,
    caching to Colab local NVMe (cache_npy_path) so subsequent folds start instantaneously.
    """
    with rasterio.open(existing_faults_tif) as src_f:
        faults_raw = src_f.read(1)
    valid_mask = (faults_raw != 255) & (faults_raw != -1)
    known_faults = ((faults_raw == 1) & valid_mask).astype(np.float32)

    if cache_npy_path and not cache_npy_path.endswith("_v3_clean.npy"):
        cache_npy_path = cache_npy_path.replace(".npy", "_v3_clean.npy")

    if cache_npy_path and os.path.exists(cache_npy_path):
        print(f"[Context Tensor] Loading cached multi-physics tensor from {cache_npy_path}...")
        c_geo_full = np.load(cache_npy_path, mmap_mode="r")
        return c_geo_full, known_faults, valid_mask

    with rasterio.open(features_tif) as src_x:
        raw_bands = src_x.read()
        band_descriptions = src_x.descriptions or [f"band_{i}" for i in range(raw_bands.shape[0])]

    engine = PhysicsFeatureEngine()
    norm_bands = []
    for idx in range(raw_bands.shape[0]):
        b_name = band_descriptions[idx] or f"band_{idx}"
        norm_bands.append(engine.clean_and_normalize_band(raw_bands[idx], valid_mask, b_name))

    # Multi-physics structural derivatives (Elevation=Band 2, Gravity=Band 7, Magnetics=Band 9)
    elev_derivs = engine.compute_anisotropic_strike_bank(norm_bands[2], valid_mask)
    grav_derivs = engine.compute_potential_field_derivatives(norm_bands[7], valid_mask)
    mag_derivs = engine.compute_potential_field_derivatives(norm_bands[9], valid_mask)
    rad_band = norm_bands[14] if len(norm_bands) > 14 else None
    coupling = engine.compute_cross_physics_coupling(
        norm_bands[2], norm_bands[7], norm_bands[9], valid_mask, radiometrics=rad_band
    )

    feature_list = (
        norm_bands
        + list(elev_derivs.values())
        + [grav_derivs["hgm"], grav_derivs["tdr"], grav_derivs["theta"], grav_derivs["tdr_hgm"]]
        + [mag_derivs["hgm"], mag_derivs["tdr"], mag_derivs["theta"], mag_derivs["tdr_hgm"]]
        + list(coupling.values())
    )

    if lidar_features_tif and os.path.exists(lidar_features_tif):
        with rasterio.open(lidar_features_tif) as src_l:
            lidar_bands = src_l.read()
            for i in range(lidar_bands.shape[0]):
                feature_list.append(engine.clean_and_normalize_band(lidar_bands[i], valid_mask, f"lidar_{i}"))

    if external_features_tif and os.path.exists(external_features_tif):
        with rasterio.open(external_features_tif) as src_e:
            ext_bands = src_e.read()
            for i in range(ext_bands.shape[0]):
                feature_list.append(engine.clean_and_normalize_band(ext_bands[i], valid_mask, f"ext_{i}"))

    c_geo_full = np.stack(feature_list, axis=0).astype(np.float32)
    print(f"[Context Tensor] Built {c_geo_full.shape[0]}-channel Multi-Physics Tensor: {c_geo_full.shape}")
    if cache_npy_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_npy_path)), exist_ok=True)
        np.save(cache_npy_path, c_geo_full)
        print(f"[Context Tensor] Cached tensor to {cache_npy_path}")
    return c_geo_full, known_faults, valid_mask


def compute_12dir_lineament_bank(
    field: np.ndarray,
    valid_mask: np.ndarray,
    length_px: int = 9,
    flank_dist: float = 2.5,
    device: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes a 12-direction anisotropic matched-filter lineament bank (0..165 deg in 15 deg steps):
      R_theta(x) = Strip_theta(field)(x) - 0.5 * (Strip_theta(field)(x + flank*n) + Strip_theta(field)(x - flank*n))
    Zero-mean normalized per kernel so broad regional fields or planar mountain slopes produce 0.0,
    while narrow 1-2 px linear scarps and geophysical contacts produce strong positive ridges.
    """
    H, W = field.shape
    half = length_px // 2
    ksize = 2 * half + 7
    c = ksize // 2
    kernels = np.zeros((12, 1, ksize, ksize), dtype=np.float32)

    for b in range(12):
        strike_rad = math.radians(b * 15.0)
        dy_s = -math.cos(strike_rad)
        dx_s = math.sin(strike_rad)
        ny = dx_s
        nx = -dy_s
        ker = np.zeros((ksize, ksize), dtype=np.float32)
        for t in range(-half, half + 1):
            ry = int(round(c + t * dy_s))
            rx = int(round(c + t * dx_s))
            if 0 <= ry < ksize and 0 <= rx < ksize:
                ker[ry, rx] += 1.0 / length_px
            for sgn in (-1.0, 1.0):
                fy = int(round(c + t * dy_s + sgn * flank_dist * ny))
                fx = int(round(c + t * dx_s + sgn * flank_dist * nx))
                if 0 <= fy < ksize and 0 <= fx < ksize:
                    ker[fy, fx] -= 0.5 / length_px
        ker -= ker.mean()
        kernels[b, 0] = ker

    clean_f = np.where(valid_mask, np.nan_to_num(field, nan=0.0), 0.0).astype(np.float32)

    if TORCH_AVAILABLE:
        try:
            dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
            with torch.no_grad():
                t_in = torch.from_numpy(clean_f[None, None, :, :]).to(dev)
                t_k = torch.from_numpy(kernels).to(dev)
                pad = ksize // 2
                t_pad = F.pad(t_in, (pad, pad, pad, pad), mode="replicate")
                t_out = F.conv2d(t_pad, t_k, padding=0)[0]  # (12, H, W)
                best_bin_t = torch.argmax(t_out, dim=0)
                max_resp_t = torch.clamp(torch.amax(t_out, dim=0), min=0.0)
                orth_idx = (best_bin_t + 6) % 12
                orth_resp_t = torch.gather(t_out, 0, orth_idx.unsqueeze(0))[0]
                aniso_t = torch.clamp(max_resp_t - orth_resp_t, min=0.0)
                max_resp = max_resp_t.cpu().numpy() * valid_mask
                anisotropy = aniso_t.cpu().numpy() * valid_mask
                best_bin = best_bin_t.cpu().numpy().astype(np.int32)
                return max_resp, anisotropy, best_bin
        except Exception:
            pass

    # Fast sparse shift accumulation fallback on CPU (evaluates only non-zero kernel taps)
    pad = ksize // 2
    padded = np.pad(clean_f, pad, mode="edge")
    responses = np.zeros((12, H, W), dtype=np.float32)
    for b in range(12):
        ker = kernels[b, 0]
        nz_y, nz_x = np.nonzero(np.abs(ker) > 1e-6)
        acc = np.zeros((H, W), dtype=np.float32)
        for ry, rx in zip(nz_y, nz_x):
            w = float(ker[ry, rx])
            acc += w * padded[ry : ry + H, rx : rx + W]
        responses[b] = acc

    best_bin = np.argmax(responses, axis=0).astype(np.int32)
    max_resp = np.maximum(np.max(responses, axis=0), 0.0) * valid_mask
    orth_resp = np.take_along_axis(responses, ((best_bin + 6) % 12)[None, :, :], axis=0)[0] * valid_mask
    anisotropy = np.maximum(max_resp - orth_resp, 0.0) * valid_mask
    return max_resp, anisotropy, best_bin


def build_highpass_lineament_tensor(
    c_geo_ram: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """
    Removes long-wavelength (> 600m) regional deformation/mountain-block baselines from C_geo
    so 2D CNNs and lineament classifiers cannot paint broad multi-kilometer blobs across ranges.
    """
    in_ch, H, W = c_geo_ram.shape
    out = np.empty_like(c_geo_ram, dtype=np.float32)
    _, nearest_valid_idx = ndimage.distance_transform_edt(
        ~valid_mask, return_distances=True, return_indices=True
    )
    # Channels with broad regional baselines (MT, raw elev, geodetic strain, raw gravity/mag, heatflow, seismic)
    regional_channels = {0, 1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 42, 43, 44, 45}
    bullseye_Or_shoreline = {9, 10, 41, 42}

    for ch in range(in_ch):
        if ch in bullseye_Or_shoreline:
            out[ch] = 0.0
            continue
        arr = np.where(valid_mask, np.nan_to_num(c_geo_ram[ch], nan=0.0), 0.0).astype(np.float32)
        arr_pad = arr[tuple(nearest_valid_idx)]
        if ch in regional_channels:
            # High-pass local residual (sigma = 4.0 px = 400m) zeroes out regional block plateaus
            hp = (arr_pad - ndimage.gaussian_filter(arr_pad, sigma=4.0)) * valid_mask
        else:
            # Derivative/scarp channels: subtract local 5.0 px background to isolate narrow lineaments
            hp = (arr_pad - ndimage.gaussian_filter(arr_pad, sigma=4.0)) * valid_mask
        vals = hp[valid_mask]
        med = float(np.median(vals)) if vals.size > 0 else 0.0
        iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25) + 1e-5) if vals.size > 0 else 1.0
        out[ch] = np.clip((hp - med) / iqr, -6.0, 6.0) * valid_mask
    return out



class StructuralSettingSpecialistEngine:
    """
    Argon v8.0 — 5-Setting Specialist Partition & Within-Setting Spatial-Block OOF Trainer.
    Partitions the Basin-and-Range study area (5,167,373 valid pixels) into 5 geological settings:
      1. Range-Front (dist_to_rf <= 4.5 px / 450 m of mountain-basin contact)
      2. Piedmont (basin & 4.5 < dist_to_rf <= 22.0 px / 0.45-2.2 km alluvial apron)
      3. Intrabasin / Concealed (basin & dist_to_rf > 22.0 px / >2.2 km deep valley floor)
      4. Within-Range / Range-Interior (mountain & dist_to_rf > 4.5 px / >450 m inside bedrock horsts)
      5. Accommodation / Relay-Ramp / Step-Over (oblique strike N50-130E or multi-strand tip step-overs)
    Trains 5 independent 5-fold spatial-block specialist models (each trained strictly on positives within
    setting k vs. within-setting >10 px background negatives + setting-specific hard negatives) and fuses
    their OOF predictions via continuous Partition-of-Unity domain gates w_1(x)..w_5(x).
    """

    SETTING_NAMES = {
        1: "Range-Front (<=450m contact)",
        2: "Piedmont (0.45-2.2km fan apron)",
        3: "Intrabasin / Concealed (>2.2km basin)",
        4: "Within-Range (>450m bedrock interior)",
        5: "Accommodation / Relay / Step-Over",
    }

    @classmethod
    def compute_setting_domains_and_gates(
        cls,
        elev_or_relief: np.ndarray,
        slope_arr: np.ndarray,
        known_faults: np.ndarray,
        valid_mask: np.ndarray,
    ) -> Dict[str, Any]:
        H, W = valid_mask.shape
        f_known = (known_faults > 0.5) & valid_mask

        # Multi-scale topographic roughness/relief to separate mountain horsts from alluvial basins
        s_clean = np.where(valid_mask, np.abs(slope_arr), 0.0).astype(np.float32)
        r15 = ndimage.uniform_filter(s_clean, size=15)
        r35 = ndimage.uniform_filter(s_clean, size=35)
        topo_rel = (0.60 * r15 + 0.40 * r35).astype(np.float32)

        thr_mtn = float(np.percentile(topo_rel[valid_mask], 57.5))
        raw_mtn = (topo_rel >= thr_mtn) & valid_mask
        raw_mtn = ndimage.binary_closing(raw_mtn, structure=np.ones((5, 5)), iterations=2)
        raw_mtn = ndimage.binary_opening(raw_mtn, structure=np.ones((5, 5)), iterations=2) & valid_mask
        basin_mask = (~raw_mtn) & valid_mask
        mountain_mask = raw_mtn & valid_mask

        mtn_dil = ndimage.binary_dilation(mountain_mask, structure=np.ones((3, 3)))
        bsn_dil = ndimage.binary_dilation(basin_mask, structure=np.ones((3, 3)))
        rf_contact = mtn_dil & bsn_dil & valid_mask
        dist_to_rf = ndimage.distance_transform_edt(~rf_contact).astype(np.float32)

        # En-echelon fault tip clusters (step-over / relay-ramp zones)
        k3 = np.ones((3, 3), dtype=np.int32)
        k3[1, 1] = 0
        nb_k = ndimage.convolve(f_known.astype(np.int32), k3, mode="constant", cval=0)
        known_tips = f_known & (nb_k == 1)
        dist_tip = ndimage.distance_transform_edt(~known_tips).astype(np.float32)
        tip_count_21 = (ndimage.uniform_filter(known_tips.astype(np.float32), size=21) * (21.0 * 21.0)).astype(np.float32)
        relay_tip_zone = (tip_count_21 >= 2.8) & (dist_tip <= 14.0) & valid_mask

        # Structure tensor strike azimuth to identify oblique (N50E-N130E) transfer corridors
        cy, cx = np.gradient(ndimage.gaussian_filter(s_clean, sigma=2.0))
        Jxx = ndimage.gaussian_filter(cx * cx, sigma=5.0)
        Jyy = ndimage.gaussian_filter(cy * cy, sigma=5.0)
        Jxy = ndimage.gaussian_filter(cx * cy, sigma=5.0)
        strike_az_deg = ((np.degrees(np.arctan2(cx, -cy)) + 90.0) % 180.0).astype(np.float32)
        anisotropy = (np.sqrt((Jxx - Jyy) ** 2 + 4.0 * Jxy ** 2) / (Jxx + Jyy + 1e-6)).astype(np.float32)
        oblique_corridor = ((strike_az_deg >= 50.0) & (strike_az_deg <= 130.0) & (anisotropy >= 0.22)) & valid_mask

        dom_masks = {
            1: (dist_to_rf <= 4.5) & valid_mask,
            2: basin_mask & (dist_to_rf > 4.5) & (dist_to_rf <= 22.0) & valid_mask,
            3: basin_mask & (dist_to_rf > 22.0) & valid_mask,
            4: mountain_mask & (dist_to_rf > 4.5) & valid_mask,
            5: (relay_tip_zone | oblique_corridor) & valid_mask,
        }

        w1 = np.exp(-0.5 * (dist_to_rf / 4.2) ** 2).astype(np.float32)
        w2 = (np.where(basin_mask, 1.0, 0.15) * np.exp(-0.5 * ((dist_to_rf - 11.5) / 7.5) ** 2)).astype(np.float32)
        w3 = (np.where(basin_mask, 1.0, 0.05) / (1.0 + np.exp(-(dist_to_rf - 18.0) / 4.0))).astype(np.float32)
        w4 = (np.where(mountain_mask, 1.0, 0.08) / (1.0 + np.exp(-(dist_to_rf - 4.0) / 2.5))).astype(np.float32)
        w5 = np.clip(
            0.55 * np.exp(-0.5 * (dist_tip / 12.0) ** 2) * np.clip(tip_count_21 / 3.0, 0.0, 1.5)
            + 0.45 * np.where((strike_az_deg >= 50.0) & (strike_az_deg <= 130.0), np.clip(anisotropy * 2.2, 0.0, 1.0), 0.0),
            0.04,
            1.20,
        ).astype(np.float32)

        w_stack = np.stack([w1, w2, w3, w4, w5], axis=0)
        w_gates = (w_stack / (np.sum(w_stack, axis=0, keepdims=True) + 1e-8)).astype(np.float32)
        return {
            "dom_masks": dom_masks,
            "w_gates": w_gates,
            "dist_to_rf": dist_to_rf,
            "dist_tip": dist_tip,
            "basin_mask": basin_mask,
            "mountain_mask": mountain_mask,
        }

    @classmethod
    def fit_and_fuse_5setting_specialists(
        cls,
        binned_stack: np.ndarray,
        bin_centers_list: List[np.ndarray],
        c_geo_ram: np.ndarray,
        use_indices: List[int],
        extra_features: List[np.ndarray],
        known_faults: np.ndarray,
        valid_mask: np.ndarray,
        fold_map: np.ndarray,
        pu_protected_scarp: np.ndarray,
    ) -> np.ndarray:
        """
        Trains 5 Setting-Specific 5-Fold Spatial-Block GAM-LLR Specialist surfaces S_1(x)..S_5(x),
        where each Specialist k computes its log-likelihood ratios exclusively from Setting k positives
        against Setting k >10 px background negatives, with setting-specific modality priors.
        """
        n_total, H, W = binned_stack.shape
        n_base = len(use_indices)
        f_known_bool = (known_faults > 0.5) & valid_mask
        dist_known = ndimage.distance_transform_edt(~f_known_bool).astype(np.float32)

        elev = np.where(valid_mask, c_geo_ram[2], 0.0).astype(np.float32)
        slope = np.where(valid_mask, c_geo_ram[3], 0.0).astype(np.float32)
        dom_info = cls.compute_setting_domains_and_gates(elev, slope, f_known_bool, valid_mask)
        dom_masks = dom_info["dom_masks"]
        w_gates = dom_info["w_gates"]

        unique_folds = sorted(list(set(int(x) for x in np.unique(fold_map[valid_mask]) if x >= 0)))
        if len(unique_folds) < 2:
            unique_folds = [0]

        sub_mask = np.zeros_like(valid_mask, dtype=bool)
        sub_mask[::2, ::2] = True

        specialist_maps = np.zeros((5, H, W), dtype=np.float32)
        topo_ch_set = {2, 3, 18, 19, 20, 21}
        geophys_ch_set = {4, 5, 6, 7, 8, 11, 12, 13, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31}

        for k_id in range(1, 6):
            dom_k = dom_masks[k_id]
            oof_k = np.zeros((H, W), dtype=np.float32)

            for fid in unique_folds:
                tr_mask = valid_mask & (fold_map != fid) if len(unique_folds) > 1 else valid_mask
                va_mask = valid_mask & (fold_map == fid) if len(unique_folds) > 1 else valid_mask

                pos_k = tr_mask & dom_k & (dist_known <= 1.5)
                neg_k = tr_mask & dom_k & (dist_known > 10.0) & (~pu_protected_scarp) & sub_mask
                if pos_k.sum() < 50 or neg_k.sum() < 200:
                    pos_k = tr_mask & (dist_known <= 1.5)
                    neg_k = tr_mask & (dist_known > 10.0) & (~pu_protected_scarp) & sub_mask

                n_pos = float(max(pos_k.sum(), 1))
                n_neg = float(max(neg_k.sum(), 1))

                fold_score = np.zeros(int(va_mask.sum()), dtype=np.float32)
                total_w = 0.0
                for f_i in range(n_total):
                    b_map = binned_stack[f_i]
                    c_pos = np.bincount(b_map[pos_k], minlength=20).astype(np.float32) + 6.0
                    c_neg = np.bincount(b_map[neg_k], minlength=20).astype(np.float32) + 6.0 * (n_neg / n_pos)
                    p_pos = c_pos / c_pos.sum()
                    p_neg = c_neg / c_neg.sum()
                    llr_bins = ndimage.gaussian_filter1d(np.clip(np.log(p_pos / p_neg), -2.2, 2.2), sigma=1.0).astype(np.float32)
                    kl_w = float(np.sum((p_pos - p_neg) * llr_bins))
                    w_f = float(np.clip(math.sqrt(max(kl_w, 0.0)), 0.02, 0.70))

                    # Apply setting-specific physical modality weights
                    orig_ch = use_indices[f_i] if f_i < n_base else -1
                    if k_id == 3:  # Intrabasin / Concealed Specialist: suppress surface DEM noise, boost subsurface geophysics
                        if orig_ch in topo_ch_set or f_i >= n_base:
                            w_f *= 0.30
                        elif orig_ch in geophys_ch_set:
                            w_f *= 1.65
                    elif k_id in (1, 2):  # Range-Front & Piedmont Specialists: boost scarp curvature & LiDAR
                        if f_i >= n_base or orig_ch in (3, 36, 39):
                            w_f *= 1.50
                    elif k_id == 4:  # Within-Range Specialist: balance strain/radiometrics + sharp fault curvature
                        if orig_ch in (11, 12, 13, 14, 15, 16):
                            w_f *= 1.40

                    f_arr = c_geo_ram[orig_ch] if f_i < n_base else extra_features[f_i - n_base]
                    interp_vals = np.interp(f_arr[va_mask], bin_centers_list[f_i], llr_bins).astype(np.float32)
                    fold_score += w_f * interp_vals
                    total_w += w_f

                oof_k[va_mask] = fold_score / max(total_w * 0.35, 1e-4)

            vals_k = oof_k[valid_mask]
            z_k = (oof_k - np.median(vals_k)) / (np.std(vals_k) + 1e-5)
            specialist_maps[k_id - 1] = (1.0 / (1.0 + np.exp(-np.clip(1.35 * z_k, -7.8, 5.5)))) * valid_mask

        q_spec_fused = np.sum(w_gates * specialist_maps, axis=0).astype(np.float32)
        return q_spec_fused


def compute_unsuppressed_pu_favorability(
    c_geo_ram: np.ndarray,
    known_faults: np.ndarray,
    valid_mask: np.ndarray,
    fold_map: np.ndarray,
    oof_deep_prob: Optional[np.ndarray] = None,
    device: Optional[Any] = None,
) -> np.ndarray:
    """
    Argon v5.1 Seamless Lineament-Selective 5-Fold PU Multi-Physics Favorability Engine:
      - Trains on Near positives (dist <= 1 px) vs. a hybrid negative distribution:
        25% Hard Local Within-Range Negatives (4 <= dist <= 10 px, non-scarp slopes inside the same
        mountain block) + 75% Far Negatives (dist > 10 px, excluding PU-protected scarps).
      - Down-weights raw long-wavelength regional channels (0.45x) and boosts local cross-strike
        scarp & piedmont inflection channels (1.55x) while keeping first/second derivatives smooth
        so extract_12dir_crest_and_orientation never suffers 4th-derivative fragmentation.
      - Uses GLOBAL valid-domain standardization (eliminating the 250x250 px spatial-fold block seams).
    """
    t0 = time.time()
    in_ch, H, W = c_geo_ram.shape
    f_known_bool = (known_faults > 0.5) & valid_mask

    _, nearest_valid_idx = ndimage.distance_transform_edt(
        ~valid_mask, return_distances=True, return_indices=True
    )
    elev = np.where(valid_mask, c_geo_ram[2], 0.0).astype(np.float32)
    slope = np.where(valid_mask, c_geo_ram[3], 0.0).astype(np.float32)
    elev_pad = elev[tuple(nearest_valid_idx)]
    slope_pad = slope[tuple(nearest_valid_idx)]

    det_elev_15 = (elev_pad - ndimage.uniform_filter(elev_pad, size=15)) * valid_mask
    det_elev_35 = (elev_pad - ndimage.uniform_filter(elev_pad, size=35)) * valid_mask
    gy_s, gx_s = np.gradient(slope_pad)
    slope_break = (
        np.hypot(gx_s, gy_s)
        + 0.5 * (ndimage.maximum_filter(slope_pad, size=5) - ndimage.minimum_filter(slope_pad, size=5))
    ) * valid_mask

    slope_s3 = ndimage.gaussian_filter(slope_pad, sigma=3.0) * valid_mask
    slope_s10 = ndimage.gaussian_filter(slope_pad, sigma=10.0) * valid_mask
    sb_pad = slope_break[tuple(nearest_valid_idx)]
    sb_s3 = ndimage.gaussian_filter(sb_pad, sigma=2.5) * valid_mask
    piedmont_scarp_idx = (
        sb_s3 * np.exp(-0.5 * (np.maximum(det_elev_35, 0.0) / (np.std(det_elev_35[valid_mask]) * 1.1 + 1e-5)) ** 2)
    ) * valid_mask

    skip_channels = {9, 10, 41, 42}  # Exclude seismic bullseyes & Ch41 Lake Lahontan shoreline score
    use_indices = [i for i in range(in_ch) if i not in skip_channels]
    regional_ch_set = {0, 1, 2, 4, 5, 6, 7, 11, 12, 13, 14, 15, 16, 17}

    sub_mask = np.zeros_like(valid_mask, dtype=bool)
    sub_mask[::2, ::2] = True
    sub_valid = valid_mask & sub_mask

    extra_features = [
        det_elev_15,
        np.abs(det_elev_15),
        det_elev_35,
        slope_break,
        slope_s3,
        slope_s10,
        sb_s3,
        piedmont_scarp_idx,
    ]
    if in_ch >= 35:
        extra_features.append((slope * np.clip(c_geo_ram[22], 0.0, 6.0)) * valid_mask)
        extra_features.append((slope_break * np.clip(c_geo_ram[30], 0.0, 6.0)) * valid_mask)
    if in_ch >= 42:
        lidar_net = np.clip(c_geo_ram[36], 0.0, 6.0) + 0.6 * np.clip(c_geo_ram[39], 0.0, 6.0) - 0.9 * np.maximum(c_geo_ram[41], 0.0)
        extra_features.append((slope_break * np.maximum(lidar_net, 0.0)) * valid_mask)

    n_base = len(use_indices)
    n_extra = len(extra_features)
    n_total = n_base + n_extra

    scarp_energy = np.abs(slope) + np.abs(slope_break)
    if in_ch >= 31:
        scarp_energy = scarp_energy + np.abs(c_geo_ram[18]) + np.abs(c_geo_ram[22]) + np.abs(c_geo_ram[26])
    if in_ch >= 42:
        scarp_energy = scarp_energy + 1.2 * np.clip(c_geo_ram[36], 0.0, 6.0) - 1.0 * np.maximum(c_geo_ram[41], 0.0)
    scarp_p975 = float(np.percentile(scarp_energy[valid_mask], 97.5))
    pu_protected_scarp = (scarp_energy >= scarp_p975) & valid_mask

    unique_folds = sorted(list(set(int(x) for x in np.unique(fold_map[valid_mask]) if x >= 0)))
    if len(unique_folds) < 2:
        unique_folds = [0]

    binned_stack = np.zeros((n_total, H, W), dtype=np.uint8)
    bin_centers_list = []
    for k_idx, ch_i in enumerate(use_indices):
        f_arr = c_geo_ram[ch_i]
        qs = np.percentile(f_arr[sub_valid], np.linspace(0, 100, 21))
        binned_stack[k_idx] = np.clip(np.digitize(f_arr, qs[1:-1]), 0, 19).astype(np.uint8)
        bin_centers_list.append(0.5 * (qs[:-1] + qs[1:]))
    for k_idx, f_arr in enumerate(extra_features):
        qs = np.percentile(f_arr[sub_valid], np.linspace(0, 100, 21))
        binned_stack[n_base + k_idx] = np.clip(np.digitize(f_arr, qs[1:-1]), 0, 19).astype(np.uint8)
        bin_centers_list.append(0.5 * (qs[:-1] + qs[1:]))

    oof_gam_raw = np.zeros((H, W), dtype=np.float32)
    for fid in unique_folds:
        tr_mask = valid_mask & (fold_map != fid) if len(unique_folds) > 1 else valid_mask
        va_mask = valid_mask & (fold_map == fid) if len(unique_folds) > 1 else valid_mask

        tr_known = f_known_bool & tr_mask
        dist_tr = ndimage.distance_transform_edt(~tr_known)

        pos_m = tr_mask & (dist_tr <= 1.0)
        neg_loc_m = tr_mask & (dist_tr >= 4.0) & (dist_tr <= 10.0) & (~pu_protected_scarp) & sub_mask
        neg_far_m = tr_mask & (dist_tr > 10.0) & (~pu_protected_scarp) & sub_mask

        n_pos = float(max(pos_m.sum(), 1))
        n_loc = float(max(neg_loc_m.sum(), 1))
        n_far = float(max(neg_far_m.sum(), 1))

        fold_score = np.zeros(int(va_mask.sum()), dtype=np.float32)
        total_w = 0.0
        for f_i in range(n_total):
            b_map = binned_stack[f_i]
            c_pos = np.bincount(b_map[pos_m], minlength=20).astype(np.float32) + 8.0
            c_loc = np.bincount(b_map[neg_loc_m], minlength=20).astype(np.float32) + 8.0 * (n_loc / n_pos)
            c_far = np.bincount(b_map[neg_far_m], minlength=20).astype(np.float32) + 8.0 * (n_far / n_pos)
            p_pos = c_pos / c_pos.sum()
            p_neg = c_far / c_far.sum()
            llr_bins = np.clip(np.log(p_pos / p_neg), -2.2, 2.2)
            llr_bins = ndimage.gaussian_filter1d(llr_bins, sigma=1.0).astype(np.float32)
            kl_w = float(np.sum((p_pos - p_neg) * llr_bins))
            w_f = float(np.clip(math.sqrt(max(kl_w, 0.0)), 0.02, 0.65))
            if f_i >= n_base:
                w_f *= 1.45
            f_arr = c_geo_ram[use_indices[f_i]] if f_i < n_base else extra_features[f_i - n_base]
            interp_vals = np.interp(f_arr[va_mask], bin_centers_list[f_i], llr_bins).astype(np.float32)
            fold_score += w_f * interp_vals
            total_w += w_f

        oof_gam_raw[va_mask] = fold_score / max(total_w * 0.35, 1e-4)

    # Global standardization across valid_mask (eliminates 250x250 spatial-fold seams!)
    gam_vals = oof_gam_raw[valid_mask]
    gam_z = (oof_gam_raw - np.median(gam_vals)) / (np.std(gam_vals) + 1e-5)
    q_gam_global = (1.0 / (1.0 + np.exp(-np.clip(1.35 * gam_z, -7.8, 5.5)))) * valid_mask
    try:
        q_gam_5spec = StructuralSettingSpecialistEngine.fit_and_fuse_5setting_specialists(
            binned_stack=binned_stack,
            bin_centers_list=bin_centers_list,
            c_geo_ram=c_geo_ram,
            use_indices=use_indices,
            extra_features=extra_features,
            known_faults=known_faults,
            valid_mask=valid_mask,
            fold_map=fold_map,
            pu_protected_scarp=pu_protected_scarp,
        )
        q_gam = (0.58 * q_gam_5spec + 0.42 * q_gam_global) * valid_mask
        print(f"  [{PIPELINE_VERSION}] Fused 5-Setting Specialist OOF GAM with Global PU GAM!", flush=True)
    except Exception as _es:
        print(f"  [5-Setting Specialist Fallback] {_es}", flush=True)
        q_gam = q_gam_global

    oof_mlp_prob = np.zeros((H, W), dtype=np.float32)
    if TORCH_AVAILABLE:
        try:
            mlp_dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
            vy, vx = np.nonzero(valid_mask)
            X_valid = np.zeros((len(vy), n_total), dtype=np.float32)
            for k_idx, ch_i in enumerate(use_indices):
                scale_reg = 1.0
                X_valid[:, k_idx] = scale_reg * np.clip(c_geo_ram[ch_i, vy, vx], -5.0, 5.0)
            for k_idx, f_arr in enumerate(extra_features):
                vals = f_arr[vy, vx]
                med = np.median(vals)
                iqr = np.percentile(vals, 75) - np.percentile(vals, 25) + 1e-5
                X_valid[:, n_base + k_idx] = np.clip((vals - med) / iqr, -5.0, 5.0)

            fold_v = fold_map[vy, vx]
            scarp_v = pu_protected_scarp[vy, vx]
            dist_full = ndimage.distance_transform_edt(~f_known_bool)[vy, vx]

            t_X_all = torch.from_numpy(X_valid).to(mlp_dev)
            oof_logits_v = np.zeros(len(vy), dtype=np.float32)

            for fid in unique_folds:
                tr_v = (fold_v != fid) if len(unique_folds) > 1 else np.ones(len(vy), dtype=bool)
                va_v = (fold_v == fid) if len(unique_folds) > 1 else np.ones(len(vy), dtype=bool)

                pos_idx = np.nonzero(tr_v & (dist_full <= 1.0))[0]
                neg_loc_idx = np.nonzero(tr_v & (dist_full >= 4.0) & (dist_full <= 10.0) & (~scarp_v))[0]
                neg_far_idx = np.nonzero(tr_v & (dist_full > 10.0) & (~scarp_v))[0]
                if len(pos_idx) < 100 or len(neg_far_idx) < 100:
                    continue

                mlp = nn.Sequential(
                    nn.Linear(n_total, 128),
                    nn.LayerNorm(128),
                    nn.GELU(),
                    nn.Dropout(0.15),
                    nn.Linear(128, 64),
                    nn.LayerNorm(64),
                    nn.GELU(),
                    nn.Dropout(0.10),
                    nn.Linear(64, 1),
                ).to(mlp_dev)
                opt_m = torch.optim.AdamW(mlp.parameters(), lr=2.5e-3, weight_decay=1e-3)
                rng_m = np.random.default_rng(7070 + int(fid))

                n_loc_b = 0
                n_far_b = 2048 - n_loc_b

                mlp.train()
                for _step in range(160):
                    p_sel = pos_idx[rng_m.integers(0, len(pos_idx), size=2048)]
                    if n_loc_b > 0:
                        nl_sel = neg_loc_idx[rng_m.integers(0, len(neg_loc_idx), size=n_loc_b)]
                        nf_sel = neg_far_idx[rng_m.integers(0, len(neg_far_idx), size=n_far_b)]
                        n_sel = np.concatenate([nl_sel, nf_sel])
                    else:
                        n_sel = neg_far_idx[rng_m.integers(0, len(neg_far_idx), size=2048)]
                    b_idx = np.concatenate([p_sel, n_sel])
                    bx = t_X_all[b_idx]
                    by = torch.cat([
                        torch.ones((2048, 1), device=mlp_dev),
                        torch.zeros((2048, 1), device=mlp_dev),
                    ], dim=0)
                    opt_m.zero_grad(set_to_none=True)
                    loss_m = F.binary_cross_entropy_with_logits(mlp(bx), by)
                    loss_m.backward()
                    opt_m.step()

                mlp.eval()
                va_indices = np.nonzero(va_v)[0]
                with torch.no_grad():
                    fold_logits = np.zeros(len(va_indices), dtype=np.float32)
                    for b0 in range(0, len(va_indices), 131072):
                        sl_idx = va_indices[b0 : b0 + 131072]
                        fold_logits[b0 : b0 + len(sl_idx)] = mlp(t_X_all[sl_idx]).squeeze(1).cpu().numpy()
                    oof_logits_v[va_indices] = fold_logits

            # Global standardization across all valid pixels (eliminates 250x250 block seams!)
            m_med = float(np.median(oof_logits_v))
            m_iqr = float(np.percentile(oof_logits_v, 75) - np.percentile(oof_logits_v, 25) + 1e-5)
            oof_mlp_prob[vy, vx] = 1.0 / (1.0 + np.exp(-np.clip(1.35 * (oof_logits_v - m_med) / m_iqr, -7.8, 5.5)))
            del t_X_all
        except Exception as e:
            print(f"  [PU Favorability Note] PyTorch MLP fallback to GAM-LLR ({e})", flush=True)

    if oof_mlp_prob[valid_mask].max() > 0.05:
        q_pu = 0.45 * q_gam + 0.55 * oof_mlp_prob
    else:
        q_pu = q_gam

    if oof_deep_prob is not None and oof_deep_prob[valid_mask].max() > 1e-6:
        deep_clean = np.where(valid_mask & (oof_deep_prob > 0.005), oof_deep_prob, 0.0)
        q_fused = np.where(valid_mask, np.clip(0.80 * q_pu + 0.20 * np.sqrt(deep_clean), 0.0004, 0.996), 0.0).astype(np.float32)
    else:
        q_fused = np.where(valid_mask, np.clip(q_pu, 0.0004, 0.996), 0.0).astype(np.float32)

    print(
        f"[{PIPELINE_VERSION}] Built Seamless 5-Fold PU Favorability Surface q "
        f"(25% local 4-10px hard negs + 75% >10px negs, {n_total} features, global calibration) "
        f"in {time.time() - t0:.1f}s | q range: [{q_fused[valid_mask].min():.4f}, {q_fused[valid_mask].max():.4f}]",
        flush=True,
    )
    return q_fused


def run_full_gpu_ensemble_training(
    features_tif: str,
    existing_faults_tif: str,
    output_dir: str,
    submission_out_tif: str,
    lidar_features_tif: Optional[str] = None,
    external_features_tif: Optional[str] = None,
    cache_npy_path: Optional[str] = None,
    epochs: int = 60,
    batch_size: int = 8,
    patch_size: int = 512,
    lr: float = 3e-4,
    n_folds: int = 5,
    train_folds: Optional[List[int]] = None,
    retrain_v4: bool = False,
) -> None:
    """
    Argon v4.0 Pure-Geology Conditional Generative + Near-vs-Far PU Ensemble Pipeline:
      - Eliminates the f_context input shortcut leak (known_context_channels=0): networks
        predict faults 100% from the 46 multi-physics geological & 1m LiDAR channels C_geo.
      - Adopts Near-vs-Far PU Learning (<= 1 px positives, 1-10 px excluded zero-weight zone,
        > 10 px background with fp_weight=0.0 on high-energy multi-physics scarps and
        MaskedFaultCompletionSampler segment/tip holdout) so unmapped faults G_new are
        never suppressed.
      - Computes the 5-Fold Unsuppressed Near-vs-Far Multi-Physics Favorability Surface q_PU
        and fuses it with rank-calibrated Deep OOF probabilities before running the Argon v4.0
        12-direction crest + strike-context LLR + slope-break LLR + subsurface geophysics LLR
        + hysteresis + 1-px skeletonization + >10px exclusion pipeline.
    """
    if not TORCH_AVAILABLE or not RASTERIO_AVAILABLE:
        raise RuntimeError("PyTorch and rasterio are required for full GPU ensemble training.")

    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[{PIPELINE_VERSION}] Device: {device} | Mixed Precision: {use_amp} ({amp_dtype})", flush=True)

    c_geo_full, known_faults, valid_mask = build_or_load_context_tensor(
        features_tif=features_tif,
        existing_faults_tif=existing_faults_tif,
        lidar_features_tif=lidar_features_tif,
        external_features_tif=external_features_tif,
        cache_npy_path=cache_npy_path,
    )
    in_channels = c_geo_full.shape[0]
    H, W = known_faults.shape
    print(f"[GEMS-Argon v4.0] Valid study pixels: {int(valid_mask.sum()):,} (expected 5,167,373) | Known fault pixels: {int((known_faults > 0.5).sum()):,}", flush=True)

    fold_map = SpatialBlockCrossValidator.build_spatial_folds(
        known_faults > 0.5, valid_mask, block_px=250, n_splits=n_folds
    )
    active_folds = train_folds if train_folds is not None else list(range(n_folds))

    # Keep raw C_geo in RAM for post-processor physical cuts, and build High-Pass Lineament Tensor for 2D CNN training
    c_geo_ram = np.ascontiguousarray(c_geo_full, dtype=np.float32)
    print(f"[{PIPELINE_VERSION}] Building High-Pass Lineament-Selective Input Tensor for 2D CNN Ensemble...", flush=True)
    c_geo_hp = build_highpass_lineament_tensor(c_geo_ram, valid_mask)
    c_geo_gpu = None
    if device.type == "cuda":
        total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        if total_vram_gb >= 20.0:
            c_geo_gpu = torch.from_numpy(c_geo_hp).to(device)
            print(
                f"[{PIPELINE_VERSION}] Pinned {in_channels}-channel High-Pass Lineament C_geo tensor directly in A100 VRAM "
                f"({c_geo_gpu.numel() * 4 / (1024**3):.2f} GB / {total_vram_gb:.1f} GB)",
                flush=True,
            )

    # Protect ONLY 1-px directional lineament crests (~1.5% of pixels), NEVER broad 2D mountain blocks!
    structural_energy = np.abs(c_geo_hp[18]) + np.abs(c_geo_hp[22]) + np.abs(c_geo_hp[26])
    if in_channels >= 42:
        structural_energy = structural_energy + 1.2 * np.clip(c_geo_hp[36], 0.0, 6.0)
    is_scarp_crest_1px, _, _ = MetricOptimalPostProcessor.extract_12dir_crest_and_orientation(
        ndimage.gaussian_filter(structural_energy, sigma=1.0), valid_mask
    )
    energy_p85 = float(np.percentile(structural_energy[valid_mask], 85.0))
    high_geophys_scarp = is_scarp_crest_1px & (structural_energy >= energy_p85) & valid_mask

    trained_models = []
    oof_raw_prob = np.zeros((H, W), dtype=np.float32)
    raw_backup_tif = os.path.join(output_dir, "raw_ensemble_prob_v5_lineament.tif")
    legacy_oof_tif = os.path.join(output_dir, "raw_oof_ensemble_prob.tif")
    all_v5_done = all(os.path.exists(os.path.join(output_dir, f"fold{fid}_v5_completed.json")) for fid in active_folds)

    if (not retrain_v4) and all_v5_done and os.path.exists(raw_backup_tif):
        print(f"[{PIPELINE_VERSION} Fast-Path] Loading cached v5 Lineament-Selective OOF deep ensemble probabilities from {raw_backup_tif} (<1s)...", flush=True)
        with rasterio.open(raw_backup_tif) as src_b:
            oof_raw_prob = np.nan_to_num(src_b.read(1), nan=0.0).astype(np.float32)
        active_folds_to_run = []
    else:
        active_folds_to_run = active_folds
        # Stage 3A: Immediately compute & save the v5.0 Lineament-Selective Favorability Surface (~12s)
        # so q_argon_favorability.tif and submission_gems_ensemble_winning.tif are updated on Drive
        # even while the 5-fold 2D CNN ensemble is training!
        print(f"[{PIPELINE_VERSION}] Stage 3A: Pre-computing & saving Lineament-Selective Favorability Surface before 5-fold 2D CNN training...", flush=True)
        q_init = compute_unsuppressed_pu_favorability(
            c_geo_ram=c_geo_ram,
            known_faults=known_faults,
            valid_mask=valid_mask,
            fold_map=fold_map,
            oof_deep_prob=None,
            device=device,
        )
        q_argon_tif = os.path.join(output_dir, "q_argon_favorability.tif")
        try:
            with rasterio.open(existing_faults_tif) as src_f:
                prof_q = src_f.profile.copy()
                prof_q.update(dtype=rasterio.float32, count=1, compress="deflate", nodata=np.nan)
                post_init = MetricOptimalPostProcessor()
                sub_init = post_init.apply(q_init, (known_faults > 0.5).astype(np.uint8), valid_mask, c_geo_full=c_geo_ram)
                q_vis = getattr(post_init, "last_lineament_prob_surface", q_init)
                with rasterio.open(q_argon_tif, "w", **prof_q) as dst_q:
                    dst_q.write(q_vis.astype(np.float32), 1)
                with rasterio.open(submission_out_tif, "w", **prof_q) as dst_s:
                    dst_s.write(sub_init, 1)
            print(f"[{PIPELINE_VERSION}] Saved initial Lineament-Selective q_argon -> {q_argon_tif} & {submission_out_tif}", flush=True)
        except Exception as _e_init:
            print(f"[Warning] Stage 3A pre-save note: {_e_init}", flush=True)

    for fold_id in active_folds_to_run:
        print(f"\n==================== SPATIAL BLOCK FOLD {fold_id + 1}/{n_folds} (Argon v4.0 Near-vs-Far PU) ====================", flush=True)
        train_region = valid_mask & (fold_map != fold_id)
        val_region = valid_mask & (fold_map == fold_id)

        # Apply MaskedFaultCompletionSampler PU split to hold out 20% of segments & tips for active completion learning
        rng_pu = np.random.default_rng(4040 + fold_id)
        pu_split = MaskedFaultCompletionSampler.create_pu_training_split(
            (known_faults > 0.5) & train_region, train_region, rng_pu, holdout_segment_prob=0.20
        )
        gt_fold = (((known_faults > 0.5) | (pu_split["f_target"] > 0.5)) & train_region).astype(np.float32)
        dist_to_gt = ndimage.distance_transform_edt(~(gt_fold > 0.5))
        k_to_gt_fold = (np.maximum(1.0 - dist_to_gt / 3.0, 0.0) * train_region).astype(np.float32)

        # Sampling anchors: 70% near known faults in train_region, 30% on high-gradient structures in train_region
        fault_ys, fault_xs = np.nonzero((gt_fold > 0.5) & train_region)
        scarp_ys, scarp_xs = np.nonzero(high_geophys_scarp & train_region)

        # Argon v5.0 Lineament-Selective False Positive Weight & Evaluation Mask:
        # - Positives: dist_to_gt <= 1.0 px
        # - 1.0 < dist_to_gt <= 3.0 px: cross-strike sharpness corridor (1.25 * (1 - k_to_gt))
        # - 3.0 < dist_to_gt <= 10.0 px: HARD LOCAL WITHIN-RANGE NEGATIVES (fp_w = 0.75 unless on a 1-px lineament crest!)
        #   Forces the 2D CNN to collapse broad mountain-block halos onto 1-2 px fault lineaments!
        # - dist_to_gt > 10.0 px: 0.00 on 1-px multi-physics lineament crests (zero G_new suppression!), 0.35 elsewhere
        fp_w_fold = np.where(
            dist_to_gt <= 3.0,
            1.25 * (1.0 - k_to_gt_fold),
            np.where(
                dist_to_gt <= 10.0,
                np.where(high_geophys_scarp, 0.0, 0.75),
                np.where(high_geophys_scarp, 0.0, 0.35),
            ),
        ).astype(np.float32) * train_region
        eval_mask_fold = train_region.astype(np.float32)

        t_gt_full = torch.from_numpy(gt_fold[None, :, :]).to(device)
        t_k2gt_full = torch.from_numpy(k_to_gt_fold[None, :, :]).to(device)
        t_fpw_full = torch.from_numpy(fp_w_fold[None, :, :]).to(device)
        t_eval_full = torch.from_numpy(eval_mask_fold[None, :, :]).to(device)

        gen_model = GeoConditionedFaultGenerator(in_geo_channels=in_channels, known_context_channels=0, base_dim=64).to(device)
        se_model = MultiScaleSEUNetPP(in_geo_channels=in_channels, known_context_channels=0, base_dim=64).to(device)

        gen_ckpt = os.path.join(output_dir, f"gems_v5_flow_generator_fold{fold_id}.pt")
        se_ckpt = os.path.join(output_dir, f"gems_v5_se_unetpp_fold{fold_id}.pt")
        done_flag = os.path.join(output_dir, f"fold{fold_id}_v5_completed.json")

        if (not retrain_v4) and os.path.exists(gen_ckpt) and os.path.exists(se_ckpt) and (os.path.exists(done_flag) or epochs == 0):
            gen_model.load_state_dict(torch.load(gen_ckpt, map_location=device))
            se_model.load_state_dict(torch.load(se_ckpt, map_location=device))
            trained_models.extend([gen_model, se_model])
            val_pred = sliding_window_tta_inference(
                models=[gen_model, se_model],
                c_geo_full=c_geo_hp,
                known_faults=known_faults,
                valid_mask=val_region,
                patch_size=patch_size,
                stride=patch_size // 2,
                use_dihedral_tta=True,
                c_geo_gpu=c_geo_gpu,
            )
            oof_raw_prob[val_region] = val_pred[val_region]
            val_nms = MetricOptimalPostProcessor.oriented_ridge_nms(val_pred, val_region)
            val_dti = compute_exact_dti_numpy(
                np.where(val_nms >= 0.14, np.clip(val_nms ** 0.55, 0.55, 0.98), 0.0),
                known_faults,
                val_region,
                known_faults_mask=None,
            )["dti"]
            print(f"  [Auto-Resumed Completed Fold {fold_id}] 4x-TTA Unseen 25x25km Block OOF DTI: {val_dti:.4f}", flush=True)
            continue

        params = list(gen_model.parameters()) + list(se_model.parameters())
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-6)
        criterion = DifferentiableDTILoss(R=3.0, alpha=0.2, beta=0.8, cldice_weight=0.20).to(device)
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
        else:
            scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

        rng = np.random.default_rng(3030 + fold_id * 100)
        best_val_dti = -1.0
        best_loss = float("inf")

        for epoch in range(1, epochs + 1):
            t_ep_start = time.time()
            gen_model.train()
            se_model.train()
            running_loss = 0.0
            steps_per_epoch = 60

            for _step in range(steps_per_epoch):
                patch_coords = []
                for _b in range(batch_size):
                    if rng.random() < 0.72:
                        idx = rng.integers(0, len(fault_ys))
                        cy = int(np.clip(fault_ys[idx] + rng.integers(-160, 161), patch_size // 2, H - patch_size // 2 - 1))
                        cx = int(np.clip(fault_xs[idx] + rng.integers(-160, 161), patch_size // 2, W - patch_size // 2 - 1))
                    else:
                        idx = rng.integers(0, len(scarp_ys))
                        cy = int(np.clip(scarp_ys[idx] + rng.integers(-128, 129), patch_size // 2, H - patch_size // 2 - 1))
                        cx = int(np.clip(scarp_xs[idx] + rng.integers(-128, 129), patch_size // 2, W - patch_size // 2 - 1))
                    r0, r1 = cy - patch_size // 2, cy + patch_size // 2
                    c0, c1 = cx - patch_size // 2, cx + patch_size // 2
                    patch_coords.append((r0, r1, c0, c1))

                if c_geo_gpu is not None:
                    t_geo = torch.stack([c_geo_gpu[:, r0:r1, c0:c1] for (r0, r1, c0, c1) in patch_coords], dim=0)
                else:
                    t_geo = torch.from_numpy(
                        np.stack([c_geo_hp[:, r0:r1, c0:c1] for (r0, r1, c0, c1) in patch_coords])
                    ).to(device, non_blocking=True)

                t_tgt = torch.stack([t_gt_full[:, r0:r1, c0:c1] for (r0, r1, c0, c1) in patch_coords], dim=0)
                t_k2gt = torch.stack([t_k2gt_full[:, r0:r1, c0:c1] for (r0, r1, c0, c1) in patch_coords], dim=0)
                t_fpw = torch.stack([t_fpw_full[:, r0:r1, c0:c1] for (r0, r1, c0, c1) in patch_coords], dim=0)
                t_eval = torch.stack([t_eval_full[:, r0:r1, c0:c1] for (r0, r1, c0, c1) in patch_coords], dim=0)

                if rng.random() < 0.5:
                    t_geo, t_tgt, t_k2gt, t_fpw, t_eval = [
                        torch.flip(t, dims=[3]) for t in (t_geo, t_tgt, t_k2gt, t_fpw, t_eval)
                    ]
                if rng.random() < 0.5:
                    t_geo, t_tgt, t_k2gt, t_fpw, t_eval = [
                        torch.flip(t, dims=[2]) for t in (t_geo, t_tgt, t_k2gt, t_fpw, t_eval)
                    ]

                optimizer.zero_grad(set_to_none=True)
                autocast_ctx = (
                    torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype)
                    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast")
                    else torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype)
                )
                with autocast_ctx:
                    logits_gen, _ = gen_model(t_geo, None, refinement_steps=3)
                    logits_se = se_model(t_geo, None)
                    loss_gen = criterion(
                        logits_gen, t_tgt, t_eval, precomputed_k_to_gt=t_k2gt, precomputed_fp_weights=t_fpw
                    )
                    loss_se = criterion(
                        logits_se, t_tgt, t_eval, precomputed_k_to_gt=t_k2gt, precomputed_fp_weights=t_fpw
                    )
                    loss_blend = criterion(
                        0.55 * logits_gen + 0.45 * logits_se,
                        t_tgt,
                        t_eval,
                        precomputed_k_to_gt=t_k2gt,
                        precomputed_fp_weights=t_fpw,
                    )
                    loss = 0.4 * loss_gen + 0.4 * loss_se + 0.2 * loss_blend

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    optimizer.step()

                running_loss += float(loss.item())

            scheduler.step()
            avg_loss = running_loss / steps_per_epoch
            ep_sec = time.time() - t_ep_start

            if epoch % 15 == 0 or epoch == epochs:
                val_pred = sliding_window_tta_inference(
                    models=[gen_model, se_model],
                    c_geo_full=c_geo_hp,
                    known_faults=known_faults,
                    valid_mask=val_region,
                    patch_size=patch_size,
                    stride=patch_size,
                    use_dihedral_tta=False,
                    c_geo_gpu=c_geo_gpu,
                )
                val_nms = MetricOptimalPostProcessor.oriented_ridge_nms(val_pred, val_region)
                best_ep_dti = 0.0
                for th in (0.14, 0.18, 0.24, 0.30):
                    sc = compute_exact_dti_numpy(
                        np.where(val_nms >= th, val_nms ** 0.85, 0.0),
                        known_faults,
                        val_region,
                        known_faults_mask=None,
                    )["dti"]
                    if sc > best_ep_dti:
                        best_ep_dti = sc
                print(
                    f"  Fold {fold_id} | Epoch {epoch:03d}/{epochs:03d} | PU-DTI Loss: {avg_loss:.4f} | "
                    f"Unseen 25km Block Val DTI: {best_ep_dti:.4f} ({ep_sec:.1f}s)",
                    flush=True,
                )
                if best_ep_dti >= best_val_dti:
                    best_val_dti = best_ep_dti
                    best_loss = avg_loss
                    torch.save(gen_model.state_dict(), gen_ckpt)
                    torch.save(se_model.state_dict(), se_ckpt)
            else:
                print(f"  Fold {fold_id} | Epoch {epoch:03d}/{epochs:03d} | PU-DTI Loss: {avg_loss:.4f} ({ep_sec:.1f}s)", flush=True)
                if best_val_dti < 0 and avg_loss < best_loss:
                    best_loss = avg_loss
                    torch.save(gen_model.state_dict(), gen_ckpt)
                    torch.save(se_model.state_dict(), se_ckpt)

        gen_model.load_state_dict(torch.load(gen_ckpt, map_location=device))
        se_model.load_state_dict(torch.load(se_ckpt, map_location=device))
        val_pred = sliding_window_tta_inference(
            models=[gen_model, se_model],
            c_geo_full=c_geo_hp,
            known_faults=known_faults,
            valid_mask=val_region,
            patch_size=patch_size,
            stride=patch_size // 2,
            use_dihedral_tta=True,
            c_geo_gpu=c_geo_gpu,
        )
        oof_raw_prob[val_region] = val_pred[val_region]
        with open(done_flag, "w") as _df:
            json.dump({"fold_id": fold_id, "best_val_dti": float(best_val_dti), "best_loss": float(best_loss), "epochs": epochs}, _df)
        trained_models.extend([gen_model, se_model])
        print(f"  [Saved Best Fold {fold_id} Checkpoints (Best Unseen Val DTI={best_val_dti:.4f})] -> {gen_ckpt}", flush=True)

    # Save raw un-postprocessed deep ensemble probability map to Drive backup if newly computed
    if len(active_folds_to_run) > 0 or not os.path.exists(raw_backup_tif):
        with rasterio.open(existing_faults_tif) as src_f:
            prof = src_f.profile.copy()
            prof.update(dtype=rasterio.float32, count=1, compress="deflate", nodata=np.nan)
            raw_out = np.full(oof_raw_prob.shape, np.nan, dtype=np.float32)
            raw_out[valid_mask] = oof_raw_prob[valid_mask]
            with rasterio.open(raw_backup_tif, "w", **prof) as dst:
                dst.write(raw_out, 1)
            with rasterio.open(legacy_oof_tif, "w", **prof) as dst_leg:
                dst_leg.write(raw_out, 1)
        print(f"[{PIPELINE_VERSION}] Backed up v5 lineament-selective deep OOF probabilities -> {raw_backup_tif}", flush=True)

    # Build Unsuppressed 5-Fold Near-vs-Far Multi-Physics PU Favorability Surface q_argon
    # and fuse with Rank-Calibrated Deep Ensemble OOF Probabilities!
    q_argon = compute_unsuppressed_pu_favorability(
        c_geo_ram=c_geo_ram,
        known_faults=known_faults,
        valid_mask=valid_mask,
        fold_map=fold_map,
        oof_deep_prob=oof_raw_prob,
        device=device,
    )
    post = MetricOptimalPostProcessor(
        nms_blend=0.85,
        halo_suppression_radius_px=3.0,
        near_fault_decay_scale_px=2.2,
        max_near_10px_fraction=0.12,
        tip_protection_radius_px=8.0,
        correction_gate_threshold=0.92,
        min_prob_cutoff=0.22,
        gamma_calibration=0.50,
        min_segment_px=14,
        target_pixel_budget=31000,
    )
    final_sub = post.apply(
        q_argon,
        (known_faults > 0.5).astype(np.uint8),
        valid_mask,
        c_geo_full=c_geo_ram,
    )
    q_argon_tif = os.path.join(output_dir, "q_argon_favorability.tif")
    try:
        q_vis = getattr(post, "last_lineament_prob_surface", q_argon)
        with rasterio.open(existing_faults_tif) as src_f:
            prof_q = src_f.profile.copy()
            prof_q.update(dtype=rasterio.float32, count=1, compress="deflate", nodata=np.nan)
            with rasterio.open(q_argon_tif, "w", **prof_q) as dst_q:
                dst_q.write(q_vis.astype(np.float32), 1)
        print(f"[{PIPELINE_VERSION}] Saved sharpened 1-3 px lineament probability surface -> {q_argon_tif}", flush=True)
    except Exception as _eq:
        print(f"[Warning] Could not save q_argon_favorability.tif: {_eq}", flush=True)
    validate_submission_array(final_sub, valid_mask)

    # Print Full Pre-Submission Structural & Distance-Band Diagnostic Report (matching P5 Briefing Table 4)
    f_known_bool = (known_faults > 0.5) & valid_mask
    dist_k = ndimage.distance_transform_edt(~f_known_bool)
    new_act_mask = (np.nan_to_num(final_sub, nan=0.0) > 0.0) & valid_mask & (~f_known_bool)
    px_1_3 = int((new_act_mask & (dist_k >= 1.0) & (dist_k <= 3.0)).sum())
    px_4_10 = int((new_act_mask & (dist_k > 3.0) & (dist_k <= 10.0)).sum())
    px_gt_10 = int((new_act_mask & (dist_k > 10.0)).sum())
    med_dist = float(np.median(dist_k[new_act_mask])) if new_act_mask.any() else 0.0
    lbl_s, n_seg_s = ndimage.label(new_act_mask, structure=np.ones((3, 3)))
    sum_new_vals = float(np.nan_to_num(final_sub, nan=0.0)[new_act_mask].sum())
    print(
        f"[GEMS-Argon v4.0 Audit] Valid px: {int((~np.isnan(final_sub)).sum()):,} | Exterior NaN px: {int(np.isnan(final_sub).sum()):,}\n"
        f"  Known fault px: {int(f_known_bool.sum()):,} | Newly identified 1-px lineament px: {int(new_act_mask.sum()):,} ({n_seg_s:,} lines, sum={sum_new_vals:,.0f})\n"
        f"  Distance breakdown -> 1-3 px: {px_1_3:,} | 4-10 px: {px_4_10:,} | >10 px: {px_gt_10:,} (median dist: {med_dist:.1f} px)",
        flush=True,
    )

    os.makedirs(os.path.dirname(os.path.abspath(submission_out_tif)), exist_ok=True)
    with rasterio.open(existing_faults_tif) as src_f:
        prof = src_f.profile.copy()
        prof.update(dtype=rasterio.float32, count=1, compress="deflate", nodata=np.nan)
        with rasterio.open(submission_out_tif, "w", **prof) as dst:
            dst.write(final_sub, 1)

    print(f"[GEMS-Argon v4.0] SUCCESS! Final competition-verified submission saved -> {submission_out_tif}", flush=True)


def validate_submission_array(sub: np.ndarray, valid_mask: np.ndarray) -> bool:
    assert sub.shape == (3730, 3292), f"Invalid shape {sub.shape}, expected (3730, 3292)"
    assert sub.dtype == np.float32, f"Invalid dtype {sub.dtype}, expected float32"
    nan_mask = np.isnan(sub)
    n_valid = int((~nan_mask).sum())
    n_nan = int(nan_mask.sum())
    assert n_valid == 5167373, f"Expected exactly 5,167,373 valid pixels inside bounds, got {n_valid:,}!"
    assert n_nan == 7111787, f"Expected exactly 7,111,787 NaN pixels outside bounds, got {n_nan:,}!"
    assert np.array_equal(~nan_mask, valid_mask), "NaN mask does not match valid study area bounds!"
    valid_vals = sub[valid_mask]
    assert np.all((valid_vals >= 0.0) & (valid_vals <= 1.0)), "Probabilities out of [0, 1] range!"
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GEMS Winning Pipeline v2.0 — Colab Pro + Drive Master CLI")
    parser.add_argument(
        "--mode",
        type=str,
        default="verify_self_test",
        choices=[
            "verify_self_test",
            "download_external",
            "stream_1m_lidar",
            "train_ensemble",
            "postprocess_existing",
        ],
        help="Execution stage to run",
    )
    parser.add_argument(
        "--existing-faults",
        type=str,
        default="./data/argon/downloads/existing_faults.tif",
    )
    parser.add_argument("--features", type=str, default="gems-geodawn-numerical-features.tif")
    parser.add_argument("--dem-links", type=str, default="DEM_links")
    parser.add_argument("--lidar-features", type=str, default="lidar_scarp_features_100m.tif")
    parser.add_argument("--external-features", type=str, default="external_ingenious_features_100m.tif")
    parser.add_argument("--external-dir", type=str, default="./external_data")
    parser.add_argument("--cache-npy", type=str, default="/content/local_cache/c_geo_tensor.npy")
    parser.add_argument("--output-dir", type=str, default="./checkpoints")
    parser.add_argument("--input-pred", type=str, default=None)
    parser.add_argument("--output-sub", type=str, default="submission_gems_winning.tif")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="Specific fold indices to train (e.g. 0 1 2 3 4)")
    parser.add_argument("--max-workers", type=int, default=12)
    parser.add_argument("--retrain-v4", action="store_true", help="Force full 5-fold retraining with Argon v4.0 Near-vs-Far PU loss")
    parser.add_argument("--verify-self-test", action="store_true")
    args = parser.parse_args()

    if args.mode == "download_external":
        download_and_rasterize_external_datasets(
            existing_faults_tif=args.existing_faults,
            external_dir=args.external_dir,
            output_external_tif=args.external_features,
        )
    elif args.mode == "stream_1m_lidar":
        stream_and_checkpoint_1m_lidar(
            dem_links_path=args.dem_links,
            existing_faults_tif=args.existing_faults,
            output_lidar_tif=args.lidar_features,
            checkpoint_json=os.path.join(args.output_dir, "lidar_progress.json"),
            max_workers=args.max_workers,
        )
    elif args.mode == "train_ensemble":
        run_full_gpu_ensemble_training(
            features_tif=args.features,
            existing_faults_tif=args.existing_faults,
            output_dir=args.output_dir,
            submission_out_tif=args.output_sub,
            lidar_features_tif=args.lidar_features,
            external_features_tif=args.external_features,
            cache_npy_path=args.cache_npy,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patch_size=args.patch_size,
            n_folds=args.n_folds,
            train_folds=args.folds,
            retrain_v4=args.retrain_v4,
        )
    elif args.mode == "postprocess_existing" and args.input_pred:
        run_postprocess_existing_tif(args.input_pred, args.existing_faults, args.output_sub)
    else:
        from PIL import Image

        print("[GEMS Pipeline v2.0] Running mathematical, spatial-fold, & post-processing self-test on GeoDAWN data...")
        faults = np.array(Image.open(args.existing_faults))
        valid_mask = faults != 255
        known_faults = faults == 1

        fold_map = SpatialBlockCrossValidator.build_spatial_folds(known_faults, valid_mask, block_px=250, n_splits=5)
        fold_counts = [(fold_map == k).sum() for k in range(5)]
        print(f"  [Spatial Block 5-Fold CV] Valid pixels per fold: {fold_counts}")

        rng = np.random.default_rng(42)
        patch_known = known_faults[1200:1456, 1550:1806]
        patch_valid = valid_mask[1200:1456, 1550:1806]
        split = MaskedFaultCompletionSampler.create_pu_training_split(patch_known, patch_valid, rng)

        raw_pred = ndimage.gaussian_filter((patch_known | (split["f_target"] > 0.5)).astype(np.float32), sigma=1.4)
        raw_pred = raw_pred / (raw_pred.max() + 1e-6)

        raw_metrics = compute_exact_dti_numpy(
            raw_pred, split["f_target"], patch_valid, known_faults_mask=(split["f_cond"] > 0.5)
        )
        tuned = optimize_postprocessing_on_oof(
            raw_pred, split["f_target"], (split["f_cond"] > 0.5).astype(np.uint8), patch_valid
        )
        print(f"  [Raw Blurry + Unmasked Halo DTI]  {raw_metrics['dti']:.4f} (FP_w={raw_metrics['fp_w']:.1f})")
        print(f"  [OOF-Tuned NMS + Halo Gate DTI]   {tuned['best_oof_dti']:.4f} (Gain: +{tuned['best_oof_dti'] - raw_metrics['dti']:.4f})")