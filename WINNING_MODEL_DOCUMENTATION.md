# Winning Model Documentation — DOE GEMS Prize (`id-333234`)

## 1. Executive Summary

Our solution for the DOE Geologic Enhanced Mapping System (GEMS) Prize predicts unmapped Quaternary and geothermal-relevant faults across the `3730 x 3292` (`100 m`, `EPSG:32611`) western Nevada GeoDAWN study area by combining **multi-scale 3DEP lidar geomorphology (`1 m`, `10 m`, and `20 m`)** with **100 m GeoDAWN potential-field geophysics** under an **exact Distance-Weighted Tversky Index (DTI) decision framework**.

Key pillars of our approach:
1. **Multi-Scale Spatial-Block Cross-Validated Deep Segmentation (`1 m` + `20 m` + `100 m`):**
   - **LidarSeg-20m (`L4`, 4 seeds × 4 spatial folds):** 6-channel rotation-invariant `20 m` lidar Difference-of-Gaussians (`40–1080 m`) and slope U-Net trained with `25.6 km × 25.6 km` spatial block holdout and 8-way dihedral test-time augmentation (`TTA`).
   - **Off-Flat LidarSeg-20m (`Loff4`, 4 seeds × 4 spatial folds):** Retrained with basin-floor training labels masked (`--no-label flat100`) so the network does not learn playa desiccation/shoreline/wash artifacts where basin-floor faults lack surface relief.
   - **16-Channel Positive-Unlabeled Scarp-Sharpened U-Net (`PU_Sharp`, 3 seeds × 4 spatial folds):** Fuses `20 m` DoG relief, slope, signed cross-slope normal curvature ($d_{nn}$), planform curvature ($d_{tt}$), shoreline cross-contour gradient discriminator, and paired-bank wash asymmetry with `1 m` lidar scarp height (`scarp_h_p99`), `8 m` slope break (`brk_b8_p99`), directional gradient coherence (`coherence`), and `100 m` GeoDAWN magnetic/gravity horizontal gradients (`tmi_hg`, `iso_grav_anom_hg`). Trained with `40 m` scarp-toe-snapped positive ribbons, Positive-Unlabeled (`PU`) negative decontamination around candidate unmapped fault corridors, top-2% hard-negative mining, and differentiable Soft-DTI (`0.2 FP, 0.8 FN`) loss.
   - **FaultSeg-100m (`PC27`, 27 runs × 4 spatial folds):** 32-channel `100 m` GeoDAWN + DEM U-Net ensemble providing cross-modal geophysical confirmation and coverage across the `8.4%` of the study area lacking 3DEP lidar.
2. **Geomorphic & Structural Landform Hygiene:**
   - Explicit physical filters on `10 m` and `20 m` lidar eliminate the primary false-positive landforms that mimic fault scarps in the Great Basin: flat basin floors (`det_elev` regional slope `< 5%`), two-sided incised river gorges (`trench` mask, e.g., Humboldt River bluffs), parallel trunk washes (`wash_bank` & `drainage_cut` via D8 steepest-descent flow accumulation), symmetric valleys and mountain crests (`break_10m`), contour-hugging volcanic mesa/caprock rims, short perpendicular canyon T-junction spurs (`prune_perp_spurs`), and upslope faceted-spur parallel echoes.
3. **Metric-Optimal Discrete Rendering under DTI ($\alpha = 0.2, \beta = 0.8, R = 3\text{ px}$):**
   - Under the triangular distance kernel $k(d) = \max(0, 1 - d/3)$ and $\beta/\alpha = 4:1$ FN-to-FP weighting, fractional soft probabilities are strictly dominated by binary `{0, 1}` skeletons rendered at probability-calibrated spatial densities: **two-position traces** above `~35%` hit rate, **1-row solid** on `20 m` scarp-toe ridges from `~19%–35%`, **1-in-2 dashes** from `~15%–19%`, and **1-in-3 dashes** (retaining `~72%` of kernel credit at `33%` pixel cost) from `~3.2%–15%`.

---

## 2. Pipeline Architecture (`Stage 1` → `Stage 5`)

```text
[Competition Rasters: existing_faults.tif, gems-geodawn-numerical-features.tif, tnm_items.json]
       │
       ├──► Stage 1 (gems_repro.features)
       │      • Fetch/verify public USGS 3DEP 1m/4m lidar + NBMG Quaternary Faults + USGS DS-249
       │      • Build 20 m elevation (elev20_dm.npy), 10 m break field (break_10m.tif),
       │        1 m scarp features (scarp_h_p99, brk_b8_p99, coherence), and geomorphic masks
       │        (flat_ground, range_interior, incised river trenches)
       │
       ├──► Stage 2 (gems_repro.proposals)
       │      • Staged proposal-layer GeoTIFFs and the deduplicated strand pool (pool_strands.json)
       │      • Shift / side-centre-side / dash renderers in strand_pool.py
       │
       ├──► Stage 3 (gems_repro.models) — All 4-fold 25.6-km Spatial Block CV + 8x Dihedral TTA
       │      • LidarSeg-20m (L4, 4 seeds) & Off-Flat LidarSeg-20m (Loff4, 4 seeds)
       │      • 16-ch PU-Sharpened Multi-Scale U-Net (PU_Sharp, 3 seeds: 20m + 1m scarp + 100m GeoDAWN)
       │      • FaultSeg-100m (PC27, 27 runs: 100m GeoDAWN + DEM) & ScarpNet-4m
       │
       ├──► Stage 4 (gems_repro.calibration)
       │      • 5-fold 25-km block-CV LightGBM strand ranker (coded_trace_score)
       │      • 13-subset least-squares logistic strand-rate calibration
       │      • Multi-tranche 20 m lidar scarp-toe strand placement (T1, 36.3k, 0.40, 0.32) & drainage/bend rules
       │
       └──► Stage 5 (gems_repro.assembly)
              • Off-flat verification of weak placements & flier dashes (scrubbing Loff4 < 0.25 fan washes)
              • 1D skeleton junction-splitting, tip/bend trimming, mesa-contour & parallel-halo filtering
              • Clean PU_Sharp + Loff4 + 1m scarp1m range-front/piedmont discovery + no-lidar PC27 coverage
              • 4-way-confirmed range-front belt 1-row solid upgrades + topological canyon T-spur pruning
              └──► Selected Submission id-333234 (22,321 px · SHA-256 2eb5c9fc58c62c4d9acfe7219007cd8bc2edcdc05f75f8e1ebe6b39a2d42a5a0)
```

---

## 3. Hardware, Software, and Runtime Specifications

- **Python:** `3.10–3.12` (`numpy`, `scipy`, `rasterio`, `scikit-image`, `pandas`, `lightgbm`, `scikit-learn`, `geopandas`, `shapely`, `pyproj`, `numba`, `torch`).
- **Deterministic End-to-End Reproduction from Staged Features & OOF Maps (`reproduce_id333234.py`):**
  - Runs on **CPU only** (`16 GB` RAM minimum, `32 GB` recommended; zero GPU required).
  - Wall-clock runtime: **about 14–20 minutes** on CPU with single-threaded NumPy/SciPy/LightGBM settings (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONHASHSEED=0`). Measured runs: 13.7 minutes on a 4-core CPU and 19.7 minutes on an 8-core CPU.
- **Full Retraining from Raw Data (Optional):**
  - `1 m` 3DEP tile streaming (`scarp_1m.py`): ~4–6 hours on 1× T4/A100 GPU with CuPy (or ~24 CPU-hours across 8+ workers; resumable per tile).
  - `LidarSeg-20m` (`L4` 4 seeds + `Loff4` 4 seeds, 3,000 steps/fold): ~1.5 hours/seed on 1× A100 GPU (~4 hours/seed on T4).
  - `PU_Sharp-20m` (3 seeds, 16 channels, `base=32`, 3,500 steps/fold): ~2.0 hours/seed on 1× A100 GPU (~5 hours/seed on T4).
  - `FaultSeg-100m` (`PC27`, 1,500 steps/fold at 100 m): ~12 minutes/seed on 1× T4/A100 GPU.

---

## 4. Reproducing `id-333234` and Generating Predictions on New Data

0. **Download & Unpack the Staged Data & Model Checkpoints Bundle (`4.85 GiB`):**
   - Share link: <https://drive.google.com/file/d/1biXwFgcMZytSt-XYSLcjC5BpiXZy2VGZ/view?usp=drive_link>
   - Expected `doe-gems-prize-repro-data.zip` SHA-256: `fcf02027920d96d88dfb7d4c3d581036b302f63797d32ed0a578996454a46d72`
   ```bash
   pip install gdown
   gdown "https://drive.google.com/uc?id=1biXwFgcMZytSt-XYSLcjC5BpiXZy2VGZ" -O doe-gems-prize-repro-data.zip
   python -c "import hashlib; h=hashlib.sha256(); f=open('doe-gems-prize-repro-data.zip','rb'); [h.update(c) for c in iter(lambda: f.read(1048576), b'')]; print(h.hexdigest())"
   unzip doe-gems-prize-repro-data.zip
   ```

1. **Exact Reproduction of Selected Submission `id-333234`:**
   ```bash
   python reproduce_id333234.py \
       --data-dir ./data \
       --out ./outputs/submission_id333234_newonly.tif \
       --verify-determinism
   ```
   `reproduce_id333234.py` executes `gems_repro.assembly.verify.verify_submission_geotiff`, asserting `3730 x 3292` `float32`, `EPSG:32611`, `NaN` nodata, `deflate`, `{0.0, 1.0}` binary values, `0` pixels on known faults/outside area/flat basin floors/incised river trenches, exact pixel count **`22,321`**, uncompressed pixel SHA-256 **`04bc32d52c2c3af7208fcadd4f9afccf83469e785eb67144be9371505b121320`**, and file SHA-256 **`2eb5c9fc58c62c4d9acfe7219007cd8bc2edcdc05f75f8e1ebe6b39a2d42a5a0`**. The writer recompresses DEFLATE strips with zlib level 6 so that file hash does not depend on whether GDAL uses libdeflate. Assembly reads the staged proposal-layer GeoTIFFs in `data/proposals_and_labels/base_layers/` and the measured-subset masks in `measured_subsets/`. It does not read the intermediate `127`–`210` submission GeoTIFFs.

2. **Predicting on New Study Regions (`predict_new_region.py`):**
   ```bash
   python predict_new_region.py \
       --models-dir ./data/models \
       --known /path/to/new_existing_faults.tif \
       --geodawn /path/to/new_geodawn_features.tif \
       --elev20 /path/to/new_elev20_dm.npy \
       --scarp1m /path/to/new_scarp1m_3bands_100m.tif \
       --out ./outputs/new_region_predictions_newonly.tif
   ```
