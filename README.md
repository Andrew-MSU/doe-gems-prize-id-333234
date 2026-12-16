# DOE GEMS Prize (DrivenData #306) — Reproducible Pipeline for Submission `id-333234`

End-to-end deterministic code repository reproducing our selected submission **`id-333234`** (**`22,321` predicted fault pixels**, public score **`0.4138`**, ~14th on Phase 1 private evaluation) for the **DOE Geologic Enhanced Mapping System (GEMS) Prize**.

**DrivenData code link:** <https://github.com/Andrew-TraverseMT/doe-gems-prize-id-333234>

- **Target Grid:** `3730 x 3292` cells at `100 m` resolution (`EPSG:32611`), `float32` binary values in `{0.0, 1.0}`, `0.0` on known USGS/INGENIOUS faults and outside the study boundary, `NaN` nodata tag, `deflate` compression (zlib level 6).
- **Exact Output Check (`id-333234`):**
  - Pixels: **`22,321`**
  - Uncompressed pixel SHA-256 (row-major little-endian `float32`): **`04bc32d52c2c3af7208fcadd4f9afccf83469e785eb67144be9371505b121320`**
  - File SHA-256: **`2eb5c9fc58c62c4d9acfe7219007cd8bc2edcdc05f75f8e1ebe6b39a2d42a5a0`**
- **Deterministic assembly from staged inputs.** The map is rendered in Python from competition rasters, disclosed external vectors, terrain fields, out-of-fold neural arrays, strand tables, and the checksummed proposal-layer and measured-subset GeoTIFFs in the data bundle. Those layers live under `data/proposals_and_labels/base_layers/` (including `B1_0p3419_base.tif` and `known_fault_model_3run_mean_lines.tif`) and `data/proposals_and_labels/measured_subsets/`. Paths resolve from `--data-dir` or `$GEMS_DATA_DIR`. The package has no machine-specific absolute paths.

---

## Companion Documentation (Official Rules §3.2, §3.5, & §A.5.1)

- [`WINNING_MODEL_DOCUMENTATION.md`](./WINNING_MODEL_DOCUMENTATION.md): Full methodology, model architectures, DTI metric theory, hardware/runtime specifications, full GPU training instructions, and new-region inference guide (following DrivenData's Winning Model Documentation Template).
- [`EXTERNAL_DATA_DISCLOSURE.md`](./EXTERNAL_DATA_DISCLOSURE.md): Complete third-party dataset register with citations, URLs/DOIs, verbatim license terms, SHA-256 checksums, and exact role in training vs. inference.
- [`GENERATIVE_AI_DISCLOSURE.md`](./GENERATIVE_AI_DISCLOSURE.md): Full disclosure of generative AI usage in software engineering and historical blind strand-confirmation probes per Official Rules p. 9 §3.2.

---

## Repository Structure

```text
├── reproduce_id333234.py              # Single one-command deterministic reproduction & SHA-256 verification
├── predict_new_region.py              # Generalizes inference from saved PyTorch .pt weights to new study areas
├── stage_repro_bundle.py              # Assembles & SHA-256-indexes the companion ./data reproducibility bundle
├── requirements.txt                   # Python dependencies
├── pyproject.toml                     # Package metadata
├── gems_repro/                        # Portable, zero-hardcoded-path Python package
│   ├── config.py                      # Centralized DataPaths (--data-dir / $GEMS_DATA_DIR)
│   ├── io_utils.py                    # GeoTIFF reader/writer & SHA-256 helpers
│   ├── features/                      # Stage 1: External data download, vector rasterization, 1m/10m/20m lidar & geomorphic masks
│   ├── proposals/                     # Stage 2: Strand centerline, shift, and dash operators used by assembly
│   ├── models/                        # Stage 3: 4-fold 25.6-km block-CV U-Nets (FaultSeg-100m, LidarSeg-20m L4/Loff4, 16-ch PU_Sharp, ScarpNet-4m)
│   ├── calibration/                   # Stage 4: Lidar terrain/geometry trace filters, 5-fold LightGBM strand ranker, & scarp-toe placement chain
│   └── assembly/                      # Stage 5: Canyon T-spur pruning, multi-modal belt assembly, & DrivenData GeoTIFF verifier
└── tests/
    └── test_determinism_and_format.py # Automated unit & SHA-256 verification tests
```

---

## Quickstart: Reproducing Submission `id-333234` Byte-for-Byte

### 1. Environment Setup (Python 3.10–3.12, Linux / macOS / Windows)

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### 2. Download & Unpack the Reproducibility Data & Weights Bundle

Download **`doe-gems-prize-repro-data.zip`** (`4.85 GiB` / `5,206,564,391` bytes, `sha256: fcf02027920d96d88dfb7d4c3d581036b302f63797d32ed0a578996454a46d72`) from Google Drive:

- **Share link:** <https://drive.google.com/file/d/1biXwFgcMZytSt-XYSLcjC5BpiXZy2VGZ/view?usp=drive_link>

Or fetch directly from the command line (e.g., on a headless Linux server) using `gdown`, verify the SHA-256 checksum, and extract in the repository root—all archive entries are rooted under `data/` (or unpack anywhere and pass `--data-dir /path/to/data`). Every file inside is also listed with its exact byte size and SHA-256 checksum in `data/MANIFEST_SHA256.json`:

```bash
pip install gdown
gdown "https://drive.google.com/uc?id=1biXwFgcMZytSt-XYSLcjC5BpiXZy2VGZ" -O doe-gems-prize-repro-data.zip

# Same command on Linux, macOS, and Windows. Expects
# fcf02027920d96d88dfb7d4c3d581036b302f63797d32ed0a578996454a46d72
python -c "import hashlib; h=hashlib.sha256(); f=open('doe-gems-prize-repro-data.zip','rb'); [h.update(c) for c in iter(lambda: f.read(1048576), b'')]; print(h.hexdigest())"
unzip doe-gems-prize-repro-data.zip
```

`sha256sum` (Linux), `shasum -a 256` (macOS), and PowerShell `Get-FileHash -Algorithm SHA256` print the same digest when those tools are installed.

```text
data/
├── MANIFEST_SHA256.json
├── raw_competition/
│   ├── existing_faults.tif
│   ├── gems-geodawn-numerical-features.tif
│   └── tnm_items.json
├── raw_external/
│   ├── nbmg/nbmg_quaternary_faults_by_age_box_2026-12-01.geojson
│   ├── nbmg/YoungFaults.zip
│   ├── ds249/ds249_older_beyond1km_A2.gpkg
│   └── bridge/BRIDGE_GIS.zip
├── terrain_features/
│   ├── elev20_dm.npy
│   ├── lidar_cov_100m.npy
│   ├── break_10m.tif
│   ├── scarp1m_3bands_100m.tif
│   └── elev_mean_100m.npz
├── models/
│   ├── lidarseg_l4/                  # 4 seeds x 4 folds (.pt weights + mean_of_4_seeds_oof_logit_100m_max.npy)
│   ├── lidarseg_offflat/             # 4 seeds x 4 folds (.pt weights + offflat_mean_of_4_seeds_oof_logit_100m_max.npy)
│   ├── lidarseg_pu_sharp/            # pu_sharp_seed0..2 (.pt weights + oof_logit_100m_{max,mean}.npy)
│   ├── faultseg_100m/                # pc_all_27runs_oof_logit_tta.npy, ref_e12_oof_logit.npy
│   └── scarpnet_4m/                  # run01_100m_maxlogit.npy
└── proposals_and_labels/
    ├── pool_strands.json
    ├── v97a_tiers.csv
    ├── strand_scan_trace_coverage.csv
    ├── hand_like_calibrated.csv
    ├── v97a_blind_review.csv
    ├── segments_bundle.json
    ├── segment_cells.npz
    ├── base_layers/
    └── measured_subsets/
```

### 3. Run One-Command Deterministic Reproduction & Verification (~14–20 min on CPU)

```bash
python reproduce_id333234.py \
    --data-dir ./data \
    --out ./outputs/submission_id333234_newonly.tif
```

`reproduce_id333234.py` checks the grid, CRS, transform, dtype, `NaN` nodata, deflate compression, binary values, known-fault and study-area constraints, the **`22,321`** pixel count, the uncompressed pixel SHA-256, and the file SHA-256. Current rasterio wheels (1.5.x with GDAL 3.12) compress DEFLATE with libdeflate, whose bytes differ from the zlib level-6 strips in the published file even when every pixel matches. The writer recompresses those strips with zlib level 6, so the file hash stays `2eb5c9fc...` across those builds. The script sets `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. With those settings the command took **13.7 minutes** on a 4-core CPU and **19.7 minutes** on an 8-core CPU. Wall time follows single-core speed.

To run two independent passes from scratch and assert byte-for-byte determinism (`Pass 1 == Pass 2 == 2eb5c9fc...`):

```bash
python reproduce_id333234.py \
    --data-dir ./data \
    --out ./outputs/submission_id333234_newonly.tif \
    --verify-determinism
```

Run the automated test suite:

```bash
pytest -q
```

---

## Retraining All Features & Neural Models from Raw Data

Every derived terrain field and neural ensemble can also be regenerated from raw USGS 3DEP and competition inputs:

```bash
# Stage 1: Fetch public external vectors & 4 m USGS 3DEP overviews, then build 20 m, 10 m, & 1 m scarp grids
python -m gems_repro.features.fetch_external --data-dir ./data --fetch-lidar4m
python -m gems_repro.features.lidar_20m --data-dir ./data --workers 5
python -m gems_repro.features.break_10m --data-dir ./data --workers 4
python -m gems_repro.features.scarp_1m --data-dir ./data --work-dir ./work/scarp1m

# Stage 3a: Train & 8x-TTA-predict 100 m GeoDAWN + DEM 4-fold U-Net ensemble (PC27)
python -m gems_repro.models.faultseg_100m.train_and_predict --data-dir ./data --work-dir ./work/faultseg_100m

# Stage 3b: Train & 8x-TTA-predict 20 m Lidar 4-fold U-Net ensembles (L4 and off-flat Loff4)
python -m gems_repro.models.lidarseg_20m.train_and_predict --data-dir ./data --mode both

# Stage 3c: Train & 8x-TTA-predict 16-channel PU-Sharpened 20 m + 1 m + 100 m U-Net ensemble (seeds 0..2)
python -m gems_repro.models.lidarseg_pu_20m.train_and_predict_pu --data-dir ./data
```

---

## Generating Predictions on New Study Regions

To run inference on a new GeoDAWN-format region using the saved PyTorch `.pt` fold weights (`L4`, `Loff4`, and optional `PU_Sharp`):

```bash
python predict_new_region.py \
    --models-dir ./data/models \
    --known /path/to/new_existing_faults.tif \
    --geodawn /path/to/new_geodawn_features.tif \
    --elev20 /path/to/new_elev20_dm.npy \
    --scarp1m /path/to/new_scarp1m_3bands_100m.tif \
    --out ./outputs/new_region_predictions_newonly.tif
```
