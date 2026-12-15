"""Centralized, portable path configuration for the DOE GEMS Prize pipeline.

All paths resolve relative to a single configurable `--data-dir` (or the `GEMS_DATA_DIR`
environment variable, defaulting to `./data` inside the repository). Zero machine-specific
or OS-specific paths are hardcoded anywhere in the codebase.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataPaths:
    root: Path

    @classmethod
    def from_root(cls, data_dir: str | os.PathLike | None = None) -> "DataPaths":
        raw = data_dir or os.environ.get("GEMS_DATA_DIR") or (Path(__file__).resolve().parent.parent / "data")
        return cls(root=Path(raw).resolve())

    # 1. Competition-provided data (DrivenData GEMS Prize)
    @property
    def raw_comp_dir(self) -> Path:
        return self.root / "raw_competition"

    @property
    def existing_faults_tif(self) -> Path:
        return self.raw_comp_dir / "existing_faults.tif"

    @property
    def geodawn_features_tif(self) -> Path:
        return self.raw_comp_dir / "gems-geodawn-numerical-features.tif"

    @property
    def tnm_items_json(self) -> Path:
        return self.raw_comp_dir / "tnm_items.json"

    # 2. Disclosed external public geological & elevation datasets
    @property
    def raw_ext_dir(self) -> Path:
        return self.root / "raw_external"

    @property
    def nbmg_quaternary_geojson(self) -> Path:
        return self.raw_ext_dir / "nbmg" / "nbmg_quaternary_faults_by_age_box_2026-12-01.geojson"

    @property
    def nbmg_young_faults_zip(self) -> Path:
        return self.raw_ext_dir / "nbmg" / "YoungFaults.zip"

    @property
    def ds249_older_gpkg(self) -> Path:
        return self.raw_ext_dir / "ds249" / "ds249_older_beyond1km_A2.gpkg"

    @property
    def bridge_gis_zip(self) -> Path:
        return self.raw_ext_dir / "bridge" / "BRIDGE_GIS.zip"

    # 3. Multi-scale USGS 3DEP Lidar terrain arrays
    @property
    def terrain_dir(self) -> Path:
        return self.root / "terrain_features"

    @property
    def lidar4m_tiles_dir(self) -> Path:
        return self.terrain_dir / "lidar4m"

    @property
    def elev20_dm_npy(self) -> Path:
        return self.terrain_dir / "elev20_dm.npy"

    @property
    def lidar_cov_100m_npy(self) -> Path:
        return self.terrain_dir / "lidar_cov_100m.npy"

    @property
    def break_10m_tif(self) -> Path:
        return self.terrain_dir / "break_10m.tif"

    @property
    def scarp1m_tif(self) -> Path:
        """Accepts either the compact 3-band GeoTIFF (`scarp1m_3bands_100m.tif`) or full 94-band `scarp1m_100m_features.tif`."""
        compact = self.terrain_dir / "scarp1m_3bands_100m.tif"
        full = self.terrain_dir / "scarp1m_100m_features.tif"
        return compact if compact.exists() or not full.exists() else full

    @property
    def elev_mean_100m_npz(self) -> Path:
        return self.terrain_dir / "elev_mean_100m.npz"

    @property
    def demlidar_100m_tif(self) -> Path:
        return self.terrain_dir / "demlidar_100m_features.tif"

    # 4. Trained neural model checkpoints (.pt) & 4-fold 25.6-km block-CV OOF predictions (.npy)
    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def oof_l4_max_npy(self) -> Path:
        return self.models_dir / "lidarseg_l4" / "mean_of_4_seeds_oof_logit_100m_max.npy"

    @property
    def oof_off4_max_npy(self) -> Path:
        return self.models_dir / "lidarseg_offflat" / "offflat_mean_of_4_seeds_oof_logit_100m_max.npy"

    @property
    def pu_sharp_dir(self) -> Path:
        return self.models_dir / "lidarseg_pu_sharp"

    def pu_seed_dirs(self) -> tuple[Path, Path, Path]:
        return (
            self.pu_sharp_dir / "pu_sharp_seed0",
            self.pu_sharp_dir / "pu_sharp_seed1",
            self.pu_sharp_dir / "pu_sharp_seed2",
        )

    @property
    def oof_pc27_npy(self) -> Path:
        return self.models_dir / "faultseg_100m" / "pc_all_27runs_oof_logit_tta.npy"

    @property
    def oof_ours3_npy(self) -> Path:
        return self.models_dir / "faultseg_100m" / "ours3_oof_logit_tta.npy"

    @property
    def oof_ref_e12_npy(self) -> Path:
        return self.models_dir / "faultseg_100m" / "ref_e12_oof_logit.npy"

    @property
    def oof_scarpnet_npy(self) -> Path:
        return self.models_dir / "scarpnet_4m" / "run01_100m_maxlogit.npy"

    # 5. Candidate strand proposals, saved training labels (Forum #11543), & 13 scored subset masks
    @property
    def proposals_dir(self) -> Path:
        return self.root / "proposals_and_labels"

    @property
    def pool_strands_json(self) -> Path:
        return self.proposals_dir / "pool_strands.json"

    @property
    def v97a_tiers_csv(self) -> Path:
        return self.proposals_dir / "v97a_tiers.csv"

    @property
    def scan_trace_cov_csv(self) -> Path:
        return self.proposals_dir / "strand_scan_trace_coverage.csv"

    @property
    def hand_like_csv(self) -> Path:
        return self.proposals_dir / "hand_like_calibrated.csv"

    @property
    def blind_review_csv(self) -> Path:
        return self.proposals_dir / "v97a_blind_review.csv"

    @property
    def segments_bundle_json(self) -> Path:
        return self.proposals_dir / "segments_bundle.json"

    @property
    def segment_cells_npz(self) -> Path:
        return self.proposals_dir / "segment_cells.npz"

    @property
    def base_layers_dir(self) -> Path:
        return self.proposals_dir / "base_layers"

    @property
    def measured_subsets_dir(self) -> Path:
        return self.proposals_dir / "measured_subsets"
