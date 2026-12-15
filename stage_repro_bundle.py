#!/usr/bin/env python3
"""Stage and SHA-256-index a self-contained `data/` bundle for organizer reproducibility.

Extracts compact representations of large multi-band feature files where appropriate:
  - Extracts the 3 used 1 m lidar scarp channels (`scarp_h_p99`, `brk_b8_p99`, `coherence`) from the 6.4 GB
    94-band `scarp1m_100m_features.tif` into `scarp1m_3bands_100m.tif` (~45 MB deflated, identical float32 values).
  - Extracts `elev_mean_100m.npz` (~18 MB compressed, identical float32 values) from `demlidar_100m_features.tif`.
  - Copies all required competition rasters, external vectors, terrain arrays, OOF `.npy` predictions,
    proposal tables/layers, and optionally all PyTorch `.pt` fold weights (`--include-pt-weights`).
  - Writes `data/MANIFEST_SHA256.json` recording sizes and SHA-256 checksums of every staged file.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import rasterio

from gems_repro.config import DataPaths
from gems_repro.io_utils import sha256_file


def copy_file(src: Path, dst: Path) -> None:
    assert src.exists(), f"Missing source file: {src}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    shutil.copy2(src, dst)


def extract_scarp1m_3bands(src_94band_tif: Path, dst_3band_tif: Path) -> None:
    if dst_3band_tif.exists():
        return
    dst_3band_tif.parent.mkdir(parents=True, exist_ok=True)
    want = ("scarp_h_p99", "brk_b8_p99", "coherence")
    with rasterio.open(src_94band_tif) as s:
        desc = list(s.descriptions)
        prof = s.profile.copy()
        bands = [s.read(desc.index(nm) + 1) for nm in want]
    prof.pop("BIGTIFF", None)
    prof.update(driver="GTiff", count=3, dtype="float32", compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256)
    tmp = dst_3band_tif.with_suffix(".tif.tmp")
    with rasterio.open(tmp, "w", **prof) as d:
        for i, (nm, arr) in enumerate(zip(want, bands), 1):
            d.write(arr.astype("float32"), i)
            d.set_band_description(i, nm)
    shutil.move(str(tmp), str(dst_3band_tif))


def extract_elev_mean_100m(src_dem_tif: Path, dst_npz: Path) -> None:
    if dst_npz.exists():
        return
    dst_npz.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(src_dem_tif) as s:
        z = s.read(list(s.descriptions).index("elev_mean") + 1).astype(np.float32)
    np.savez_compressed(dst_npz, elev_mean=z)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-repo", required=True, help="Source working repository root")
    ap.add_argument("--drive-gems", required=True, help="Source DOE-GEMS-Prize archive root")
    ap.add_argument("--drive-argon", required=True, help="Source GEMS-Argon archive root")
    ap.add_argument("--d-root", required=True, help="Source auxiliary model/elevation scratch drive root")
    ap.add_argument("--out-data-dir", default="./data", help="Destination clean data directory")
    ap.add_argument("--include-pt-weights", action="store_true", help="Also copy all PyTorch model_fold*.pt checkpoints (~1.8 GB)")
    args = ap.parse_args()

    wrepo = Path(args.work_repo)
    dgems = Path(args.drive_gems)
    dargon = Path(args.drive_argon)
    droot = Path(args.d_root)
    paths = DataPaths.from_root(args.out_data_dir)

    print(f"Staging clean reproducibility bundle into {paths.root}...")

    # 1. Competition rasters
    copy_file(dgems / "01-raw-drivendata/existing_faults.tif", paths.existing_faults_tif)
    copy_file(dgems / "01-raw-drivendata/gems-geodawn-numerical-features.tif", paths.geodawn_features_tif)
    if (dgems / "01-raw-drivendata/tnm_items.json").exists():
        copy_file(dgems / "01-raw-drivendata/tnm_items.json", paths.tnm_items_json)

    # 2. Raw external vectors
    copy_file(wrepo / "data/external/nbmg/raw/nbmg_quaternary_faults_by_age_box_2026-12-01.geojson", paths.nbmg_quaternary_geojson)
    copy_file(dgems / "02-derived/geomaps/review/ds249_older_beyond1km_A2.gpkg", paths.ds249_older_gpkg)
    copy_file(wrepo / "data/external/nbmg/raw/YoungFaults.zip", paths.nbmg_young_faults_zip)
    copy_file(wrepo / "data/external/bridge/raw/BRIDGE_GIS.zip", paths.bridge_gis_zip)

    # 3. Multi-scale terrain arrays
    print("  Staging terrain arrays (extracting compact 3-band scarp1m & elev_mean_100m)...", flush=True)
    copy_file(droot / "gems_lidarseg/to_drive/data/elev20_dm.npy", paths.elev20_dm_npy)
    copy_file(wrepo / "data/snap/lidar_cov_100m.npy", paths.lidar_cov_100m_npy)
    copy_file(wrepo / "data/lidar_fields/break_10m.tif", paths.break_10m_tif)
    extract_scarp1m_3bands(dgems / "specialists/scarp1m/scarp1m_100m_features.tif", paths.terrain_dir / "scarp1m_3bands_100m.tif")
    extract_elev_mean_100m(droot / "gems_faultseg/demlidar_100m_features.tif", paths.elev_mean_100m_npz)

    # 4. Out-of-fold neural predictions (+ optional .pt fold weights)
    print("  Staging neural OOF prediction arrays...", flush=True)
    copy_file(droot / "gems_lidarseg/ens/mean_of_4_seeds_oof_logit_100m_max.npy", paths.oof_l4_max_npy)
    copy_file(droot / "gems_lidarseg/ens/offflat_mean_of_4_seeds_oof_logit_100m_max.npy", paths.oof_off4_max_npy)
    copy_file(droot / "gems_faultseg/ens_pc/pc_all_27runs_oof_logit_tta.npy", paths.oof_pc27_npy)
    copy_file(dgems / "faultseg/pc_runs/ref_e12/oof_logit.npy", paths.oof_ref_e12_npy)
    copy_file(droot / "gems_scarpnet/run01_100m_maxlogit.npy", paths.oof_scarpnet_npy)

    for i, dst_sdir in enumerate(paths.pu_seed_dirs()):
        src_sdir = dgems / f"lidarseg/runs/pu_sharp_seed{i}"
        copy_file(src_sdir / "oof_logit_100m_max.npy", dst_sdir / "oof_logit_100m_max.npy")
        copy_file(src_sdir / "oof_logit_100m_mean.npy", dst_sdir / "oof_logit_100m_mean.npy")
        if args.include_pt_weights:
            for f in range(4):
                copy_file(src_sdir / f"model_fold{f}.pt", dst_sdir / f"model_fold{f}.pt")

    if args.include_pt_weights:
        print("  Staging L4 and Loff4 PyTorch .pt checkpoints...", flush=True)
        for r in ("gpu01", "gpu01_seed1", "gpu01_seed2", "gpu01_seed3"):
            for f in range(4):
                copy_file(dgems / f"lidarseg/runs/{r}/model_fold{f}.pt", paths.models_dir / "lidarseg_l4" / r / f"model_fold{f}.pt")
        for r in ("offflat_seed0", "offflat_seed1", "offflat_seed2", "offflat_seed3"):
            for f in range(4):
                copy_file(dgems / f"lidarseg/runs/{r}/model_fold{f}.pt", paths.models_dir / "lidarseg_offflat" / r / f"model_fold{f}.pt")

    # 5. Candidate strand proposals, saved training labels, & 13 scored subset masks
    print("  Staging candidate proposal tables, base layers, & 13 measured subset masks...", flush=True)
    copy_file(wrepo / "data/snap/pool_strands.json", paths.pool_strands_json)
    copy_file(wrepo / "data/snap/v97a_tiers.csv", paths.v97a_tiers_csv)
    copy_file(wrepo / "data/snap/strand_scan_trace_coverage.csv", paths.scan_trace_cov_csv)
    copy_file(wrepo / "data/snap/hand_like_calibrated.csv", paths.hand_like_csv)
    copy_file(wrepo / "data/snap/v97a_blind_review.csv", paths.blind_review_csv)
    copy_file(wrepo / "data/review/snapshot_139_2026-11-23_1349/segments_bundle.json", paths.segments_bundle_json)
    copy_file(wrepo / "data/review/snapshot_139_2026-11-23_1349/segment_cells.npz", paths.segment_cells_npz)

    base_map = {
        "B1_0p3419_base.tif": wrepo / "data/probes/map_strong_scs_rest_dashed_plus_model_and_lidar_proposed_dashed_1in3_newonly.tif",
        "tiered_agree_solid_rest_dashed.tif": wrepo / "data/upload_queue/2026-11-16_ready_files/map_tiered_agree_solid_rest_dashed_newonly.tif",
        "tiered_plus_crest_and_scan_dashes_1in3.tif": wrepo / "data/probes/map_tiered_plus_crest_and_scan_trace_lines_dashed_1in3_newonly.tif",
        "filtered_surface_crest_lines.tif": wrepo / "data/upload_queue/2026-11-12_filtered_surface_lines/probe_filtered_surface_crest_lines_newonly.tif",
        "scan_trace_conf_100m.tif": wrepo / "data/labels/scan_trace_andrew_laskowski_2026-11-120420_conf_100m.tif",
        "known_fault_model_3run_mean_lines.tif": wrepo / "data/upload_queue/2026-11-17_model_lines/probe_known_fault_model_3run_mean_lines_newonly.tif",
        "v97a_plus_humanstyle_v1_far.tif": wrepo / "data/probes/probe_v97a_plus_humanstyle_v1_far_newonly.tif",
        "best_plus_known_fault_model_lines.tif": wrepo / "data/probes/map_best_plus_known_fault_model_lines_newonly.tif",
        "best_plus_pool_lidar_proposed_ge_005.tif": wrepo / "data/probes/part_best_plus_pool_lidar_proposed_ge_005.tif",
        "best_plus_crest_lines.tif": wrepo / "data/upload_queue/2026-11-12_scan_traces/map_best_plus_crest_lines_newonly.tif",
        "best_plus_scan_traces_conf23.tif": wrepo / "data/upload_queue/2026-11-12_scan_traces/map_best_plus_scan_traces_conf23_newonly.tif",
    }
    for dst_nm, src_p in base_map.items():
        copy_file(src_p, paths.base_layers_dir / dst_nm)

    measured_map = {
        "01_all_v97a.tif": dargon / "submissions/u4d_argon_v97a_boundary_uapex_intrabasin_newonly.tif",
        "02_strong.tif": wrepo / "data/probes/probe_v97a_strands_agreeing_with_humanstyle_v1_newonly.tif",
        "03_hand_like_top.tif": wrepo / "data/probes/probe_strong_tier_top_half_by_hand_like_score_newonly.tif",
        "04_model.tif": wrepo / "data/probes/probe_v97a_strands_with_model_line_beside_newonly.tif",
        "05_nov.tif": wrepo / "data/probes/probe_v97a_strands_traced_in_november_newonly.tif",
        "06_main_survey.tif": wrepo / "data/probes/probe_v97a_main_lidar_survey_only_newonly.tif",
        "07_accepted.tif": wrepo / "data/upload_queue/2026-11-11/probe_expert_accepted_as_drawn_newonly.tif",
        "08_strong_and_nov.tif": wrepo / "data/probes/probe_v97a_strong_tier_strands_traced_in_november_newonly.tif",
        "09_four_or_five.tif": wrepo / "data/probes/probe_v97a_strands_with_four_or_five_confirmations_newonly.tif",
        "10_review_confirmed_low.tif": wrepo / "data/probes/probe_v97a_strands_confirmed_by_blind_lidar_review_with_at_most_two_confirmations_newonly.tif",
        "11_reader_blind_line.tif": wrepo / "data/probes/probe_v97a_strands_with_reader_blind_line_and_at_most_two_confirmations_newonly.tif",
        "12_range_interior.tif": wrepo / "data/probes/probe_v97a_strands_in_range_interiors_newonly.tif",
        "13_lidar_line.tif": wrepo / "data/probes/probe_v97a_strands_with_lidar_scale_model_line_beside_newonly.tif",
    }
    for dst_nm, src_p in measured_map.items():
        copy_file(src_p, paths.measured_subsets_dir / dst_nm)

    # Write complete SHA-256 manifest
    manifest_files = []
    total_bytes = 0
    for fp in sorted(paths.root.rglob("*")):
        if fp.is_file() and fp.name != "MANIFEST_SHA256.json":
            sz = fp.stat().st_size
            total_bytes += sz
            manifest_files.append({
                "relpath": fp.relative_to(paths.root).as_posix(),
                "bytes": sz,
                "sha256": sha256_file(fp),
            })
    manifest = {
        "total_files": len(manifest_files),
        "total_gb": round(total_bytes / 1e9, 3),
        "files": manifest_files,
    }
    (paths.root / "MANIFEST_SHA256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Staged {len(manifest_files)} files ({total_bytes / 1e9:.2f} GB) into {paths.root}")


if __name__ == "__main__":
    main()
