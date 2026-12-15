# Generative AI Disclosure (`id-333234`)

Prepared in compliance with **DOE GEMS Prize Official Rules p. 9, Section 3.2**:
> *"Using generative AI technology in the development of your prize submission is allowed. However, you must indicate in the narrative (not included in the word count) the extent to which, if any, you used generative AI technology and how you used it."*

## 1. Software Engineering, Analysis, and Documentation

Generative AI coding assistants (Anthropic Claude Code, Google Gemini, and GitHub Copilot in VS Code) were used throughout development (September–December 2026) under the direction of team captain Andrew Laskowski to:
- Write, refactor, debug, and verify Python data-processing, PyTorch U-Net / LightGBM training, topological skeletonization, and GeoTIFF validation scripts;
- Build interactive local Leaflet/lidar visual inspection tools so team geologists could audit model predictions against 4 m lidar hillshades and diagnose landform false positives (incised fan washes, river gorges, volcanic mesa contour rims, and canyon T-junction spurs), which were subsequently translated into deterministic mathematical filters in `gems_repro/calibration/` and `gems_repro/assembly/`;
- Draft documentation and reproducibility verification suites.

## 2. Historical Blind Lidar Panel Classification Used in 13-Subset Calibration

No pixel or fault line in selected submission **`id-333234`** was proposed or drawn by a generative AI model:
- An exploratory experiment on November 20–23, 2026 tested whether a multimodal LLM (`claude-sonnet-5-5`) could propose new fault lineaments on blind `4 m` lidar hillshade/slope panels; geologist inspection found 59 of 60 proposed lines to be non-fault ridge crests or drainages, and all LLM-proposed lineaments were permanently withdrawn and never uploaded.
- During that same November 20, 2026 blind panel pass (`data/proposals_and_labels/v97a_blind_review.csv`), each existing candidate strand of the code-generated `v9.7a` base pool with lidar coverage (`1,106` of `1,214` strands) was shown on randomly rotated/mirrored `4 m` lidar hillshade and slope panels to `claude-sonnet-5-5` to produce a discrete confirmation flag. Two strand-subset probes derived from those saved classifications (`10_review_confirmed_low.tif`, `id-330690`, public score `0.0842`; and `11_reader_blind_line.tif`, `id-331019`, public score `0.0496`) are two of the 13 leaderboard-scored thin-strand subsets in `gems_repro/calibration/strand_tables.py` (`MEASURED_SUBSETS`) used to fit the logistic strand-rate curve. The saved classifications and subset masks are frozen in `data/proposals_and_labels/`, making the calibration step 100% deterministic and reproducible without any LLM API call.
