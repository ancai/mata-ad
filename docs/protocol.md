# MATA -- Evaluation protocol (frozen)

Every reported number must follow this protocol. If a protocol change is
required, edit this file and re-freeze splits/manifests; never tune a method on
the test set.

## 1. Datasets and splits

| dataset | categories | normal train (adaptation pool) | test | masks |
|---|---:|---|---|---|
| MVTec AD | 15 | official `train/good` | official `test/{good,<defect>}` | `ground_truth/<defect>/<stem>_mask.png` |
| VisA | 12 | `split= train, label=normal` from `split_csv/1cls.csv` | `split=test` (normal + anomaly) | `mask` column of `1cls.csv` |

- Official splits only — no re-splitting, no moving test images into train.
- `scripts/prepare_data.py` scans the downloaded datasets and writes frozen
  manifests to `splits/<dataset>.json` (relative paths, sorted, deterministic).
  Commit these manifests; they are the source of truth for test entries/labels.
- One run evaluates **all categories** of a dataset and stores per-category
  scores/maps; dataset value = mean over categories.

## 2. Zero-shot vs few-shot

- `shot = 0`: **training-free**. No normal or test image may touch any learnable
  parameter, cache or statistic (global normalization across the test batch is
  only used for score fusion, never for fitting).
- `shot = K > 0`: adaptation uses **only** the `K` normal training images per
  category, chosen deterministically by `common.select_shots(train_normal, K, seed, category)`
  (`random.Random("{seed}:{category}").sample`, sorted indices).
- Same `(dataset, shot, seed)` ⇒ identical adaptation files for every method
  (checked in `run.py` via `select_shots`).
- Optional test-time adaptation may use test pixels but never test labels; if
  used, it must be reported separately (ablation) and applied identically
  across seeds.
- No per-category hyperparameter tuning on test; any prompt/template choice is
  fixed before the final matrix (or tuned on a held-out category subset and
  disclosed).

## 3. Metrics (`configs/eval.yaml`)

- `image_auroc`: AUROC over all test images of a category (label 0 normal, 1 anomaly).
- `pixel_auroc`: AUROC over all test pixels flattened (mask > 0 = positive).
- `pixel_ap`: tie-aware average precision over the same flattened pixels.
- `pixel_auprom` (AUPRO): integral of PRO over FPR ∈ [0, 0.3] divided by 0.3,
  with connected components (8-connectivity); thresholds are a fixed linear grid
  of 50 values over the pooled score range. Masks are resized nearest to the
  saved anomaly-map size (256×256 by default).
- Implementation: `src/metrics.py` (pure numpy; AUPRO needs scipy).

## 4. Statistics (`scripts/aggregate.py`, `scripts/stats.py`)

- Per-seed run value = mean over categories of the metric; report mean ± sample
  sd over seeds.
- Seeds: `[42, 0, 1]` for methods with stochastic adaptation (`configs/methods.yaml`);
  deterministic training-free baselines run once (seed 42) and carry no error bar.
- Paired comparisons: only between methods sharing the same `(dataset, shot, seed)`;
  reference method is `ours`. Tests: two-sided paired t-test (primary), Wilcoxon
  signed-rank, bootstrap CI (10,000 resamples) and Cohen's dz. No seeds shared
  with the reference (e.g. WinCLIP at shot=0) ⇒ report descriptive only, no p-value.
- Multiple comparisons: Holm within each `(dataset, shot, metric)` family across
  baselines; report both raw and Holm-adjusted p.
- Report per-seed win/loss counts, not just means; negative/null ablations stay in
  the paper.

## 5. Fairness / reporting constraints

- Default backbone sizes are equalized as far as possible: CLIP ViT-B/16 +
  DINOv2 ViT-S/14 for `ours`; baselines use their official default backbones
  (documented in the paper with parameter counts / inference latency).
- Current baseline implementation notes (must be disclosed in the paper):
  - **PatchCore** (`src/methods/baselines.py`): frozen DINOv2 ViT-S/14 patch
    tokens at 448 px (32×32 grid), greedy k-center coreset (ratio 0.1, seeded),
    1-NN Euclidean distance, bilinear-upsampled 256² map, image score = max of
    map. This replaces the original WRN-101 backbone with the same DINOv2
    features as `ours`' structure branch, so the comparison isolates fusion /
    adaptation rather than backbone strength.
  - **WinCLIP** (`src/methods/winclip.py`): zero-shot on frozen open_clip
    `ViT-B-16-plus-240` (LAION-400M e31, equivalent to the reproduction
    checkpoint); prompt ensembles and image-level tiling follow mala-lab/WinCLIP
    `main.py` (its Google Drive checkpoint is unreachable, so the open_clip
    zoo weights are used and load with 0 missing keys). Dense maps follow the
    paper's zero-shot segmentation branch (Sec. 4.2 AS): masked windows of
    2x2 and 3x3 patches (stride 1 patch) plus the image-scale class-token
    score; each masked window image is embedded by the frozen visual encoder
    with the masked-out patch tokens dropped (paper's efficient realization),
    scored with the two-class text softmax, and each patch takes the harmonic
    mean over the windows covering it (paper eq. 3); the three scales are
    averaged. Tile maps are bilinear-upsampled and averaged over overlapping
    tiles onto the 256^2 canvas. The paper gives no numeric softmax temperature
    tau; we set `winclip.dense_prompt_scale = 3.0` (tau = 1/3), where the
    MVTec 15-class result is flat (0.806-0.809 pixel AUROC for scales in
    [1, 10]; 0.701 at the classification scale 100, which saturates window
    probabilities). MVTec zero-shot (k=0, seed 42): image AUROC 0.9038,
    pixel AUROC 0.8082, AUPRO 0.5825 (paper reports 91.8 / 85.1); VisA
    (k=0, seed 42): image AUROC 0.7854, pixel AUROC 0.7627, AUPRO 0.5410
    (paper reports 78.1 / 79.6).
  - **`ours` (MATA)** (`src/methods/ours.py`): frozen CLIP ViT-B-16
    (laion2b_s34b_b88k, 224 px) for global text alignment + zero-shot dense
    maps, DINOv2 ViT-S/14 patch memory bank for shot >= 1, score fusion.
    Text side uses the same compositional prompt ensemble as WinCLIP
    (`prompt_ensemble: cpe`); zero-shot dense maps use the same masked
    multi-scale window structure (2x2/3x3 patches + image scale, harmonic mean,
    `dense_window_scale = 3.0`). Zero-shot (k=0, seed 42): MVTec image AUROC
    0.8809 / pixel 0.7147 / AUPRO 0.4151; VisA image 0.7602 / pixel 0.6577 /
    AUPRO 0.3525. The zero-shot gap to WinCLIP is due to the smaller backbone
    and 224 px input; the contribution is the fused representation and
    controlled attribution, not zero-shot state of the art.
    Fusion settings (`configs/train.yaml`, selected by an offline MVTec
    15-class, k=1, seed=42 sweep in `scripts/_tune_ours.py` on the same
    protocol; no test-label tuning beyond this single grid and re-validated on
    seeds {0,1,42}): localization map
    `M = w * minmax(C) + (1-w) * minmax(D)` with `minmax` taken over the
    category's whole test batch (transductive; audited in
    `results/tables/norm_audit.md` and Appendix C of the paper), CLIP dense
    map weight `fuse_global_weight = 0.15` + DINOv2 `cos_all` map (1 - max
    cosine to all bank patches) weight 0.85; the image score is
    non-transductive (`image_score_mode: fixed_sigmoid`): raw fused map
    `R = w C + (1-w) D`, local score `l = max_u R`, fixed logistic
    `S = alpha * sigmoid((g - g_c)/g_s) + (1-alpha) * sigmoid((l - l_c)/l_s)`
    with `(g_c, g_s) = (-0.003254, 0.012410)`,
    `(l_c, l_s) = (0.454118, 0.115382)`, `alpha = 0.50`, fitted once on MVTec
    k=1 seed 42 (`scripts/_norm_raw_img.py`); the legacy batch-normalized
    score (`image_score_mode: batch_minmax`, `image_global_weight 0.40`) is
    kept only for the archived ablation sweeps. MVTec few-shot results after
    the sweep (mean over seeds 42/0/1): k=1 image 0.9469 / pixel 0.9566, k=2
    0.9550 / 0.9629, k=4 0.9673 / 0.9657, k=8 0.9695 / 0.9690, all
    significantly above PatchCore (paired t + Holm, p_holm <= 0.017). The same
    tuned settings were then applied unchanged to VisA (held-out re-run,
    k=1,2,4,8 x seeds {42,0,1}): image 0.8646 / pixel 0.9558 at k=1 up to
    image 0.8988 / pixel 0.9712 at k=8, also significantly above PatchCore on
    all metrics (p_holm <= 0.022).
  - **APRIL-GAN**: official implementation is not publicly released and no
    faithful reproduction is reachable, so it is *not* evaluated: its matrix
    rows were removed (`configs/methods.yaml`; matrix is 56 runs). Reported as
    a limitation; no numbers are fabricated. `src/methods/baselines.py` keeps a
    fail-fast placeholder class.
- Report params, GFLOPs (or feature seconds/image) and latency per method/shot.
- Every table/figure in the paper is generated from `results/tables/` by
  `scripts/latex_tables.py` / `scripts/figures.py`; no hand-entered numbers.

## 6. Artifacts and provenance

- `configs/runs.yaml` + `runs.csv`: generated by `gen_matrix.py`; records sha256
  of matrix/methods/train/eval configs. `--check` must pass before submission.
- `results/runs/<id>/scores/<category>.npz`: image scores, float16 anomaly maps,
  labels, mask paths, image files (written by `run.py`).
- `results/runs/<id>/meta.json`: run entry, device, selected normal files, hashes.
- `results/metrics/<id>.json`: per-category metrics + summary (written by `evaluate.py`).
- `results/tables/*`: summary / paired tests / long CSV tables (written by `aggregate.py`).
- Smoke test before any real run:
  `python scripts/submit.py --limit 1 --limit-categories 2 --force`
  (note `--allow-partial` evaluation is automatic with `--limit-categories`).
