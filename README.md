# Saffron Authentication Detector

A research prototype for distinguishing real and adulterated saffron samples
from images. The project explores a ConvNeXt-Tiny image encoder, grid
graph-attention features, hybrid attention fusion (HAFM), and weighted
test-time-view decoding. It also includes colour and capture-metadata
baselines, dataset auditing tools, and a Streamlit research interface.

> **Research use only.** Model predictions are not laboratory authentication,
> food-safety advice, or regulatory certification. Read the
> [model card](docs/MODEL_CARD.md) before interpreting results.

## Contents

- [Project status and evaluation cautions](#project-status-and-evaluation-cautions)
- [Saffron-DB as external real images](#saffron-db-as-external-real-images)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Requirements and setup](#requirements-and-setup)
- [Prepare a dataset](#prepare-a-dataset)
- [Train and evaluate](#train-and-evaluate)
- [Run the research app](#run-the-research-app)
- [Tests](#tests)
- [Documentation](#documentation)

## Project status and evaluation cautions

The supplied image split is not a valid independent evaluation: multiple
photos depict the same physical sample, samples overlap the original training
and test folders, and exact duplicates exist under different sample IDs.
`scripts/prepare_dataset.py` rebuilds the split around physical-sample groups
and duplicate-linked images. Do not report metrics from the original split.

Image and capture properties—including camera, flash, ISO, exposure, image
size, colour, and editing—can correlate with the labels. Shortcut baselines
and group-aware evaluation are included to expose these confounds; good scores
alone do not demonstrate that the model learned saffron-specific features.

No deep-model performance claim should be made unless a complete run passes
the provenance checks in `scripts/build_report.py`. Smoke tests, incomplete
folds, and interrupted runs are not evaluation results. See the
[model card](docs/MODEL_CARD.md) for the current evidence status.

## Saffron-DB as external real images

[Saffron-DB](https://data.mendeley.com/datasets/hm6jfgvwsm/3) (Mendeley Data,
version 3, CC BY 4.0) contains genuine saffron only: 318 original images from
Meknes, Azilal, and Taliouine. Please cite it as its dataset page asks. Its
images are not stored in this repository.

The experiment `cv_sdb_trainonly_v1` changes one thing against the earlier
run `cv_imagenet_v1`:

- 254 Saffron-DB originals (251 groups) are added to the training side of every
  fold as real images, with `fold = -1`.
- The project's 311 images and their pinned folds are unchanged, so validation
  and test folds contain project images only.
- 64 other Saffron-DB originals (56 groups) are never trained on. They are
  scored separately to measure the false-alarm rate, meaning the share of
  genuine saffron called fake at each fold's validation-tuned threshold.

Results are the mean ± population standard deviation (ddof=0) over 5 folds, for one seed (42):

| Measure | `cv_imagenet_v1` | `cv_sdb_trainonly_v1` | `cv_sdb_loro_taliouine_v1` |
| --- | --- | --- | --- |
| Proposed model, sample AUC | 1.0 ± 0.0 | 1.0 ± 0.0 | 1.0 ± 0.0 |
| Proposed model, sample fake recall | 1.0 ± 0.0 | 0.967 ± 0.067 | 1.0 ± 0.0 |
| Proposed model, sample specificity | 1.0 ± 0.0 | 1.0 ± 0.0 | 1.0 ± 0.0 |
| Colour baseline, sample AUC | 0.909 ± 0.056 | 0.927 ± 0.066 | 0.932 ± 0.067 |
| False-alarm rate on held-out Saffron-DB, samples | 0.089 ± 0.132 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| False-alarm rate on held-out Saffron-DB, images | 0.225 ± 0.300 | 0.0 ± 0.0 | 0.0 ± 0.0 |

The held-out Saffron-DB set is 64 images (56 groups) from all three regions for
the first two runs, and all 104 Taliouine images (93 groups) for
`cv_sdb_loro_taliouine_v1`.

**These numbers do not show that the model generalizes.** The AUC of 1.0 remains
confounded with capture conditions. The held-out Saffron-DB images share their
cameras, sessions, and background with the Saffron-DB training images, and
their fake scores are saturated near zero, so the model has most likely learned
to recognize the Saffron-DB image style as real. Saffron-DB can also be
separated from the project's real images by colour alone. Details and the audit
are in [`docs/experiments.md`](docs/experiments.md).

The stricter leave-one-region-out test, `cv_sdb_loro_taliouine_v1`, holds out
all 104 Taliouine images, whose camera and session never appear in training;
Meknes and Azilal images are still added to training. No Taliouine image was
called fake in any fold, by the proposed model or its cnn, gnn and hafm
single views, at image or sample level. The model's
fake scores on these images are saturated near zero, as in the earlier run.
**This does not show that the model recognizes authentic saffron.** Saffron-DB
contains no fake images, all its regions share a similar photographic style,
and the colour baseline alone still separates the project's fake and real
samples with AUC 0.932. An
earlier attempt of the same run, interrupted by a Colab disconnect, gave sample
AUC 0.983 ± 0.033 for the proposed model, so same-seed GPU runs are not exactly
repeatable. Manifests can also be built for holding out Meknes or Azilal.

### Reproducing the Saffron-DB experiments

Download the dataset to `external_data/saffron_db/real/` and keep
`external_data/` out of Git. The manifest script also needs
`data/manifest.csv`, `data/manifest_folds.csv`, `data/audit_exif.csv`, and a
look-alike pair list at `runs/saffron_db_inspect_v1/near_duplicate_originals.csv`.
These are local inputs and may be missing from a given copy of this repository.

```powershell
python scripts/make_sdb_manifests.py
python scripts/run_cv.py --manifest external_data/manifests/manifest_sdb_trainonly.csv --audit external_data/manifests/audit_sdb_trainonly.csv --out runs/cv_sdb_trainonly_v1 --img-size 256 --batch 16 --epochs-warm 3 --epochs-ft 25 --mc-samples 16 --pop 20 --iters 25 --seed 42
python scripts/score_external.py --run runs/cv_sdb_trainonly_v1 --manifest external_data/manifests/manifest_sdb_holdout.csv
```

For a region hold-out, run the manifest script with
`--holdout-region TALIOUINE`, `MEKNES`, or `AZILAL`. It writes files named
`manifest_sdb_loro_<region>_trainonly.csv`,
`audit_sdb_loro_<region>_trainonly.csv`, and
`manifest_sdb_loro_<region>_holdout.csv`. Scoring needs the trained fold
weights, so run it where those weights are available.

## How it works

1. **Prepare and audit data.** Create a manifest with physical-sample group
   IDs, detect duplicates, and examine capture metadata.
2. **Establish baselines.** Compare against colour and capture-feature
   shortcuts before interpreting deep-model results.
3. **Train with grouped cross-validation.** Keep every view of a physical
   sample (and duplicate-linked samples) within one fold.
4. **Tune without test leakage.** Validation data is used for model selection
   and decoder tuning; held-out fold data is reserved for evaluation.
5. **Verify and report.** Preserve run configuration, predictions, weights,
   and provenance, and only report eligible complete runs.

The deep path combines:

- **ConvNeXt-Tiny** for spatial image features.
- **Grid graph attention** for messages between neighbouring feature-map
  patches.
- **HAFM** to fuse the global CNN feature and graph features.
- **Wombat-OA weighted-beam decoding** to tune and combine model heads and
  test-time views using validation data.

The implementation describes the experimental design; it is not evidence
that the model has learned diagnostic saffron cues.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/` | Model, decoder, colour baseline, and inference-safety utilities |
| `scripts/` | Dataset preparation, training, evaluation, auditing, and reporting |
| `app/` | Streamlit research app and inference code |
| `tests/` | Unit and pipeline tests |
| `notebooks/`, `colab/` | Notebook workflows |
| `docs/` | Model card, capture guidance, evaluation walkthrough, and preregistration |
| `data/` | Local dataset inputs and generated manifests (not committed) |
| `runs/` | Local checkpoints and evaluation outputs (not committed) |
| `external_data/` | Local Saffron-DB images and generated manifests (not committed) |

## Requirements and setup

The core environment supports Python 3.10–3.12. TensorFlow training is
intended for a supported Linux GPU environment, WSL2, or Google Colab; native
Windows does not provide TensorFlow GPU support, and CPU training can be very
slow.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For Linux or WSL2 with a compatible NVIDIA GPU, install the TensorFlow CUDA
extras instead of the plain TensorFlow requirement:

```bash
python -m pip install "tensorflow[and-cuda]>=2.16"
```

Check the TensorFlow installation and available devices:

```bash
python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
```

## Prepare a dataset

Place the dataset archives in `data/` and prepare a five-fold manifest. Replace
the example archive names with the names of the archives you received:

```powershell
python scripts/prepare_dataset.py --src data\Test_dataset.zip data\train_dataset.zip --folds 5
```

The preparation step creates extracted images, normalized working copies, and
`data/manifest.csv`. Keep the manifest's `group` identifiers stable: all
images of a physical sample must stay together when splitting, aggregating, or
resampling results. Inspect duplicate and metadata audit output before
training.

Dataset archives, extracted images, manifests, and run outputs are excluded
from Git. Obtain and use the dataset according to its own terms.

## Train and evaluate

### Smoke test

Run a short fold to check that data loading and the training pipeline work.
This uses random initialization and tiny settings; its outputs are **not
research results**:

```powershell
python scripts/run_cv.py --manifest data/manifest.csv --out runs/smoke --folds 0 --img-size 128 --epochs-warm 1 --epochs-ft 1 --mc-samples 4 --no-imagenet --pop 8 --iters 4
```

### Cross-validation

Run all five folds with the standard settings:

```powershell
python scripts/run_cv.py --manifest data/manifest.csv --out runs/cv1 --img-size 256
```

Each fold holds out one group fold for testing and the next for validation;
the other folds are used for training. Folds run in separate processes to
help control memory use. A run can be resumed, and summaries can be rebuilt
from completed folds:

```powershell
python scripts/run_cv.py --out runs/cv1 --aggregate-only
```

For a quick code check, use a small image size and fewer epochs. Larger images,
batch sizes, and Monte Carlo samples increase compute and memory requirements.
Consult `python scripts/run_cv.py --help` for available options.

### Additional evaluation workflows

- `scripts/run_shortcut_cv.py` evaluates shortcut baselines.
- `scripts/make_loco_manifests.py` creates leave-one-camera-out manifests.
- `scripts/stress_test.py` evaluates saved models against image perturbations;
  it requires the trained fold weights.
- `scripts/make_sdb_manifests.py` adds Saffron-DB to a manifest as train-only
  real images and writes a held-out set.
- `scripts/score_external.py` measures the false-alarm rate of a finished run
  on held-out genuine images.
- `scripts/run_cv.py --audit` selects the audit table that matches a custom
  manifest row for row.
- `scripts/build_report.py` builds reports from complete runs that satisfy
  provenance checks.

For a locked independent evaluation, follow
[`docs/preregistration.md`](docs/preregistration.md). Do not use test-set
results to tune thresholds or decoder parameters.

### Results

Cross-validation outputs are written under the selected run directory. They
include per-fold predictions and ablations, decoder parameters, fold
summaries, and pooled out-of-fold predictions. Treat a result as reportable
only when the run is complete and the provenance-gated report accepts it.

## Run the research app

Install the app dependencies and launch Streamlit from the repository root:

```powershell
python -m pip install -r app/requirements_app.txt
streamlit run app/streamlit_app.py
```

The deep-model path requires a complete, provenance-recorded fold ensemble
and calibration for the exact model artifacts and manifest. Missing or
mismatched provenance, calibration, capture support, image support, or
uncertainty checks cause the app to abstain with **INCONCLUSIVE** rather than
issue an unsupported verdict. The colour-statistics baseline is exploratory
and does not issue a primary real/fake decision.

**P(fake)** is a model score, not a probability of laboratory-confirmed
adulteration. **INCONCLUSIVE** means the available evidence is insufficient
for a primary decision; it does not mean real or fake.

## Tests

Run the fast test suite:

```powershell
pytest -m "not slow" -q
```

The marked slow tests exercise the folder-based training and decoding
pipeline:

```powershell
pytest -m slow -q
```

## Documentation

- [Model card](docs/MODEL_CARD.md): intended use, evidence status, and risks.
- [Project walkthrough](docs/README_PROJECT_EXPLAINED.md): architecture and
  evaluation rationale.
- [Safe evaluation walkthrough](docs/SAFE_EVALUATION_WALKTHROUGH.md):
  end-to-end evaluation guidance.
- [Capture protocol](docs/capture_protocol.md): guidance for collecting
  controlled image data.
- [Preregistration](docs/preregistration.md): hash-locked prospective
  evaluation procedure.
- [Model glossary](docs/model_glossary.md): terminology used in the project.
