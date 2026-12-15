"""Write the Colab notebook for journal_split_v1, matching colab_sdb_loro_taliouine_v1.ipynb setup.

Usage:
    python scripts/notebook_builders/build_journal_split_notebook.py notebooks/colab_journal_split_v1.ipynb
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RUN = "journal_split_v1"
cells: list[dict] = []


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text: str) -> None:
    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.strip("\n"),
    })


md(f"""
# Saffron: `{RUN}` (restructured split: CNN vs GNN vs Full)

Restructured group-level Train / Validation / Test split combining the original dataset and Saffron-DB:
- **Train + Validation pool** (80% Train / 20% Validation at physical-sample group level, stratified by source & class):
  - Real (Original): all 171 images (31 groups)
  - Real (Saffron-DB): 200 images (197 groups)
  - Fake (Original): 120 images (24 groups)
- **Locked Test set** (never used for training or tuning):
  - Real (Saffron-DB): 118 images (110 groups)
  - Fake (Original): 20 images (4 groups)

Trains and evaluates **three separate architectures** (`cnn`, `gnn`, `full`) at 256 px, seed 42, 3 warmup + 25 fine-tuning epochs,
plus colour/EXIF/size shortcut baselines, then runs **training- and weight-based interpretability analysis** and builds
publication figures (`paper/figures/journal_v1/`) and tables (`paper/tables/journal_v1/`).

**Before you start**
- Runtime: `Runtime -> Change runtime type -> T4 GPU`.
- **No Google Drive needed.** Cell 1 asks you to upload four files from
  `C:\\Users\\arpit\\Downloads\\Saffron_project\\colab_upload\\`: `data_images.zip`, `manifest.csv`, `audit_exif.csv`
  and `sdb_colab_upload.zip` (about 135 MB). In the dialog, open that folder, press Ctrl+A and click Open.
- Colab secret `GH_TOKEN` must be set (same as before).
- Nothing is saved outside the Colab session. Cell 9 and cell 11 download results to your laptop: run cell 11
  before the session ends.

Run the cells top to bottom. Every check cell must print `True` / `OK` before you go on.
""")

md("## 1. Upload the four files and get the latest code from GitHub")
code("""
from google.colab import files, userdata
import os, shutil
DRIVE = '/content/upload'  # local upload folder; the name DRIVE is kept so later cells work unchanged
NEEDED = ['data_images.zip', 'manifest.csv', 'audit_exif.csv', 'sdb_colab_upload.zip']
if not all(os.path.exists(f'{DRIVE}/{n}') for n in NEEDED):
    shutil.rmtree(DRIVE, ignore_errors=True); os.makedirs(DRIVE)  # empty folder: Colab renames re-uploads to 'name (1)'
    os.chdir(DRIVE)
    files.upload()
    os.chdir('/content')
missing = [n for n in NEEDED if not os.path.exists(f'{DRIVE}/{n}')]
print('uploaded:', sorted(os.listdir(DRIVE))); assert not missing, f'missing uploads: {missing}'
token = userdata.get('GH_TOKEN')
if not os.path.isdir('/content/saffron/.git'):
    !git clone -b fix-eval https://{token}@github.com/ariktadas144/Saffron-Authentication-Detector.git /content/saffron
    %cd /content/saffron
else:
    %cd /content/saffron
    !git remote set-url origin https://{token}@github.com/ariktadas144/Saffron-Authentication-Detector.git
    !git checkout fix-eval && git pull --ff-only origin fix-eval
!git remote set-url origin https://github.com/ariktadas144/Saffron-Authentication-Detector.git
!git log --oneline -3
assert os.path.exists('scripts/run_journal_experiment.py'), 'old code: missing journal split scripts'
""")

md("## 2. Your images, manifest and audit table")
code("""
!rm -rf data/images data/manifest.csv
!unzip -q -o "{DRIVE}/data_images.zip" -d data
!cp "{DRIVE}/manifest.csv" data/manifest.csv
!cp "{DRIVE}/audit_exif.csv" data/audit_exif.csv
!ls data
""")

md("## 3. Saffron-DB images and manifests")
code("""
!unzip -q -o "{DRIVE}/sdb_colab_upload.zip" -d .
!ls external_data external_data/manifests
!find external_data/saffron_db_768 -type f | wc -l
""")

md("## 4. Build restructured journal split & run checks (all must be True)")
code("""
!python scripts/make_journal_split.py
import hashlib, os
import pandas as pd
norm = lambda s: s.str.replace('\\\\', '/', regex=False)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
EXPECTED = {
    'data/manifest.csv': '347b74549aa5b0663df55a0e5402d4148bf4a654bbad74386f003c9b54e5db4c',
}
checks = {f'sha256 {os.path.basename(p)}': sha(p) == h for p, h in EXPECTED.items()}

m = pd.read_csv('data/manifest.csv'); pinned = pd.read_csv('data/manifest_folds.csv')
a = m[['path', 'group', 'fold']].assign(path=norm(m.path)).sort_values('path').reset_index(drop=True)
b = pinned.assign(path=norm(pinned.path)).sort_values('path').reset_index(drop=True)
checks['folds identical to manifest_folds.csv'] = a.equals(b)

j = pd.read_csv('external_data/manifests/manifest_journal_split.csv')
au = pd.read_csv('external_data/manifests/audit_journal_split.csv')
tv = j[j.fold.isin([1, 2])]
te = j[j.fold == 0]
checks['total rows == 629'] = len(j) == 629
checks['train+val original real == 171'] = ((tv.source == 'original') & (tv.label == 0)).sum() == 171
checks['train+val saffron_db real == 200'] = ((tv.source == 'saffron_db') & (tv.label == 0)).sum() == 200
checks['train+val original fake == 120'] = ((tv.source == 'original') & (tv.label == 1)).sum() == 120
checks['test saffron_db real == 118'] = ((te.source == 'saffron_db') & (te.label == 0)).sum() == 118
checks['test original fake == 20'] = ((te.source == 'original') & (te.label == 1)).sum() == 20
checks['zero group overlap across train/val/test'] = j.groupby('group').fold.nunique().max() == 1
checks['audit rows aligned with journal manifest'] = list(norm(au.path)) == list(norm(j.path)) and list(au.group) == list(j.group)
checks['all 629 image files exist'] = all(os.path.exists(p) for p in norm(j.path))
for k, v in checks.items():
    print(f'{str(v):5}  {k}')
assert all(checks.values()), 'a check failed: stop here'
print('\\n' + pd.read_csv('external_data/manifests/journal_split_summary.csv').to_string(index=False))
""")

md("## 5. Packages, GPU and tests")
code("""
!pip -q install -r requirements.txt
!pip -q install "tensorflow[and-cuda]>=2.16"
import tensorflow as tf, keras, numpy, sklearn
print(tf.__version__, keras.__version__, numpy.__version__, sklearn.__version__, tf.config.list_physical_devices('GPU'))
!python -m pytest -m "not slow" -q
""")

md("## 6. Smoke run (tiny settings: the numbers mean nothing)")
code("""
!rm -rf runs/SMOKE_journal_split
!TF_CPP_MIN_LOG_LEVEL=2 python scripts/run_journal_experiment.py --smoke --out runs/SMOKE_journal_split 2>&1 | grep -E "fold 0:|train:|FOLD|===|Saved|Error|Traceback" | head -n 30
!ls runs/SMOKE_journal_split
""")

md(f"""
## 7. Full run (background): CNN, GNN, and Full Architecture

Starts the full 256 px run (3 warmup + 25 fine-tune epochs) for all three architectures (`cnn`, `gnn`, `full`)
in the background and returns at once. `run_journal_experiment.py` stops if an earlier `runs/{RUN}` has a different
configuration, and completed architectures are resumed rather than retrained.
""")
code(f"""
!TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1 nohup python scripts/run_journal_experiment.py --manifest external_data/manifests/manifest_journal_split.csv --audit external_data/manifests/audit_journal_split.csv --out runs/{RUN} --img-size 256 --batch 16 --epochs-warm 3 --epochs-ft 25 --mc-samples 16 --pop 20 --iters 25 --seed 42 > {RUN}.log 2>&1 &
""")

md("## 8. Progress (re-run this cell whenever you like)")
code(f"""
!grep -E "^fold 0:|^train:|FOLD 0 DONE|=== \\[|Saved unified|Error|Traceback" {RUN}.log | tail -20
!ls runs/{RUN}
!ps aux | grep -E "run_journal_experiment|train_fold" | grep -v grep | wc -l
!nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
""")

md("## 9. Download partial results to your laptop (optional, any time)")
code(f"""
!cd runs && zip -rq /content/{RUN}_partial.zip {RUN} -x "*.h5"
from google.colab import files
files.download('/content/{RUN}_partial.zip')
""")

md("""
## 10. After all three architectures finish: weight analysis, publication figures & tables

Figures use train and validation only. The primary reference is Amin et al. (2023), SaffNet, doi:10.1007/s11042-023-14934-9. Figures 14 and 15 adapt their preprocessing and distribution plots. Frozen CNN stage and support curves are supplementary. Four literature rows provide context across different protocols. For each model, features_* uses training group means before PCA, weights_* covers tensor statistics and filters_* compares output channels in the largest 2D or 4D kernel with 3 to 512 outputs and at least four coefficients per output. Kernel paths accompany the figures. Heatmaps show up to 18 varying dimensions with highest standard deviations ordered by average linkage on 1 minus Pearson correlation. Full matrices include constant dimensions as missing values. Linear CKA uses centered group means. All correlations are descriptive.

Run this in the **same session** as the training: `analyze_weights.py` reads the saved model weights (`*.weights.h5`),
which exist only on the Colab disk.
""")
# Pin the figure code even when Colab checks out an older branch.
for filename in ("journal_stages.py", "analyze_weights.py", "journal_correlations.py", "make_journal_figures.py"):
    script = Path(__file__).resolve().parents[1] / filename
    code(f"#@title Install bundled {filename} for this session\n"
         f"from pathlib import Path\nPath('scripts/{filename}').write_text("
         f"{script.read_text(encoding='utf-8-sig')!r}, encoding='utf-8')")
code(f"""
!TF_CPP_MIN_LOG_LEVEL=2 python scripts/analyze_weights.py --run runs/{RUN}
!python scripts/journal_stages.py --run runs/{RUN}
!python scripts/make_journal_figures.py --run runs/{RUN} --out-dir paper/figures/journal_v1 --tables-dir paper/tables/journal_v1
!cp {RUN}.log runs/{RUN}/run_log.txt
!pip freeze > runs/{RUN}/pip_freeze.txt
!git rev-parse HEAD > runs/{RUN}/git_commit.txt
import pandas as pd
print('=== Validation (sample level) ===')
print(pd.read_csv('runs/{RUN}/journal_comparison_validation.csv').to_string(index=False))
!ls -lh paper/figures/journal_v1 paper/tables/journal_v1
""")

md("## 11. Download the results (figures, tables, and run outputs without weights)")
code(f"""
!zip -rq /content/{RUN}.zip runs/{RUN} paper/figures/journal_v1 paper/tables/journal_v1 external_data/manifests/manifest_journal_split.csv external_data/manifests/journal_split_summary.csv -x "*.h5"
!ls -la /content/{RUN}.zip
from google.colab import files
files.download('/content/{RUN}.zip')
""")

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", sys.argv[1], len(cells), "cells")
