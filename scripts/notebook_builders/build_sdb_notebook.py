"""Write the Colab notebook for cv_sdb_trainonly_v1. usage: build_sdb_notebook.py OUT.ipynb"""
import json
import sys

RUN = "cv_sdb_trainonly_v1"
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n")})


md(f"""
# Saffron: `{RUN}` (Saffron-DB as train-only real images)

**One change against `cv_imagenet_v1`:** 254 genuine Saffron-DB images are added to the training side of every fold.
Your 311 images, the pinned folds, 256 px, seed 42 and 3 + 25 epochs are unchanged. Test and validation folds hold
only your images. 64 held-out Saffron-DB images (56 groups) are scored afterwards for the false-alarm rate.

**Before you start**
- Runtime: `Runtime -> Change runtime type -> T4 GPU`.
- In `MyDrive/saffron_data/` you need: `data_images.zip`, `manifest.csv`, `audit_exif.csv` and the new
  **`sdb_colab_upload.zip`** (50 MB, from `external_data/` on your laptop).
- Colab secret `GH_TOKEN` must be set (same as before).

Run the cells top to bottom. Every check cell must print `True` / `OK` before you go on.
""")

md("## 1. Mount Drive and get the code at commit `e3511be` or later")
code("""
from google.colab import drive, userdata
import os
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/saffron_data'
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
import subprocess
ok = subprocess.run(['git', 'merge-base', '--is-ancestor', 'e3511be', 'HEAD']).returncode == 0
print('code contains e3511be:', ok); assert ok, 'old code: the pull did not bring in the Saffron-DB scripts'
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

md("## 4. Checks (all must be True)")
code("""
import hashlib, os
import pandas as pd
norm = lambda s: s.str.replace('\\\\', '/', regex=False)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
EXPECTED = {
    'data/manifest.csv': '347b74549aa5b0663df55a0e5402d4148bf4a654bbad74386f003c9b54e5db4c',
    'external_data/manifests/manifest_sdb_trainonly.csv': '109e60d56f7ec1059dc90e0e658a65804e472f9fe44b73acbdc63c7aa2fd0d94',
    'external_data/manifests/audit_sdb_trainonly.csv': '7a9f8b62211a8f812bc2a968772e45df0df0b3456fbe8b4c61c59e5e25e42c41',
    'external_data/manifests/manifest_sdb_holdout.csv': 'ee59bec065aaed0c5a78177e002f2a4db52da7944f376ad553f77fc4beda8d6b',
}
checks = {f'sha256 {os.path.basename(p)}': sha(p) == h for p, h in EXPECTED.items()}

m = pd.read_csv('data/manifest.csv'); pinned = pd.read_csv('data/manifest_folds.csv')
a = m[['path', 'group', 'fold']].assign(path=norm(m.path)).sort_values('path').reset_index(drop=True)
b = pinned.assign(path=norm(pinned.path)).sort_values('path').reset_index(drop=True)
checks['folds identical to manifest_folds.csv'] = a.equals(b)

c = pd.read_csv('external_data/manifests/manifest_sdb_trainonly.csv')
h = pd.read_csv('external_data/manifests/manifest_sdb_holdout.csv')
au = pd.read_csv('external_data/manifests/audit_sdb_trainonly.csv')
checks['first 311 rows equal data/manifest.csv'] = c.iloc[:len(m)].reset_index(drop=True).equals(m)
checks['Saffron-DB rows: 254, all real, all fold -1'] = (len(c) - len(m) == 254) and (c.iloc[len(m):].label == 0).all() and (c.iloc[len(m):].fold == -1).all()
checks['held-out: 64 real images'] = len(h) == 64 and (h.label == 0).all()
checks['held-out groups never in training'] = not set(h.group) & set(c.group)
checks['audit rows aligned with combined manifest'] = list(norm(au.path)) == list(norm(c.path)) and list(au.group) == list(c.group)
checks['all image files exist'] = all(os.path.exists(p) for p in pd.concat([norm(c.path), norm(h.path)]))
for k, v in checks.items():
    print(f'{str(v):5}  {k}')
assert all(checks.values()), 'a check failed: stop here'
""")

md("## 5. Packages, GPU and tests")
code("""
!pip -q install -r requirements.txt
!pip -q install "tensorflow[and-cuda]>=2.16"
import tensorflow as tf, keras, numpy, sklearn
print(tf.__version__, keras.__version__, numpy.__version__, sklearn.__version__, tf.config.list_physical_devices('GPU'))
!python -m pytest -m "not slow" -q
""")

md("## 6. Smoke run (fold 0, tiny settings: the numbers mean nothing)")
code("""
!rm -rf runs/SMOKE_sdb_trainonly
!TF_CPP_MIN_LOG_LEVEL=2 python scripts/run_cv.py --manifest external_data/manifests/manifest_sdb_trainonly.csv --audit external_data/manifests/audit_sdb_trainonly.csv --out runs/SMOKE_sdb_trainonly --folds 0 --img-size 128 --epochs-warm 1 --epochs-ft 1 --mc-samples 4 --pop 8 --iters 4 2>&1 | grep -E "fold 0:|train:|FOLD|Error|Traceback" | head
!ls runs/SMOKE_sdb_trainonly/fold0
""")

md(f"""
## 7. Full run (background)

Starts the full 5-fold run in the background and returns at once. The run folder must not exist yet: `run_cv.py`
stops if an earlier `runs/{RUN}` has a different configuration, and finished folds are resumed, not retrained.
""")
code(f"""
!TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1 nohup python scripts/run_cv.py --manifest external_data/manifests/manifest_sdb_trainonly.csv --audit external_data/manifests/audit_sdb_trainonly.csv --out runs/{RUN} --img-size 256 --batch 16 --epochs-warm 3 --epochs-ft 25 --mc-samples 16 --pop 20 --iters 25 --seed 42 > {RUN}.log 2>&1 &
""")

md("## 8. Progress (re-run this cell whenever you like)")
code(f"""
!grep -E "^fold [0-9]:|^train:|FOLD [0-9] DONE|Error|Traceback" {RUN}.log | tail -12
!ls runs/{RUN}
!ps aux | grep -E "run_cv|train_fold" | grep -v grep | wc -l
!nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
""")

md("## 9. Back up partial results to Drive (optional, any time)")
code(f"""
!rsync -a --exclude="*.weights.h5" runs/{RUN}/ "{{DRIVE}}/{RUN}_partial/"
""")

md("""
## 10. After all 5 folds are done: aggregate, false-alarm test, save

Run this in the **same session** as the training: the false-alarm test needs the model weights, which exist only
on the Colab disk.
""")
code(f"""
!grep -c "FOLD [0-9] DONE" {RUN}.log
!python scripts/run_cv.py --out runs/{RUN} --aggregate-only > runs/{RUN}/aggregate_log.txt 2>&1
!TF_CPP_MIN_LOG_LEVEL=2 python scripts/score_external.py --run runs/{RUN} --manifest external_data/manifests/manifest_sdb_holdout.csv 2>&1 | grep -v -E "WARNING|retracing"
!cp {RUN}.log runs/{RUN}/run_log.txt
!pip freeze > runs/{RUN}/pip_freeze.txt
!git rev-parse HEAD > runs/{RUN}/git_commit.txt
!rsync -a --exclude="*.weights.h5" runs/{RUN}/ "{{DRIVE}}/{RUN}/"
import pandas as pd
print(pd.read_csv('runs/{RUN}/summary_sample.csv', index_col=0).to_string())
""")

md("## 11. Download the results (without weights)")
code(f"""
!cd runs && zip -rq /content/{RUN}.zip {RUN} -x "*.h5"
!ls -la /content/{RUN}.zip
from google.colab import files
files.download('/content/{RUN}.zip')
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", sys.argv[1], len(cells), "cells")
