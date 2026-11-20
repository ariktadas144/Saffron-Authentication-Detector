"""Write the Colab notebook for the seed repeats. usage: build_seed_notebook.py OUT.ipynb"""
import json
import sys

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n")})


md("""
# Saffron: seed repeats (one setup and one seed per Colab session)

Repeats a finished experiment with a new seed. **Nothing else changes**: same code, manifests, folds, 256 px,
3 + 25 epochs. Seed 42 already exists for every setup, so six sessions are needed in total:

| SETUP | SEED | run folder |
|---|---|---|
| `ours_only` | 7, then 123 | `cv_imagenet_v1_s7`, `cv_imagenet_v1_s123` |
| `sdb_trainonly` | 7, then 123 | `cv_sdb_trainonly_v1_s7`, `cv_sdb_trainonly_v1_s123` |
| `sdb_loro_taliouine` | 7, then 123 | `cv_sdb_loro_taliouine_v1_s7`, `cv_sdb_loro_taliouine_v1_s123` |

Each session takes about 2 to 2.5 hours. Order: `sdb_loro_taliouine`, then `ours_only`, then `sdb_trainonly`.

**Before you start**
- Runtime: `Runtime -> Change runtime type -> T4 GPU`.
- Cell 1 asks you to upload the same four files as before from
  `C:\\Users\\arpit\\Downloads\\Saffron_project\\colab_upload\\`: `data_images.zip`, `manifest.csv`,
  `audit_exif.csv` and `sdb_colab_upload.zip`. Open that folder, press Ctrl+A and click Open.
- Colab secret `GH_TOKEN`. If Colab cannot read it, cell 1 asks you to paste the token instead.
- **Cell 9 scores, zips and downloads in one go.** Run it as soon as cell 8 shows 5 folds done, and do not
  stop it: the scoring needs the model weights, which exist only in this session.

Set `SETUP` and `SEED` in cell 0, then run the cells top to bottom. Every check must print `True`.
""")

md("## 0. Choose the setup and seed")
code("""
SETUP = 'sdb_loro_taliouine'   # 'ours_only', 'sdb_trainonly' or 'sdb_loro_taliouine'
SEED = 7                       # 7 or 123 (42 already exists)

M = 'external_data/manifests/'
SETUPS = {
    'ours_only': dict(base='cv_imagenet_v1', manifest='data/manifest.csv', audit='data/audit_exif.csv',
                      holdout=M + 'manifest_sdb_holdout.csv'),
    'sdb_trainonly': dict(base='cv_sdb_trainonly_v1', manifest=M + 'manifest_sdb_trainonly.csv',
                          audit=M + 'audit_sdb_trainonly.csv', holdout=M + 'manifest_sdb_holdout.csv'),
    'sdb_loro_taliouine': dict(base='cv_sdb_loro_taliouine_v1', manifest=M + 'manifest_sdb_loro_taliouine_trainonly.csv',
                               audit=M + 'audit_sdb_loro_taliouine_trainonly.csv',
                               holdout=M + 'manifest_sdb_loro_taliouine_holdout.csv'),
}
assert SETUP in SETUPS and SEED in (7, 123), 'SETUP or SEED is not one of the planned values'
S = SETUPS[SETUP]
RUN = f"{S['base']}_s{SEED}"
MAN, AUD, HOLD = S['manifest'], S['audit'], S['holdout']  # plain names for the ! shell lines
print('run folder:', RUN)
""")

md("## 1. Upload the four files and get the code")
code("""
from google.colab import files, userdata
import os, shutil, subprocess
UP = '/content/upload'
NEEDED = ['data_images.zip', 'manifest.csv', 'audit_exif.csv', 'sdb_colab_upload.zip']
if not all(os.path.exists(f'{UP}/{n}') for n in NEEDED):
    shutil.rmtree(UP, ignore_errors=True); os.makedirs(UP)  # empty folder: Colab renames re-uploads to 'name (1)'
    os.chdir(UP); files.upload(); os.chdir('/content')
missing = [n for n in NEEDED if not os.path.exists(f'{UP}/{n}')]
print('uploaded:', sorted(os.listdir(UP))); assert not missing, f'missing uploads: {missing}'
try:
    token = userdata.get('GH_TOKEN')
except Exception as e:  # the secret sometimes fails to load in a fresh session
    from getpass import getpass
    print('could not read the GH_TOKEN secret:', type(e).__name__)
    token = getpass('Paste your GitHub token: ')
if not os.path.isdir('/content/saffron/.git'):
    !git clone -q -b fix-eval https://{token}@github.com/ariktadas144/Saffron-Authentication-Detector.git /content/saffron
    %cd /content/saffron
else:
    %cd /content/saffron
    !git remote set-url origin https://{token}@github.com/ariktadas144/Saffron-Authentication-Detector.git
    !git checkout -q fix-eval && git pull -q --ff-only origin fix-eval
!git remote set-url origin https://github.com/ariktadas144/Saffron-Authentication-Detector.git
del token
!git log --oneline -2
ok = subprocess.run(['git', 'merge-base', '--is-ancestor', '68360c4', 'HEAD']).returncode == 0
print('code contains 68360c4:', ok); assert ok, 'old code: the pull did not bring in the region manifests'
""")

md("## 2. Data")
code("""
!rm -rf data/images data/manifest.csv
!unzip -q -o "{UP}/data_images.zip" -d data
!cp "{UP}/manifest.csv" data/manifest.csv
!cp "{UP}/audit_exif.csv" data/audit_exif.csv
!unzip -q -o "{UP}/sdb_colab_upload.zip" -d .
!ls data external_data/manifests
""")

md("## 3. Checks (all must be True)")
code("""
import hashlib
import pandas as pd
norm = lambda s: s.str.replace('\\\\', '/', regex=False)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
EXPECTED = {
    'data/manifest.csv': '347b74549aa5b0663df55a0e5402d4148bf4a654bbad74386f003c9b54e5db4c',
    M + 'manifest_sdb_trainonly.csv': '109e60d56f7ec1059dc90e0e658a65804e472f9fe44b73acbdc63c7aa2fd0d94',
    M + 'audit_sdb_trainonly.csv': '7a9f8b62211a8f812bc2a968772e45df0df0b3456fbe8b4c61c59e5e25e42c41',
    M + 'manifest_sdb_holdout.csv': 'ee59bec065aaed0c5a78177e002f2a4db52da7944f376ad553f77fc4beda8d6b',
    M + 'manifest_sdb_loro_taliouine_trainonly.csv': '343b1c886863ac23a30a1b7fae99835b162460619a1646c804607fb7d40f7cfd',
    M + 'audit_sdb_loro_taliouine_trainonly.csv': 'ce9c1c1d200477dde2bae1ebea6951ecee5bd7bd288c31795f7097bc9dedca7b',
    M + 'manifest_sdb_loro_taliouine_holdout.csv': '4a76e164b2c0542b1bd9a26b18f896740c77c4b7826477a470e9d4c6ed0bfa59',
}
checks = {f'sha256 {os.path.basename(p)}': sha(p) == h for p, h in EXPECTED.items()}
m = pd.read_csv('data/manifest.csv'); pinned = pd.read_csv('data/manifest_folds.csv')
a = m[['path', 'group', 'fold']].assign(path=norm(m.path)).sort_values('path').reset_index(drop=True)
b = pinned.assign(path=norm(pinned.path)).sort_values('path').reset_index(drop=True)
checks['folds identical to manifest_folds.csv'] = a.equals(b)
c, h = pd.read_csv(S['manifest']), pd.read_csv(S['holdout'])
checks['first 311 rows equal data/manifest.csv'] = c.iloc[:len(m)].reset_index(drop=True).equals(m)
checks['held-out groups never in training'] = not set(h.group) & set(c.group)
checks['all image files exist'] = all(os.path.exists(p) for p in pd.concat([norm(c.path), norm(h.path)]))
checks[f'runs/{RUN} does not exist yet'] = not os.path.exists(f'runs/{RUN}')
for k, v in checks.items():
    print(f'{str(v):5}  {k}')
assert all(checks.values()), 'a check failed: stop here'
""")

md("## 4. Packages, GPU and tests")
code("""
!pip -q install -r requirements.txt
!pip -q install "tensorflow[and-cuda]>=2.16"
import tensorflow as tf, keras, numpy, sklearn
print(tf.__version__, keras.__version__, numpy.__version__, sklearn.__version__, tf.config.list_physical_devices('GPU'))
!python -m pytest -m "not slow" -q
""")

md("## 5. Smoke run (fold 0, tiny settings: the numbers mean nothing)")
code("""
!rm -rf runs/SMOKE_seed
!TF_CPP_MIN_LOG_LEVEL=2 python scripts/run_cv.py --manifest {MAN} --audit {AUD} --out runs/SMOKE_seed --folds 0 --img-size 128 --epochs-warm 1 --epochs-ft 1 --mc-samples 4 --pop 8 --iters 4 --seed {SEED} 2>&1 | grep -E "fold 0:|train:|FOLD|Error|Traceback" | head
!ls runs/SMOKE_seed/fold0
""")

md("## 6. Full run (background, about 2 hours)")
code("""
!TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1 nohup python scripts/run_cv.py --manifest {MAN} --audit {AUD} --out runs/{RUN} --img-size 256 --batch 16 --epochs-warm 3 --epochs-ft 25 --mc-samples 16 --pop 20 --iters 25 --seed {SEED} > {RUN}.log 2>&1 &
""")

md("## 7. Progress (re-run whenever you like)")
code("""
!grep -E "^fold [0-9]:|^train:|FOLD [0-9] DONE|Error|Traceback" {RUN}.log | tail -12
!echo "folds done: $(grep -c 'FOLD [0-9] DONE' {RUN}.log) of 5"
!echo "training processes still running: $(ps aux | grep -E 'run_cv|train_fold' | grep -v grep | wc -l)"
""")

md("## 8. Optional: download partial results (no weights)")
code("""
!cd runs && zip -rq /content/{RUN}_partial.zip {RUN} -x "*.h5"
files.download(f'/content/{RUN}_partial.zip')
""")

md("""
## 9. When cell 7 shows 5 of 5 folds and 0 processes: aggregate, score, zip and download

About 30 minutes. Do not stop this cell. The download starts by itself at the end.
""")
code("""
!python scripts/run_cv.py --out runs/{RUN} --aggregate-only > runs/{RUN}/aggregate_log.txt 2>&1
!TF_CPP_MIN_LOG_LEVEL=2 python scripts/score_external.py --run runs/{RUN} --manifest {HOLD} 2>&1 | grep -v -E "WARNING|retracing"
!cp {RUN}.log runs/{RUN}/run_log.txt
!pip freeze > runs/{RUN}/pip_freeze.txt
!git rev-parse HEAD > runs/{RUN}/git_commit.txt
print(pd.read_csv(f'runs/{RUN}/summary_sample.csv', index_col=0).to_string())
!cd runs && zip -rq /content/{RUN}.zip {RUN} -x "*.h5"
!ls -la /content/{RUN}.zip
files.download(f'/content/{RUN}.zip')
""")

md("## 10. Only if the download in cell 9 did not start")
code("""
files.download(f'/content/{RUN}.zip')
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", sys.argv[1], len(cells), "cells")
