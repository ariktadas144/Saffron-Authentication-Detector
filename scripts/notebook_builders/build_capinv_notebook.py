"""Derive the capture-invariant notebook from the seed-repeat notebook. usage: SEED_NB OUT_NB"""
import json
import sys

nb = json.load(open(sys.argv[1], encoding='utf-8'))
c = nb['cells']
text = lambda cell: cell['source'] if isinstance(cell['source'], str) else ''.join(cell['source'])
up = 'C:' + chr(92) + chr(92).join(['Users', 'arpit', 'Downloads', 'Saffron_project', 'colab_upload']) + chr(92)
c[0]['source'] = f"""# Saffron: capture-invariant training (cv_capinv_v1, one Colab session)

One change from `cv_imagenet_v1`: training adds `--capture-invariant`. Everything else is the same: our images
only (`data/manifest.csv`), the pinned folds, seed 42, 256 px, 3 + 25 epochs, and the same Saffron-DB false-alarm
scoring afterwards.

**What the option does (training images only):** it scales each image's brightness to a common level, then
randomly changes exposure (x0.6 to 1.5) and gamma (0.7 to 1.4) and adds sensor noise (std 4 to 16). Hue and
colour ratios are not changed. So this tests whether the model still works when exposure and ISO cues are
weakened; it does not remove the colour shortcut. Validation and test images are not changed.

About 2 to 2.5 hours.

**Before you start**
- Runtime: `Runtime -> Change runtime type -> T4 GPU`.
- Cell 1 asks you to upload the same four files as before from
  `{up}`: `data_images.zip`, `manifest.csv`,
  `audit_exif.csv` and `sdb_colab_upload.zip`. Open that folder, press Ctrl+A and click Open.
- Colab secret `GH_TOKEN`. If Colab cannot read it, cell 1 asks you to paste the token instead.
- **Cell 9 scores, zips and downloads in one go.** Run it as soon as cell 7 shows 5 of 5 folds, and do not
  stop it: the scoring needs the model weights, which exist only in this session.

Run the cells top to bottom. Every check must print `True`."""
c[1]['source'] = "## 0. Setup"
c[2]['source'] = """SEED = 42
M = 'external_data/manifests/'
S = dict(manifest='data/manifest.csv', audit='data/audit_exif.csv', holdout=M + 'manifest_sdb_holdout.csv')
RUN = 'cv_capinv_v1'
MAN, AUD, HOLD = S['manifest'], S['audit'], S['holdout']  # plain names for the ! shell lines
print('run folder:', RUN)"""
n = 0
for cell in c:
    if cell['cell_type'] == 'code' and '--seed {SEED}' in text(cell):
        cell['source'] = text(cell).replace('--seed {SEED}', '--seed {SEED} --capture-invariant')
        n += 1
assert n == 2, n
json.dump(nb, open(sys.argv[2], 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('wrote', sys.argv[2])

# Stress test after the main results are safe (cell 9). Weights exist only in this session.
nb = json.load(open(sys.argv[2], encoding='utf-8'))
c = nb['cells']
i = next(j for j, cell in enumerate(c) if cell['cell_type'] == 'markdown' and text(cell).startswith('## 10.'))
c[i:i] = [
    {"cell_type": "markdown", "metadata": {}, "source": "## 9b. Stress test (after cell 9 has downloaded)\n\n"
     "Re-scores the saved fold models on degraded test images (blur, JPEG, noise, low resolution, greyscale, "
     "hue shift, darkening). No retraining. About 30 to 60 minutes. Downloads a small zip at the end."},
    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source":
     "!TF_CPP_MIN_LOG_LEVEL=2 python scripts/stress_test.py --manifest {MAN} --run runs/{RUN} 2>&1 "
     "| grep -v -E \"WARNING|retracing\" > runs/{RUN}/stress_log.txt; tail -40 runs/{RUN}/stress_log.txt\n"
     "!cd runs && zip -q /content/{RUN}_stress.zip {RUN}/stress_results.csv {RUN}/stress_log.txt\n"
     "files.download(f'/content/{RUN}_stress.zip')"},
]
json.dump(nb, open(sys.argv[2], 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('added stress test cell at', i)
