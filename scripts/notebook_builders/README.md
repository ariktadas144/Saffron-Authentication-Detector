# Colab notebook builders

Each script writes one notebook in `notebooks/`. Edit the builder, not the notebook, then regenerate:

    python scripts/notebook_builders/build_sdb_notebook.py notebooks/colab_sdb_trainonly_v1.ipynb
    python scripts/notebook_builders/build_sdb_loro_taliouine_notebook.py notebooks/colab_sdb_loro_taliouine_v1.ipynb
    python scripts/notebook_builders/build_seed_notebook.py notebooks/colab_seed_repeats_v1.ipynb
    python scripts/notebook_builders/build_capinv_notebook.py notebooks/colab_seed_repeats_v1.ipynb notebooks/colab_capinv_v1.ipynb
    python scripts/notebook_builders/build_journal_split_notebook.py notebooks/colab_journal_split_v1.ipynb

The capture-invariant notebook is derived from the seed-repeat notebook, so build that one first.
Each command reproduces the committed notebook byte for byte.
