"""Extract frozen CNN stages for development-set diagnostics."""
import argparse
from pathlib import Path
import numpy as np
from analyze_weights import _load_cfg_and_model


def extract(run):
    import keras
    import tensorflow as tf
    import saffron_cnn_gnn as sg
    from manifest_paths import normalize_manifest_path

    folder = run / "weight_analysis"
    with np.load(folder / "train_val_embeddings.npz") as z:
        if not set(z["splits"]) <= {"train", "val"}:
            raise ValueError("Unexpected split")
        paths = z["paths"]
    cfg, models, _ = _load_cfg_and_model(run / "cnn", "cnn", sg, keras)
    base = models["base"]
    maps = [base.get_layer(f"convnext_tiny_downsampling_block_{i}").input for i in range(3)]
    probe = keras.Model(base.input, [keras.layers.GlobalAveragePooling2D()(x)
                                     for x in maps + [base.output]])
    batches = tf.data.Dataset.from_tensor_slices([normalize_manifest_path(p) for p in paths])
    batches = batches.map(lambda p: sg._load_image(p, cfg.img_size, False)).batch(cfg.batch)
    features = [probe(x, training=False) for x in batches]
    np.savez_compressed(folder / "cnn_stages.npz", paths=paths,
                        **{f"stage_{i}": np.concatenate(xs) for i, xs in enumerate(zip(*features))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    extract(parser.parse_args().run)
