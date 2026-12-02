"""Reproduce the AuPd-only experimental fitting recipe."""
import json
from pathlib import Path
from importlib.resources import files

import h5py
import numpy as np
from scipy.ndimage import rotate


RECIPE_PATH = files("pspi").joinpath("resources/aupd_training.json")


def load_recipe():
    with RECIPE_PATH.open(encoding="utf-8") as config:
        return json.load(config)


def augmentation_angles(recipe=None):
    """Return the reconstructed scan IDs and four original 15,000-angle draws."""
    recipe = load_recipe() if recipe is None else recipe
    rng = np.random.RandomState(recipe["selection_seed"])
    scan_indices = rng.choice(recipe["source_positions"], recipe["source_pairs"], replace=False)
    angles = rng.uniform(
        *recipe["rotation_degrees"],
        size=(recipe["additional_rotations"], recipe["source_pairs"]),
    )
    return scan_indices, angles


def experimental_order(pair_limit=None, recipe=None):
    """Return permuted full-recipe entry IDs, optionally restricted to initial pairs."""
    recipe = load_recipe() if recipe is None else recipe
    rng = np.random.RandomState(recipe["permutation_seed"])
    # Recreate the state left by the last notebook diagnostic index draw.
    rng.choice(
        recipe["permutation_preceding_draw_population"],
        size=recipe["permutation_preceding_draw_size"],
        replace=False,
    )
    pairs = recipe["source_pairs"]
    entries = pairs * (1 + recipe["additional_rotations"])
    order = rng.choice(entries, entries, replace=False)
    if pair_limit is not None:
        if not 1 <= pair_limit <= pairs:
            raise ValueError("pair_limit must be between 1 and the number of source pairs")
        order = order[order % pairs < pair_limit]
    return order


def prepare_training_set(data_path, *, pair_limit=None, recipe=None):
    """Prepare paired inputs and phase targets in the final Keras entry order."""
    from .preprocessing import preprocess

    recipe = load_recipe() if recipe is None else recipe
    scan_indices, angles = augmentation_angles(recipe)
    pairs = recipe["source_pairs"]
    order = experimental_order(pair_limit, recipe)
    count = pairs if pair_limit is None else pair_limit

    # Set each augmented row directly in its final position to avoid a second full copy.
    compact_order = (order // pairs) * count + order % pairs
    destinations = np.argsort(compact_order)
    target = slice(*recipe["target_slice"])

    with h5py.File(data_path, "r") as source:
        if any(key not in source for key in ("data_k", "teacher_phase", "scan_indices")):
            raise ValueError("Expected data_k, teacher_phase, and scan_indices in the AuPd training HDF5")
        diffraction = source["data_k"]
        phase = source["teacher_phase"]
        indices = source["scan_indices"]
        if (indices.shape != (pairs,) or not np.issubdtype(indices.dtype, np.integer)
                or not np.array_equal(indices[:], scan_indices)):
            raise ValueError("AuPd scan_indices must match the recipe-reconstructed ordered selection")
        for data in (diffraction, phase):
            if data.shape != (pairs, 63, 63) or data.dtype != np.dtype("float64"):
                raise ValueError(f"{data.name} must have shape ({pairs}, 63, 63) and dtype float64")

        x = np.empty((len(order), 32, 32, 2), dtype=np.float32)
        y = np.empty((len(order), 16, 16), dtype=np.float32)
        block_size = recipe["pair_batch_size"]
        repeats = 1 + recipe["additional_rotations"]
        rotation = {
            "reshape": False,
            "order": recipe["rotation_order"],
            "mode": recipe["rotation_mode"],
        }
        for repeat in range(repeats):
            for start in range(0, count, block_size):
                stop = min(start + block_size, count)
                k_batch = diffraction[start:stop]
                phase_batch = phase[start:stop]
                if repeat:
                    for row, angle in enumerate(angles[repeat - 1, start:stop]):
                        k_batch[row] = rotate(k_batch[row], angle, **rotation)
                        phase_batch[row] = rotate(phase_batch[row], angle, **rotation)
                region = destinations[repeat * count + start:repeat * count + stop]
                x[region] = preprocess(k_batch, batch_size=recipe["preprocess_batch_size"])
                y[region] = phase_batch[:, target, target]
            print(f"Prepared augmentation block {repeat + 1}/{repeats}", flush=True)
    return x, y, scan_indices[:count], angles[:, :count], order


def train(data_path, output_dir, *, smoke=False):
    """Fit a new model from AuPd pairs and save its best validation checkpoint."""
    import tensorflow as tf

    from .model import build_model

    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Choose an empty output directory for the new run: {output_dir}")

    recipe = load_recipe()
    model = build_model(compile_for_training=True)
    np.random.seed(recipe["selection_seed"])
    tf.random.set_seed(recipe["selection_seed"])

    pair_limit = recipe["smoke_pair_count"] if smoke else None
    x, y, scan_indices, angles, order = prepare_training_set(
        data_path, pair_limit=pair_limit, recipe=recipe,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    split = int(np.floor(len(order) * (1.0 - recipe["validation_split"])))
    with (output_dir / "recipe_reconstructed.npz").open("xb") as stream:
        np.savez(
            stream,
            scan_indices=scan_indices,
            angles_degrees=angles,
            entry_order=order,
            split_at=split,
            smoke=smoke,
            selection_status=recipe["selection_status"],
        )
    best = output_dir / "best.weights.h5"
    model.fit(
        [x[..., 0:1], x[..., 1:2]],
        y,
        batch_size=recipe["batch_size"],
        epochs=1 if smoke else recipe["epochs"],
        validation_split=recipe["validation_split"],
        shuffle=recipe["shuffle"],
        verbose=2,
        callbacks=[
            tf.keras.callbacks.ReduceLROnPlateau(**recipe["reduce_lr_on_plateau"]),
            tf.keras.callbacks.EarlyStopping(**recipe["early_stopping"]),
            tf.keras.callbacks.ModelCheckpoint(best, save_best_only=True, save_weights_only=True),
            tf.keras.callbacks.ModelCheckpoint(output_dir / "latest.weights.h5", save_weights_only=True),
            tf.keras.callbacks.CSVLogger(output_dir / "training.csv"),
        ],
    )
    model.load_weights(best)
    temporary = output_dir / "final_tmp.weights.h5"
    final = output_dir / "final.weights.h5"
    model.save_weights(temporary)
    temporary.replace(final)
    return final
