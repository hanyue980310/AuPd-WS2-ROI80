# Experimental AuPd training recipe

The experimental MRDM graph and training recipe come from the archived
`model_notebook.py` and `run.py`. The release separates model construction,
fitting, and inference. The frozen checkpoint can be used immediately for
WS₂ inference. Training creates new AuPd weights under a separately specified
output directory.

## AuPd input and selection

`data/aupd_training.h5` contains 15,000 paired 63 × 63 float64 `data_k` and
`teacher_phase` arrays plus the integer `scan_indices` in their selected order.
The teacher phase is computed as `arctan2(imag, real)` from the original
ePIE-derived object patches before rotation. Chen supplied the experimental
data and ePIE reference.

The scan IDs are **recipe-reconstructed** from
`RandomState(42).choice(160000, 15000, replace=False)`. The original selected
index file was unavailable. The training entry point checks that the input
rows carry the reconstructed scan IDs in that exact order.

## Augmentation and split

The first block retains the 15,000 unrotated pairs. The same NumPy RNG stream
used for selection then draws four blocks of 15,000 angles, one angle per
pair in each block. Angles are uniform between −180° and 180°. SciPy rotates
both 63 × 63 arrays at each position using the same angle and
`reshape=False, order=1, mode="reflect"`. The diffraction array is
preprocessed after rotation and the phase target is cropped at `[23:39, 23:39]`.
The resulting input is 32 × 32 × 2 and the training target is 16 × 16.

A separate `RandomState(42)` consumes the last historical diagnostic draw
`choice(90000, size=5, replace=False)` before permuting the 75,000 augmented
entries via `choice(75000, 75000, replace=False)`. This RNG step uses the
number of positions only. The training CLI reads only the AuPd HDF5.
Keras fits on the first 67,500 entries and validates on the last 7,500,
using `validation_split=0.1`. Rotations of a scan position can occur in both
sets. This validation is at the augmented-entry level.

## Fitting

The archived recipe fits for three epochs at batch size 32, with Keras
training shuffle enabled, Adam at 0.0001, and mean absolute error as both
loss and metric. The executable archived model has the domain attention
entropy coefficient set to zero. Paired rotations augment the supervised
examples, and the archived compile path uses MAE as its sole loss.

The callbacks reduce learning rate on a validation-loss plateau with factor
0.2, patience 3, and minimum learning rate 0.000001. Early stopping uses
patience 5 and restores the best model weights. Fitting writes the best and
latest epoch weights and `training.csv`. It then reloads the best weights
and saves them as the new run's `final.weights.h5`.

```sh
python scripts/train.py --data data/aupd_training.h5 --output-dir runs/aupd
python scripts/train.py --data data/aupd_training.h5 --output-dir runs/aupd-smoke --smoke
```

The smoke mode fits one epoch on 35 augmented entries from the first seven
real AuPd pairs. It exercises training, validation, and checkpoint writing.
The CLI defaults to the archived CPU settings of six intra-op and two
inter-op TensorFlow threads. Pass `--allow-gpu` to let TensorFlow select
its devices.

Each run saves `recipe_reconstructed.npz` with the scan IDs, four angle
draws, full-recipe augmented entry IDs in the applied order, split index,
and smoke indicator. An augmented entry ID is `15000 * repeat + row`,
where `repeat=0` denotes the unrotated original. A new training run starts
with fresh initialization, and weights can vary with initialization and
runtime. The archived script seeded NumPy and TensorFlow after model
construction. Frozen-checkpoint reproduction uses the supplied checkpoint.

Training holds about 659 MiB of prepared NumPy input and target arrays at
the full 75,000-entry size. TensorFlow also allocates working memory while
fitting.
