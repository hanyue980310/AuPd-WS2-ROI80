# AuPd-to-WS₂: 80 × 80 hole-region reproduction

This author-review candidate reconstructs the WS₂ nanopore and neighbouring lattice from **6,400 diffraction patterns**, using the original frozen experimental AuPd-trained checkpoint. It retains the original full-field AI/ePIE phase arrays for location and numerical comparison. The default input is an 80 × 80 subset of the 300 × 300 acquisition; the local command does not regenerate the entire parent field.

**Status:** locally validated candidate 0.2.0, not publicly released. Public code/data identifiers and code/data/weight licences remain pending. No new licence is granted here. See [licence status](LICENSE_STATUS.md).

## Default data and exact location

The WS₂ input is `data/ws2_hole_roi80.h5`: 6,400 native 63 × 63 float64 patterns, **44,893,130 bytes**. On the parent 300 × 300 scan it contains one-based rows 1–80 and columns 221–300 (zero-based rows `[0,80)`, columns `[220,300)`). Original position IDs and raw coordinates are preserved. The input contains no reference phase or complex probe.

The core also includes the frozen checkpoint, preprocessing/inference/assembly/evaluation code, complete archived AI/ePIE phase maps and fixed comparison settings. Read the [ROI definition and boundary rules](docs/roi80.md) and [data dictionary](docs/data_dictionary.md).

![WS₂ hole ROI and full-field context](docs/roi80_location.png)

## Run the frozen model

From the repository root, run the commands below. The three included data parts restore the original HDF5 input byte for byte. All files needed for the default inference and evaluation are included.

The recorded environment is Python 3.11 on Apple Silicon with TensorFlow CPU. A fresh installation of the pinned inference dependencies passed the 6,400-frame replay and evaluation. The suite ran 37 tests with one optional training-data check skipped.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install setuptools==84.2.1 wheel==0.48.0
python -m pip install -r environment/inference-pins.txt
python -m pip install --no-deps --no-build-isolation .
python scripts/restore_roi80.py
python scripts/verify_files.py
python scripts/run_tests.py
python scripts/reproduce_ws2.py --output results/ws2_roi80_prediction.npz
python scripts/evaluate.py --prediction results/ws2_roi80_prediction.npz
```

The output is a 332 × 332 local canvas in the archived structural-phase convention. Its parent canvas origin is y=0, x=880. The model sees only preprocessed diffraction; coordinates are used by assembly. Weights remain unchanged. Missing/different weights are an error, never a reason to start training. `--limit` is diagnostic partial inference and cannot pass completed-ROI evaluation.

Patch overlap and Gaussian smoothing at newly cut boundaries have incomplete context. Exact replay checks therefore use local rows `[0,314)` and columns `[18,332)`. The archived 200 × 200 paper comparison lies inside this region. The evaluator uses the saved translation and parent origin; it does not resize the local output into a full field or refit alignment. The context-complete interior is bitwise equal to the archived parent, maximum absolute difference 0; fixed-ROI SSIM is 0.7574971255720346 and Pearson 0.7829627419660204. These are descriptive ePIE-reference agreement, not independent ground-truth phase accuracy.

The test suite ran 37 tests, 36 passed and one optional real-AuPd-training check skipped. [Validation reports](docs/verification/README.md) distinguish core results from inherited full-scan results. The source can be invoked from another working directory; configurations and weights resolve relative to the extracted project.

## Optional training record

Download the [complete AuPd training set](https://github.com/hanyue980310/AuPd-WS2-ROI80/releases/download/aupd-training-v1/AuPd_training_optional_ROI80_20261202.zip) into the repository root. It includes all 15,000 selected CBED patterns and their corresponding ePIE phase patches in the same indexed HDF5 file, plus the full reference archive. Extract and verify from the repository root:

```sh
unzip -j -o AuPd_training_optional_ROI80_20261202.zip '*/aupd_training.h5' -d data
unzip -j -o AuPd_training_optional_ROI80_20261202.zip '*/aupd_reference.npz' -d references
python scripts/verify_files.py --manifest optional_training_checksums.json
python scripts/train.py --data data/aupd_training.h5 --output-dir runs/aupd-smoke --smoke
```

The record contains 15,000 native training pairs and pre-rotation 63 × 63 teacher phases. Indices are recipe-reconstructed from the archived seed 42 recipe, not a recovered historical index archive. The augmented-entry validation shares source positions with fitting and is not a spatially independent test. The archived executable recipe uses MAE plus paired rotational augmentation; it has no separate rotation-consistency loss. Methods and Fig. 1c describe this archived objective. Full three-epoch retraining has not been run. See [training recipe](docs/training_recipe.md).

## Optional full-scan analytical reproduction

The retained 0.1 full-scan extension contains all 90,000 WS₂ patterns, 15,000 AuPd pairs and the previously validated five analytical methods/eight native output maps. Its archives unpack into a separate `reproduction/` tree. Use that extension and its README to reproduce the original scan-wide benchmarks. The analytical scripts and configurations are also retained here for inspection/use with the full input; they deliberately reject the cropped 6,400-frame input under the original full-scan configuration.

A smaller input changes scan-wide Fourier operations and boundary conditions. This ROI release therefore reproduces the local neural result, while full-field baseline arrays provide comparison and the full-scan extension supplies their exact executable reproduction path. See [baseline information conditions](docs/baseline_conditions.md).

## Source and attribution

Experimental data and ePIE references were supplied by **Prof. Chen and the collaborating experimental team**. The original MAT names and complete source fingerprints are recorded in `data/provenance.json`. These are archived binned 63 × 63 arrays, not unprocessed 512 × 512 detector frames. Values are preserved without an added square/square-root transformation. Complex objects and probe modes remain in the optional full-scan extension and are not included in the core neural input.

The experimental checkpoint, buffer20 assessment model and synthetic model remain distinct. This package does not claim to reproduce every experiment in the paper. The original full-scan release, source MAT files, manuscript and figures are preserved.
