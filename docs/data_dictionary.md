# Data dictionary — ROI80 core record

## WS₂ input

`data/ws2_hole_roi80.h5` contains float64 `data_k` of shape `(6400,63,63)`, original `coor` of shape `(2,6400)`, parent `scan_indices` and `scan_rc`, and `scan_rc_local` of shape `(6400,2)`. Rows follow local row-major scan order. Attributes fix the 80 × 80 local shape, 300 × 300 parent shape, zero-based start `(0,220)`, source MAT basename and parent-input SHA-256. The exporter reads every exported diffraction block back and compares its dtype/bytes with its parent block.

The input has no ePIE object, phase target or complex probe. Every stored detector value is unchanged. Two intensity-ranked channels are constructed only by the archived preprocessing. Stored `coor` remains in the source object-grid convention. See [exact bounds and valid output](roi80.md).

## Full-field context and experimental reference

`expected/ws2_hole_outputs.npz` preserves the archived full AI array (1212 × 1212), ePIE phase (583 × 583), and original native analytical maps (300 × 300). `expected/ws2_hole_aligned_crops.npz` and `expected/crop_registration.csv` preserve the original fixed evaluation crops and transformations. These arrays were produced from the original full acquisition and are supplied as context/expected results, not outputs computed from 6,400 inputs.

`references/ws2_reference.npz` contains the complete native `phase_eval = atan2(Object.imag,Object.real).T` array. The complex Object, saved probe modes and full parent coordinates remain in the optional original full-scan extension. Core reference phase is used only after prediction; the neural path never opens it.

## Optional AuPd training record

`data/aupd_training.h5`, supplied separately, contains 15,000 float64 diffraction/teacher-phase pairs at native 63 × 63 size, plus recipe-reconstructed scan indices and coordinates. Labels remain pre-rotation because the original recipe rotates before cropping the 16 × 16 target. It is not required to run the frozen WS₂ model. The optional archive also contains `references/aupd_reference.npz`; see [training recipe](training_recipe.md).

## File identity

`data/provenance.json` records the original MAT names and SHA-256 values, parent-to-ROI mapping and byte-preserving export. `checksums.json` covers the core candidate; the optional training archive has its own file manifest. No original MAT or personal filesystem path is needed for core inference.
