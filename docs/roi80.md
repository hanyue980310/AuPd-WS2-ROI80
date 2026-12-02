# Fixed WS₂ hole and neighbourhood: 80 × 80 scan

The core record contains exactly 6,400 diffraction patterns from one rectangular region in the original 300 × 300 WS₂ DF0–5 acquisition. No extra diffraction halo is hidden in the package.

| Quantity | Definition |
|---|---|
| Parent scan | 300 rows × 300 columns |
| Selected rows | Zero-based `[0,80)`, or one-based 1–80 |
| Selected columns | Zero-based `[220,300)`, or one-based 221–300 |
| Source position ID | `300 * parent_row + parent_column` |
| Nominal scan step | 0.5 Å; 39.5 Å between first and last scan centers (79 intervals); 40 Å nominal 80-pixel footprint |
| Detector input | Native 63 × 63 float64 values |
| Local assembled canvas | 332 × 332 pixels under the archived stride-4 convention |
| Origin in parent AI canvas | y=0, x=880 |
| Context-complete local comparison | Rows `[0,314)`, columns `[18,332)` |
| Equivalent parent comparison | Rows `[0,314)`, columns `[898,1212)` |

The output uses the archived local prediction and assembly convention. It is not an independent physical calibration of the local output pixel size. `coor` retains raw source object-grid coordinates; it is not reinterpreted as Å.

## Why the outer strip is excluded from exact replay checks

Each 16 × 16 predicted patch is placed at stride 4. At a new cut boundary, 12 canvas pixels can lack contributions from neighbouring scan positions. Fixed Gaussian smoothing with sigma 1.5 and truncate 4 has radius 6. Excluding 18 pixels from each newly cut edge therefore preserves a context-complete interior. The top and right sides coincide with the actual parent acquisition edges and retain the parent's reflection boundary convention. The new left and bottom cut edges are excluded from exact comparison.

The archived 200 × 200 paper comparison uses parent display bounds x=1006, y=56 and the saved AI translation dy=−5.75, dx=2.75. Its complete bilinear-sampling footprint is inside the context-complete local region. Evaluation subtracts the parent canvas origin before sampling; it never resizes the local output to look like a full-field reconstruction and never refits the translation.

## Full-field comparison assets

`expected/ws2_hole_outputs.npz` retains the archived 1212 × 1212 AI map, native 583 × 583 ePIE phase and analytical maps. `references/ws2_reference.npz` retains the complete native ePIE phase array. Complex object and probe modes remain in the optional full-scan extension. These full-field files provide context and numerical comparison. The 6,400-pattern command reconstructs only the local region.

![ROI location in full-field arrays](roi80_location.png)

The preview uses the original array values with a display-only colormap; the ePIE overview is shown on the same 1212-pixel display grid. Numerical files retain their native shapes. The small crop shown below the overviews uses the archived fixed comparison and shows the nanopore and neighbouring lattice.

## Optional wider reproduction

The AuPd 15,000-pair training record is optional for frozen-model testing. The original 90,000-pattern WS₂ release remains available as a separate full-scan extension, with the previously validated analytical-baseline pipeline. Scan-wide Fourier operations in the analytical methods generally change after spatial cropping; the original eight full-scan baseline results are not claimed to be regenerated from this ROI input alone.
