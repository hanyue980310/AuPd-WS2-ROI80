# Scope in the ROI80 package

The baseline scripts and saved coefficients are retained for the **optional original full-scan extension**. Their pinned input remains 90,000 × 63 × 63, with 300 × 300 scan geometry. They deliberately reject the 80 × 80 ROI input rather than silently change a scan-wide Fourier reconstruction and call it the original benchmark. The archived native outputs and fixed crops are supplied for comparison; the previous full-scan release has the actual validated baseline replay.

Use the complete v0.1 full-scan bundle for the commands below. It is independent of running the default 6,400-pattern neural example.

---

# WS₂ hole analytical baselines

Run from the release directory with Python 3.11.

```sh
python scripts/run_baselines.py \
  --data data/ws2_hole.h5 \
  --reference references/ws2_reference.npz \
  --output results/ws2_baselines
```

The full command reconstructs all eight native 300 × 300 maps. The `--condition` option accepts `cbed`, `epie`, or `both`. It defaults to `both` when a reference is supplied and `cbed` otherwise. Use `--methods icom idpc obf ssb wdd` to select a subset. iCoM and iDPC are common to both conditions. The `--validate-only` option checks array structure and, when needed, probe pairing before running the algorithms.

The HDF5 input carries the archived `data_k` values in native frame order and float64 precision. Each analytical method consumes the raster order directly and uses the 0.5 Å scan step. Raw `coor` values are coordinates on the ePIE object grid. The ePIE-informed branches read only the reference coordinates and two complex probe modes. They verify that the reference coordinates match the HDF5 file. An explicit `--condition cbed` run uses the HDF5 input alone.

## Conditions and outputs

| Output in `maps.npz` | Inputs and processing |
| --- | --- |
| `iCoM`, `iDPC` | Full-detector first moment and a circular virtual four-quadrant detector, respectively. iCoM chooses detector-axis order and the sign of the second component by minimizing curl in a fixed frequency band. iDPC reuses that choice. Integrate each by the reflected-gradient Fourier method. |
| `OBF_CB` | Finite-thickness OBF with a single analytical pupil from the same-dataset SSB overlap fit. |
| `OBF_EP` | The same OBF reconstruction using both saved complex ePIE probe modes. The real-space modes are shifted from their array-centered origin before the FFT. Retain their relative powers and normalize the combined pupil power. |
| `SSB_CB`, `WDD_CB` | py4DSTEM 0.14.18 with a single analytical pupil fitted to CBED overlap. The archived SSB overlap calibration selected the relative rotation/transpose and fitted eight polar terms using 64 trotters. The default replay uses that saved calibration for both solvers. |
| `SSB_EP`, `WDD_EP` | py4DSTEM 0.14.18 with a single analytical pupil fitted to the dominant coherent component of the saved ePIE modes. Both use the archived CBED relative rotation and transpose. |

OBF uses an assumed uniform thickness of 100 Å, linear interpolation in the Fourier pupil, both archived finite-thickness sinc factors, and its own continuous scan-to-detector transform estimated from the full-detector CoM. The archived BF disk fit gives center `[29, 31]` in detector `[y, x]` order and radius 9 pixels. At 200 kV and 18.9 mrad convergence semiangle, the provisional BF scale is 2.1 mrad per pixel. The iCoM/iDPC masks use their original detector midpoint `[31, 31]`. The direct solvers use whole detector frames cast to float32, plane CoM fitting, SSB phase compensation, and WDD relative Wiener epsilon 1.0.

The run writes `maps.npz`, `baseline_run.json`, and any complex direct-method objects under `cbed/` and `epie/`. The real SSB/WDD maps use phase unwrapping of the complex objects. These are native maps before figure registration, resampling, crop, and display scaling. The OBF producer's standalone single-overlap SSB diagnostic was excluded from the original paired comparison and is omitted here. Use a separate output directory for each invocation.

The default `--cbed-calibration archived` replays the saved calibration from the same WS₂ CBED scan. It applies the saved polar coefficients and relative rotation/transpose to SSB/WDD and supplies the same polar coefficients to OBF. Use `--cbed-calibration refit` to rerun the historical 64-trotter, same-data SSB overlap fit. py4DSTEM calls scikit-image phase unwrapping inside the overlap fit without an explicit random seed. Different unwrap paths can produce different fitted coefficients, as observed in repeated cropped tests. Use the archived coefficients for numerical comparison with the historical maps. Both calibration modes derive from the WS₂ diffraction; the ePIE-informed condition uses the saved probe.

For a quicker replay of iCoM, iDPC, and both OBF conditions, add `--methods icom idpc obf`. Archived OBF replay uses only NumPy, h5py, and SciPy. The CBED OBF refit mode also needs py4DSTEM.

## Environment and provenance

The local baseline environment used Python 3.11.13, NumPy 1.26.4, h5py 3.16.0, SciPy 1.13.1, scikit-image 0.24.0, and py4DSTEM 0.14.18 with emdfile 0.0.16. The SSB/WDD adapter imports the installed py4DSTEM solver (GPLv3) and records the SHA-256 of its source in `baseline_run.json`. The release contains the project adapters and settings. Install py4DSTEM separately.

The stock CPU solver holds the full scan in memory and creates large temporary complex arrays when ranking trotters. The DF0–5 matrices alone account for approximately 10.65 GiB at that step. Run the direct solver serially with at least this much RAM available to the process plus overhead. A 24 GiB or larger host provides headroom for the stock solver and operating system. Historical direct passes took about 90–103 s each on the local workstation, and the original moments and OBF runs took about 18 s and 12–16 s, respectively. Times depend on memory, CPU and HDF5 layout.

The inspected local py4DSTEM installation also contains later latency-workflow changes. Its direct solver source hash is `73894cbc7f2946900f859e56b4eda354c2c398cb2bb9358654d14cfbae93fa6d`. It reduces the trotter norms in eight-row batches with the same per-trotter expression and includes opt-in scratch storage/transfer branches. This entry point uses in-memory CPU storage. The installed wheel RECORD gives the upstream 0.14.18 direct source hash `2e7452bf644fa5943923bd1e30b1496b3da6e43e52551737faff4164224c04a3`. Runtime results should report the actual hash so tests performed with the local installation are identifiable.

### Optional lower-memory CPU solver

`baselines/py4dstem_0_14_18_memory.patch` is a minimal source diff from the upstream file to the local version used for validation. It reduces the transient memory allocated during trotter ranking and preserves the individual power reductions and full scan. The other additions support the earlier latency workflow. The release runner keeps their scratch and GPU activation attributes unset. The CPU array budget for the major allocations drops to approximately 5.5 GiB with this patch. Actual peak memory depends on other temporary allocations and the environment.

Apply it only in a dedicated baseline virtual environment. With that environment activated and its py4DSTEM 0.14.18 installed, run the following from the release directory. Compare the hashes with the values above before and after applying the patch.

```sh
baseline_patch="$PWD/baselines/py4dstem_0_14_18_memory.patch"
baseline_solver_root=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("py4DSTEM").origin).parent)')
(
  cd "$baseline_solver_root" &&
  shasum -a 256 process/phase/direct_ptychography.py &&
  patch --dry-run -p1 -F 0 -i "$baseline_patch"
)
```

After checking the pre-patch hash and dry run, apply the patch.

```sh
(
  cd "$baseline_solver_root" &&
  patch -p1 -F 0 -i "$baseline_patch" &&
  shasum -a 256 process/phase/direct_ptychography.py
)
```

The diff affects py4DSTEM's GPLv3 solver. Its upstream notice and the separate project status are recorded in `baselines/py4dstem_patch_notice.md`.

The archives are traceable through the following project paths relative to the original research workspace.

- `output/ws2_experimental/df05_baselines.py` produced iCoM/iDPC, `df05_probe_direct.py` produced OBF, and `df05_standard_direct.py` ran the standard SSB/WDD solver.
- `output/ws2_experimental/rebuild_baselines.py` set 64 trotters for the archived CBED fit. `output/ws2_experimental/fig3_illustrator/paired_ws2.py` selected the fitted-pupil conditions, using `output/ws2_experimental/heanp_probe_calibration/audit_pupil.py` for the saved-probe fit.
- `output/ws2_experimental/revision_figures/ws2/` contains the iCoM/iDPC, OBF, and CBED-fitted SSB/WDD archives. `output/ws2_experimental/fig3_illustrator/` contains the ePIE-informed SSB/WDD archives. `output/all_experimental_comparison/prepare_existing.py` records the map labels and original phase-conversion step.
- `configs/baselines/` in this release contains the WS₂ geometry, archived fitted coefficients, input settings, and source SHA-256 records in `ws2_hole_provenance.json`. The archived paired comparison keeps the CBED-fitted and ePIE-informed maps as separate conditions.
