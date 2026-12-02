#!/usr/bin/env python3
"""Generate the native analytical WS2 hole maps using the archived conditions."""
import argparse
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys
from time import perf_counter

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.direct import fit_epie_pupil, reconstruct_direct
from baselines.moments import detector_moments, reconstruct_moments

METHODS = ("icom", "idpc", "obf", "ssb", "wdd")
PHYSICAL = {"obf", "ssb", "wdd"}
SUFFIX = {"cbed": "CB", "epie": "EP"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="released WS2 HDF5 input")
    parser.add_argument("--reference", type=Path, help="released ePIE reference NPZ")
    parser.add_argument("--output", required=True, type=Path, help="output directory")
    parser.add_argument("--condition", choices=("cbed", "epie", "both"),
                        help="defaults to both with --reference, otherwise cbed")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--cbed-calibration", choices=("archived", "refit"), default="archived",
                        help="replay the archived CBED fit (default) or refit from these CBEDs")
    parser.add_argument("--validate-only", action="store_true",
                        help="check the input structure and probe pairing, then exit")
    args = parser.parse_args()
    args.methods = set(args.methods)
    if args.condition is None:
        args.condition = "both" if args.reference else "cbed"
    args.conditions = ("cbed", "epie") if args.condition == "both" else (args.condition,)
    if "epie" in args.conditions and args.methods & PHYSICAL and args.reference is None:
        parser.error("--reference is required for ePIE-informed OBF, SSB or WDD")
    return parser, args


def load_config(name):
    path = ROOT / "configs" / "baselines" / f"ws2_hole{name}.json"
    return json.loads(path.read_text())


def validate_data(file, config):
    positions = int(np.prod(config["scan_shape"]))
    shape = (positions, *config["detector_shape"])
    data = file.get("data_k")
    if not isinstance(data, h5py.Dataset) or data.shape != shape:
        raise ValueError(f"data_k must have shape {shape}.")
    if data.dtype.kind != "f" or data.dtype.itemsize != np.dtype(config["data_k_dtype"]).itemsize:
        raise ValueError("data_k must be float64.")
    coordinates = file.get("coor")
    if not isinstance(coordinates, h5py.Dataset) or coordinates.shape != (2, positions):
        raise ValueError(f"coor must have shape (2, {positions}).")
    if coordinates.dtype.kind not in "fiu" or not np.isfinite(coordinates[:]).all():
        raise ValueError("coor must contain finite real coordinates.")
    return data, coordinates


def load_reference(path, coordinates, config):
    with np.load(path, allow_pickle=False) as file:
        shape = (config["obf"]["ep_pupil_modes"], *config["detector_shape"])
        probe = file.get("probe")
        if (probe is None or probe.shape != shape or not np.iscomplexobj(probe)
                or not np.isfinite(probe).all() or not np.any(probe)):
            raise ValueError(f"Reference must contain two complex probe modes of shape {shape}.")
        reference_coordinates = file.get("coor")
        if reference_coordinates is None or not np.array_equal(coordinates[:], reference_coordinates):
            raise ValueError("Reference and HDF5 coordinates do not match.")
    return probe


def run(data, probe, args, config, geometry, metadata):
    maps = {}
    direct_objects = {}
    direct_methods = args.methods & {"ssb", "wdd"}
    calibrations = {}
    if args.methods & {"icom", "idpc", "obf"}:
        moments = detector_moments(data, config["scan_shape"], config["moments"])
        if args.methods & {"icom", "idpc"}:
            moment_maps, metadata["moments"] = reconstruct_moments(moments, config)
            maps.update({key: value for key, value in moment_maps.items() if key.lower() in args.methods})
    if args.methods & PHYSICAL and "cbed" in args.conditions:
        if args.cbed_calibration == "archived":
            calibration = load_config("_cbed_calibration")
            calibrations["cbed"] = calibration
            if direct_methods:
                print("CBED-fitted direct reconstruction (archived fit)", flush=True)
                direct_objects["cbed"], _ = reconstruct_direct(
                    data, direct_methods, config, geometry, calibration
                )
        else:
            print("CBED-fitted direct calibration (new fit)", flush=True)
            direct_objects["cbed"], calibrations["cbed"] = reconstruct_direct(
                data, direct_methods, config, geometry
            )
    if direct_methods and "epie" in args.conditions:
        polars, diagnostics = fit_epie_pupil(probe, config, geometry)
        cbed_geometry = load_config("_cbed_calibration")
        epie = {key: cbed_geometry[key] for key in (
            "rotation_deg", "transpose", "scan_step_A", "dK_mrad_per_pixel"
        )}
        epie.update(polar_parameters=polars, pupil_diagnostic=diagnostics,
                    source="dominant coherent mode fitted to saved ePIE pupil")
        print("ePIE-informed direct reconstruction", flush=True)
        direct_objects["epie"], calibrations["epie"] = reconstruct_direct(
            data, direct_methods, config, geometry, epie
        )
    if direct_methods:
        from skimage.restoration import unwrap_phase

        for condition, objects in direct_objects.items():
            for method, image in objects.items():
                maps[f"{method.upper()}_{SUFFIX[condition]}"] = unwrap_phase(
                    np.angle(image), rng=0
                ) if np.iscomplexobj(image) else image
    if "obf" in args.methods:
        from baselines.obf import reconstruct_obf

        pupils = {}
        if "cbed" in args.conditions:
            pupils["cbed"] = calibrations["cbed"]["polar_parameters"]
        if "epie" in args.conditions:
            pupils["epie"] = probe
        print("Finite-thickness OBF", flush=True)
        obf_maps, metadata["obf_geometry"] = reconstruct_obf(data, moments, config, geometry, pupils)
        metadata["obf_modes"] = {
            condition: config["obf"]["cb_pupil_modes"] if condition == "cbed" else len(probe)
            for condition in obf_maps
        }
        maps.update({f"OBF_{SUFFIX[condition]}": image for condition, image in obf_maps.items()})

    metadata["direct_calibration"] = calibrations
    for label, image in maps.items():
        if (image.shape != tuple(config["scan_shape"]) or not np.isfinite(image).all()
                or not image.std() > 0):
            raise ValueError(f"{label} returned an invalid image.")
    return maps, direct_objects


def main():
    parser, args = parse_args()
    config = load_config("")
    geometry = load_config("_bf_geometry")
    metadata = {
        "input": args.data.name, "config": config, "bf_geometry": geometry,
        "calibration_provenance": load_config("_provenance"),
        "methods": sorted(args.methods), "conditions": list(args.conditions),
        "cbed_calibration_mode": args.cbed_calibration,
    }
    start = perf_counter()
    try:
        with h5py.File(args.data, "r") as file:
            data, coordinates = validate_data(file, config)
            probe = None
            if "epie" in args.conditions and args.methods & PHYSICAL:
                probe = load_reference(args.reference, coordinates, config)
                metadata["reference"] = args.reference.name
            if args.validate_only:
                print("WS2 input structure and selected reference pairing validated.")
                return
            dependencies = ["numpy", "h5py"]
            if "obf" in args.methods:
                dependencies.append("scipy")
            if args.methods & {"ssb", "wdd"}:
                dependencies.append("scikit-image")
            needs_py4 = bool(args.methods & {"ssb", "wdd"}) or (
                "obf" in args.methods and "cbed" in args.conditions and args.cbed_calibration == "refit"
            )
            if needs_py4:
                dependencies.extend(("py4DSTEM", "emdfile"))
            metadata["dependency_versions"] = {package: version(package) for package in dependencies}
            maps, objects = run(data, probe, args, config, geometry, metadata)
            if needs_py4:
                from py4DSTEM.process.phase import direct_ptychography

                solver_source = Path(direct_ptychography.__file__).read_bytes()
                metadata["py4dstem_direct_source_sha256"] = sha256(solver_source).hexdigest()
        args.output.mkdir(parents=True, exist_ok=True)
        for condition, raw in objects.items():
            if raw:
                folder = args.output / condition
                folder.mkdir(exist_ok=True)
                for method, image in raw.items():
                    np.save(folder / f"{method}_object.npy", image)
        np.savez_compressed(args.output / "maps.npz", **maps)
        metadata["maps"] = sorted(maps)
        metadata["wall_seconds"] = perf_counter()-start
        (args.output / "baseline_run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, PackageNotFoundError) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(maps)} maps to {args.output / 'maps.npz'}")


if __name__ == "__main__":
    main()
