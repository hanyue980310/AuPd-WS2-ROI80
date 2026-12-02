"""py4DSTEM 0.14.18 adapters and the archived one-pupil ePIE fit."""
import gc
from time import perf_counter

import numpy as np


def fit_epie_pupil(probe, config, geometry):
    """Convert the saved coherent modes to polar terms for stock SSB and WDD."""
    from skimage.restoration import unwrap_phase

    settings = config["direct"]["ep_pupil_fit"]
    wavelength = config["wavelength_A"]
    semiangle = config["convergence_semiangle_mrad"]*.001
    pupils = np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(probe, axes=(-2, -1))), axes=(-2, -1)
    )
    radius = geometry["bf_disk_radius_px"]
    cy, cx = geometry["bf_disk_center_yx_px"]
    yy, xx = np.indices(pupils.shape[-2:])
    y, x = (yy-cy)*semiangle/radius, (xx-cx)*semiangle/radius
    alpha, theta = np.hypot(y, x), np.arctan2(x, y)
    inside = alpha < semiangle*settings["aperture_radius_fraction"]
    # Orthogonalize the coherent modes inside the bright-field aperture.
    u, singular, _ = np.linalg.svd(pupils[:, inside], full_matrices=False)
    dominant = np.einsum("m,mij->ij", u[:, 0].conj(), pupils)
    threshold = settings["amplitude_threshold_fraction_of_median"]
    valid = inside & (np.abs(dominant) > threshold*np.median(np.abs(dominant[inside])))
    phase = unwrap_phase(np.ma.array(np.angle(dominant), mask=~valid),
                         rng=settings["unwrap_rng"])
    terms = [np.ones_like(x), y/semiangle, x/semiangle]
    models = config["obf"]["pupil_basis_orders"]
    for m, n in models:
        angular_terms = [np.cos(n*theta), np.sin(n*theta)] if n else [np.ones_like(theta)]
        for angular in angular_terms:
            terms.append(-2*np.pi/wavelength*alpha**(m+1)*angular/(m+1))
    design = np.stack(terms, axis=-1)[valid]
    weights = np.abs(dominant[valid])/np.max(np.abs(dominant[valid]))
    scale = np.linalg.norm(design, axis=0)
    rhs = np.asarray(phase)[valid]*weights
    coeff = np.linalg.lstsq(design/scale*weights[:, None], rhs, rcond=None)[0]/scale
    delta = np.angle(np.exp(1j*(np.angle(dominant[valid])-design@coeff)))
    params = {}
    index = 3
    for m, n in models:
        if n == 0:
            params[f"C{m}{n}"] = float(coeff[index])
            index += 1
        else:
            a, b = coeff[index:index+2]
            params[f"C{m}{n}"] = float(np.hypot(a, b))
            params[f"phi{m}{n}"] = float(np.arctan2(b, a)/n)
            index += 2
    return params, {
        "center_yx": [cy, cx], "radius_px": radius,
        "dominant_coherent_power_inside_aperture": float(singular[0]**2/sum(singular**2)),
        "pupil_phase_residual_rad": float(np.sqrt(np.average(delta**2, weights=weights**2))),
        "tilt_and_piston_removed_for_fit": True,
    }


def _run_solver(data, method, config, geometry, calibration, *, fit, reconstruct):
    import py4DSTEM
    from py4DSTEM.process.phase.direct_ptychography import SSB, WDD

    settings = config["direct"]
    if py4DSTEM.__version__ != settings["py4DSTEM_version"]:
        raise ValueError(
            f"SSB/WDD require py4DSTEM {settings['py4DSTEM_version']} "
            f"(found {py4DSTEM.__version__})."
        )
    start = perf_counter()
    rows, cols = config["scan_shape"]
    # The producer casts one native CBED row at a time to float32 and uses
    # the raster directly. Allocate just one cube for each direct-method pass.
    cube_data = np.empty((rows, cols, *config["detector_shape"]), dtype=np.float32)
    for row in range(rows):
        cube_data[row] = data[row*cols:(row+1)*cols]
    cube = py4DSTEM.DataCube(data=cube_data)
    radius = geometry["bf_disk_radius_px"]
    alpha = config["convergence_semiangle_mrad"]
    step = config["scan_step_A"]
    angular_sampling = alpha/radius
    cube.calibration.set_R_pixel_size(step)
    cube.calibration.set_R_pixel_units("A")
    cube.calibration.set_Q_pixel_size(angular_sampling)
    cube.calibration.set_Q_pixel_units("mrad")
    cls = {"ssb": SSB, "wdd": WDD}[method]
    rec = cls(energy=config["energy_eV"], datacube=cube, semiangle_cutoff=alpha,
              semiangle_cutoff_pixels=radius, polar_parameters=calibration.get("polar_parameters"),
              device=settings["device"], verbose=False)
    rec.preprocess(
        force_scan_sampling=step, force_angular_sampling=angular_sampling,
        force_com_rotation=calibration.get("rotation_deg"),
        force_com_transpose=calibration.get("transpose"),
        fit_function=settings["com_fit_function"],
        shifting_interpolation_order=settings["shifting_interpolation_order"],
        plot_center_of_mass=False, plot_rotation=False, plot_overlap_trotters=False,
        crop_around_bf_disk=settings["crop_around_bf_disk"],
        vectorized_com_calculation=settings["vectorized_com_calculation"],
        in_place_datacube_modification=settings["in_place_datacube_modification"],
    )
    if fit:
        rec.aberration_fit(aberrations_mn=settings["aberrations_mn"],
                           num_trotters=settings["num_trotters"],
                           plot_fitted_fourier_probe=False)
        calibration = {
            "polar_parameters": {key: float(value) for key, value in rec._fitted_polar_parameters.items()},
            "rotation_deg": float(np.degrees(rec._rotation_best_rad)),
            "transpose": bool(rec._rotation_best_transpose),
            "dK_mrad_per_pixel": angular_sampling, "scan_step_A": step,
            "num_trotters": settings["num_trotters"],
            "source": "py4DSTEM aberration fit from experimental CBED overlap",
        }
    image = None
    if reconstruct:
        if method == "ssb":
            rec.reconstruct(phase_compensation=settings["ssb_phase_compensation"],
                            num_jobs=settings["num_jobs"], progress_bar=False)
        else:
            rec.reconstruct(relative_wiener_epsilon=settings["wdd_relative_wiener_epsilon"],
                            num_jobs=settings["num_jobs"], progress_bar=False)
        image = np.asarray(rec.object)
        if image.shape != (rows, cols) or not np.isfinite(image).all() or not image.std() > 0:
            raise ValueError(f"{method} returned an invalid image.")
    del rec, cube, cube_data
    gc.collect()
    print(f"{method.upper()} {'reconstruction' if reconstruct else 'calibration'}: "
          f"{perf_counter()-start:.2f} s", flush=True)
    return image, calibration


def reconstruct_direct(data, methods, config, geometry, calibration=None):
    """A missing calibration requests the original CBED-only SSB overlap fit."""
    images = {}
    if calibration is None or "ssb" in methods:
        image, calibration = _run_solver(
            data, "ssb", config, geometry, calibration or {},
            fit=calibration is None, reconstruct="ssb" in methods,
        )
        if image is not None:
            images["ssb"] = image
    if "wdd" in methods:
        images["wdd"], _ = _run_solver(
            data, "wdd", config, geometry, calibration, fit=False, reconstruct=True
        )
    return images, calibration
