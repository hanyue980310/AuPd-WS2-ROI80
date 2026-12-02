"""Finite-thickness OBF used by df05_probe_direct.py."""
import numpy as np
from scipy.fft import fft2, fftshift, ifft2, ifftshift
from scipy.ndimage import map_coordinates


def detector_transform(moments, step, fit_band):
    k = np.fft.fftfreq(moments.shape[0], step)
    ky, kx = k[:, None], k[None, :]
    radial = np.hypot(ky, kx)
    band = (radial >= fit_band[0]) & (radial <= fit_band[1])
    candidates = []
    for transpose in (False, True):
        gy, gx = fft2(moments[..., ::-1] if transpose else moments, axes=(0, 1)).transpose(2, 0, 1)
        a, b = (kx*gy-ky*gx)[band], (kx*gx+ky*gy)[band]
        cov = np.array([[np.vdot(a, a).real, np.vdot(a, b).real],
                        [np.vdot(b, a).real, np.vdot(b, b).real]])
        values, vectors = np.linalg.eigh(cov)
        c, s = vectors[:, 0]
        if c < 0:
            c, s = -c, -s
        rotation = np.array([[c, s], [-s, c]])
        if transpose:
            rotation = rotation[:, ::-1]
        candidates.append((float(values[0]/values.sum()), transpose, np.degrees(np.arctan2(s, c)), rotation.T))
    return min(candidates, key=lambda item: item[0])


def analytical_pupil(dy, dx, radius, alpha_mrad, wavelength, polars, orders):
    alpha = np.hypot(dy, dx) * alpha_mrad*.001/radius
    theta = np.arctan2(dx, dy)
    path = np.zeros_like(alpha)
    for m, n in orders:
        coefficient = polars[f"C{m}{n}"]
        angular = np.cos(n*(theta-polars[f"phi{m}{n}"])) if n else 1.
        path += coefficient*alpha**(m+1)*angular/(m+1)
    return (np.exp(-2j*np.pi*path/wavelength)*(np.hypot(dy, dx) <= radius))[None]


def reconstruct_obf(data, moments, config, geometry, pupils):
    """Reconstruct one or both conditions while sharing the unchanged scan FFT."""
    settings = config["obf"]
    side = config["scan_shape"][0]
    step = config["scan_step_A"]
    alpha = config["convergence_semiangle_mrad"]
    wavelength = config["wavelength_A"]
    cy, cx = geometry["bf_disk_center_yx_px"]
    radius = geometry["bf_disk_radius_px"]
    dk = alpha*.001/(wavelength*radius)
    curl, transpose, angle, scan_to_detector = detector_transform(
        moments[..., :2], step, settings["orientation_fit_band_cycles_per_A"]
    )
    yy, xx = np.indices(tuple(config["detector_shape"]))
    ky, kx = np.where((yy-cy)**2+(xx-cx)**2 <= radius**2)
    intensities = np.empty((len(data), len(ky)), dtype=np.float32)
    chunk_size = settings["chunk_frames"]
    for i in range(0, len(data), chunk_size):
        block = data[i:i+chunk_size]
        intensities[i:i+len(block)] = block[:, ky, kx]
    spectra = fftshift(
        fft2(intensities.reshape(side, side, -1), axes=(0, 1),
             workers=settings["scan_fft_workers"]), axes=(0, 1)
    )
    del intensities
    k = fftshift(np.fft.fftfreq(side, step))
    row_block = settings["scan_frequency_block_rows"]
    gamma = settings["thickness_A"] * wavelength
    maps = {}
    for condition, pupil_source in pupils.items():
        if condition == "cbed":
            pupil_full = analytical_pupil(
                yy-cy, xx-cx, radius, alpha, wavelength, pupil_source,
                settings["pupil_basis_orders"]
            )
        else:
            pupil_full = fftshift(
                fft2(ifftshift(pupil_source, axes=(-2, -1)), axes=(-2, -1)), axes=(-2, -1)
            )
        pupil_full /= np.sqrt(np.sum(np.abs(pupil_full)**2))
        pupil = pupil_full[:, ky, kx]
        obf = np.zeros((side, side), dtype=np.complex128)
        power = np.zeros((side, side))
        for start_y in range(0, side, row_block):
            sl = slice(start_y, min(side, start_y+row_block))
            sy, sx = np.meshgrid(k[sl], k, indexing="ij")
            dy, dx = np.einsum("ij,jkl->ikl", scan_to_detector, np.stack([sy, sx]))/dk
            y_minus, x_minus = ky-dy[..., None], kx-dx[..., None]
            y_plus, x_plus = ky+dy[..., None], kx+dx[..., None]
            inside_minus = (y_minus-cy)**2+(x_minus-cx)**2 <= radius**2
            inside_plus = (y_plus-cy)**2+(x_plus-cx)**2 <= radius**2
            neg = np.stack([y_minus, x_minus])
            pos = np.stack([y_plus, x_plus])
            # Retain the two finite-thickness sinc factors in the archived contraction.
            k_dot_q = dk**2 * ((ky-cy)*dy[..., None] + (kx-cx)*dx[..., None])
            half_q_squared = (sy**2 + sx**2)[..., None] / 2
            left_weight = np.sinc(gamma * (k_dot_q - half_q_squared))
            right_weight = np.sinc(-gamma * (k_dot_q + half_q_squared))
            weight = np.zeros(inside_minus.shape, dtype=np.complex64)
            for mode, central in zip(pupil_full, pupil):
                order = settings["interpolation_order"]
                minus = central.conj()*map_coordinates(mode, neg, order=order)*inside_minus
                plus = central*map_coordinates(mode, pos, order=order).conj()*inside_plus
                weight += left_weight*minus - right_weight*plus
            obf[sl] = np.sum(spectra[sl]*weight.conj(), axis=-1)
            power[sl] = np.sum(np.abs(weight)**2, axis=-1)
        valid = power > power.max()*settings["power_floor_fraction"]
        obf[valid] /= np.sqrt(power[valid])
        obf[~valid] = 0
        obf[side//2, side//2] = 0
        maps[condition] = ifft2(ifftshift(obf)).imag
    return maps, {
        "dK_cycles_per_A": dk, "fitted_axis_transpose": transpose,
        "fitted_rotation_deg": float(angle), "scan_to_detector_yx": scan_to_detector.tolist(),
        "curl_fraction": curl,
    }
