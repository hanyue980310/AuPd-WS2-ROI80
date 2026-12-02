"""Archive iCoM and virtual four-quadrant iDPC (df05_baselines.py)."""
import numpy as np


def detector_moments(data, scan_shape, settings):
    y, x = np.indices(data.shape[1:], dtype=float)
    cy, cx = settings["detector_center_yx_px"]
    y, x = y - cy, x - cx
    disk = x*x + y*y <= settings["quadrant_radius_px"]**2
    weights = np.stack([y, x, np.sign(y)*disk, np.sign(x)*disk, disk]).reshape(5, -1).T
    moments = np.empty((len(data), 4))
    chunk_size = settings["chunk_frames"]
    floor = settings["denominator_minimum"]
    for i in range(0, len(data), chunk_size):
        frames = data[i:i+chunk_size].reshape(-1, y.size)
        signals = frames @ weights
        moments[i:i+len(frames), :2] = signals[:, :2] / np.maximum(
            frames.sum(axis=1, keepdims=True), floor
        )
        moments[i:i+len(frames), 2:] = signals[:, 2:4] / np.maximum(signals[:, 4:], floor)
    return moments.reshape(*scan_shape, 4)


def integrate(vectors, step, band, transform=None):
    # Reflection pads the scalar field. Its normal derivatives flip at the reflection.
    side = vectors.shape[0]
    k = 2 * np.pi * np.fft.fftfreq(side, step)
    ky, kx = k[:, None], k[None, :]
    denom = kx**2 + ky**2
    denom[0, 0] = 1
    fields = [np.fft.fft2(vectors[:, :, i] - vectors[:, :, i].mean()) for i in range(2)]
    fit_band = (denom > (2*np.pi*band[0])**2) & (denom < (2*np.pi*band[1])**2)
    candidates = []
    for order in ((0, 1), (1, 0)):
        for sign in (1, -1):
            gy, gx = fields[order[0]], sign * fields[order[1]]
            curl = kx*gy - ky*gx
            total = denom * (abs(gy)**2 + abs(gx)**2)
            fraction = np.sum(abs(curl[fit_band])**2)/np.sum(total[fit_band])
            candidates.append((float(fraction), order, sign))
    if transform is None:
        curl, order, sign = min(candidates)
    else:
        curl, order, sign = next(c for c in candidates if (c[1], c[2]) == transform)
    gy_native = vectors[:, :, order[0]]
    gx_native = sign*vectors[:, :, order[1]]
    gy_native, gx_native = gy_native-gy_native.mean(), gx_native-gx_native.mean()

    def reflect_gradient(field, axis):
        top = np.concatenate([field, field[:, ::-1] * (-1 if axis == 1 else 1)], axis=1)
        return np.concatenate([top, top[::-1] * (-1 if axis == 0 else 1)], axis=0)

    gy = np.fft.fft2(reflect_gradient(gy_native, 0))
    gx = np.fft.fft2(reflect_gradient(gx_native, 1))
    k = 2*np.pi*np.fft.fftfreq(2*side, step)
    ky, kx = k[:, None], k[None, :]
    denom = kx*kx+ky*ky
    denom[0, 0] = np.inf
    scalar = np.fft.ifft2(-1j*(ky*gy+kx*gx)/denom).real[:side, :side]
    return scalar, curl, order, sign


def reconstruct_moments(moments, config):
    band = config["moments"]["orientation_fit_band_cycles_per_A"]
    step = config["scan_step_A"]
    icom, curl, order, sign = integrate(moments[..., :2], step, band)
    idpc, dpc_curl, _, _ = integrate(moments[..., 2:], step, band, (order, sign))
    return {"iCoM": icom, "iDPC": idpc}, {
        "detector_axis_order": order, "second_component_sign": sign,
        "icom_curl_fraction": curl, "idpc_curl_fraction": dpc_curl,
    }
