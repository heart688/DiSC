"""Encode a group-mean timeline and restore the training tensors from its two files."""

import re

import numpy as np

from . import climate, traffic
from .common import atomic_path, blob_sha


def forecast_dates(windows, retained):
    dates = np.rint(np.linspace(0, windows - 1, retained)).astype(np.int64)
    if len(np.unique(dates)) != retained:
        raise ValueError("Retained dates must be distinct")
    return dates


def unpack_base(blob):
    if blob.startswith(climate.MAGIC):
        series, weights, header = climate.decode_base(blob)
        dates = np.asarray(header["starts"], dtype=np.int64)
        means, scales = header["scaler_mean"], header["scaler_std"]
    elif blob.startswith(traffic.MAGIC):
        header = traffic.read_header(blob)
        rule = re.fullmatch(r"rint\(linspace\(0,(\d+),(\d+)\)\)", header["start_rule"])
        if rule is None or int(rule[1]) != header["T"] - 24:
            raise ValueError("Unsupported traffic window calendar")
        dates = forecast_dates(int(rule[1]) + 1, int(rule[2]))
        series, weights, header = traffic.decode_base(blob, dates)
        series = series[..., None]
        means, scales = [header["scaler_mean"]], [header["scaler_std"]]
    else:
        raise ValueError("Unrecognized DiSC base format")
    index = dates[:, None] + np.arange(24)
    normalized = np.asarray((series[index] - means) / scales, dtype="<f4")
    return normalized, weights.reshape(1, 1, -1), dates


def restore(base, patch):
    normalized, weights, _ = unpack_base(base)
    short_y = normalized[:, 12:, :, 0].copy()
    decoder = climate.restore_patch if base.startswith(climate.MAGIC) else traffic.restore_patch
    y = decoder(patch, short_y, blob_sha(base))
    return {"x": normalized[:, :12].copy(), "y": y, "w": weights.copy()}


def write_package(folder, domain, family, series, population, pairs, dates, means, scales):
    if family == "traffic":
        base_path, patch_path = folder / "base.st187", folder / "target.st235"
        base = traffic.encode(domain, series[..., 0], population, pairs, float(means[0]), float(scales[0]), dates)
        encode_patch, restore_patch = traffic.make_patch, traffic.restore_patch
    else:
        base_path, patch_path = folder / "base.st263", folder / "target.st263"
        base = climate.pack_base(series, population, pairs, dates, means, scales)
        encode_patch, restore_patch = climate.make_patch, climate.restore_patch

    normalized, weights, restored_dates = unpack_base(base)
    if not (np.array_equal(weights.ravel(), population) and np.array_equal(restored_dates, dates)):
        raise ValueError("Decoded group populations or dates differ from the build")
    short_y = normalized[:, 12:, :, 0].copy()
    y_index = dates[:, None] + np.arange(12, 24)
    true_y = np.asarray((series[y_index, :, 0] - means[0]) / scales[0], dtype="<f4")
    base_sha = blob_sha(base)
    patch = encode_patch(short_y, true_y, base_sha)
    restored_y = restore_patch(patch, short_y, base_sha)
    if not np.array_equal(restored_y.view("<u4"), true_y.view("<u4")):
        raise ValueError("Target correction must preserve the float32 labels bit for bit")
    for path, data in ((base_path, base), (patch_path, patch)):
        with atomic_path(path) as temporary:
            temporary.write_bytes(data)
    return (base_path, patch_path), {"x": normalized[:, :12].copy(), "y": restored_y, "w": weights.copy()}
