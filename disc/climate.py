"""Gridded DARE and the gridded base and target bitstreams."""

import hashlib
import json
import struct
import zlib

import numpy as np

from .lifting import inverse, transform


MAGIC = b"ST263v1\0"
PATCH_MAGIC = b"ST263Y1\0"
WIDTH = 24
TARGET = 0
J = -10


def split_centroids(features, membership, k):
    return np.stack([features[membership == i].mean(axis=0, dtype=np.float64) for i in range(k)])


def directed_groups(physical, labels, slots, dates, target_std):
    mid = len(physical) // 2
    early = dates[dates + WIDTH <= mid]
    late = dates[dates >= mid]
    counts = np.bincount(labels, minlength=slots)
    def increments(starts):
        future = physical[starts[:, None] + np.arange(12, WIDTH), :, TARGET]
        anchor = physical[starts + 11, :, TARGET][:, None, :]
        return ((future.astype(np.float64) - anchor) / target_std).transpose(2, 0, 1).reshape(len(labels), -1)
    first, second = increments(early), increments(late)
    c0, c1 = (split_centroids(a, labels, slots) for a in (first, second))
    ss = np.square(c0).sum(axis=1)
    distances = np.maximum(ss[:, None] + ss[None, :] - 2 * c0 @ c0.T, 0)
    np.fill_diagonal(distances, np.inf)
    nearest = distances.argmin(axis=1)
    merge_pairs = sorted({tuple(sorted((i, int(v)))) for i, v in enumerate(nearest)})
    split = {}
    for i in range(slots):
        candidates = np.flatnonzero(labels == i)
        if len(candidates) < 4:
            continue
        obs = first[candidates]
        u, s, vt = np.linalg.svd(obs - obs.mean(axis=0), full_matrices=False)
        sign = 1 if vt[0, np.argmax(np.abs(vt[0]))] >= 0 else -1
        order = np.lexsort((candidates, u[:, 0] * s[0] * sign))
        a, b = np.split(candidates[order], [len(candidates) // 2])
        mass = len(a) * len(b) / len(candidates)
        gain = tuple(float(mass * np.square(z[a].mean(axis=0) - z[b].mean(axis=0)).mean()) for z in (first, second))
        split[i] = a, b, gain
    merges = {}
    for a,b in merge_pairs:
        mass = int(counts[a]) * int(counts[b]) / (counts[a] + counts[b])
        merges[a,b] = tuple(float(mass * np.square(c[a] - c[b]).mean()) for c in (c0, c1))
    used = set()
    result = labels.copy()
    actions = []
    children = []
    cap = round(.025 * slots)
    for _ in range(cap):
        best = None
        for parent, (_, _, gain) in split.items():
            if parent in used:
                continue
            for (a,b), loss in merges.items():
                if parent in (a,b) or a in used or b in used:
                    continue
                net = [x-y for x,y in zip(gain, loss)]
                strength = min(net)
                if strength > 0 and (best is None or strength > best[0] + 1e-14):
                    best = strength, parent, a, b, net
        if best is None:
            break
        _, parent, a, b, net = best
        triplet = split[parent]
        result[labels == b] = a
        result[triplet[0]], result[triplet[1]] = parent, b
        used.update((parent, a, b))
        children.append(sorted((parent, b)))
        actions.append({"split_parent": parent, "merge_pair": [a,b], "net_two_halves": net})
    assert set(np.unique(result)) == set(range(slots))
    return result, children, {"requested_cap": cap, "actions": actions, "pure_early_windows": len(early), "pure_late_windows": len(late)}


def pack_base(series, w, pairs, dates, mean, std):
    bounds = np.r_[0, dates + 12, len(series)]
    assert np.all(np.diff(bounds) > 0)
    features = series.shape[-1]
    bodies = []
    for channel in range(features):
        fitted = series[..., channel].copy()
        for a, b in pairs:
            u, v = series[:, a, channel], series[:, b, channel]
            wa, wb = float(w[a]), float(w[b])
            fitted[:, a], fitted[:, b] = (wa*u + wb*v)/(wa+wb), np.sqrt(wa*wb)*(u-v)/(wa+wb)
        lo, hi = transform(fitted, bounds)
        step = float(std[channel]) * 2 ** (J / 4.)
        q = np.concatenate([np.rint(v.T.ravel() / step).astype("<i4") for v in (lo, hi)])
        bodies.append(q.tobytes())
    payload = b"".join(bodies)
    meta = {"timeline": len(series), "slots": series.shape[1], "starts": dates.tolist(),
            "scaler_mean": mean.tolist(), "scaler_std": std.tolist(), "populations": w.tolist(), "pairs": pairs,
            "feat": features, "quantization_j": J, "nl": len(lo), "nh": len(hi),
            "coefficient_sha256": hashlib.sha256(payload).hexdigest()}
    header = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    return MAGIC + struct.pack("<I", len(header)) + header + zlib.compress(payload, 6)


def decode_base(blob):
    assert blob[:8] == MAGIC
    n = struct.unpack("<I", blob[8:12])[0]
    meta = json.loads(blob[12:12+n])
    stream = zlib.decompress(blob[12+n:])
    assert hashlib.sha256(stream).hexdigest() == meta["coefficient_sha256"]
    time_steps, slots = meta["timeline"], meta["slots"]
    lo_count, hi_count = meta["nl"], meta["nh"]
    features = meta["feat"]
    assert lo_count + hi_count == time_steps
    record = np.frombuffer(stream, dtype="<i4").reshape(features, time_steps * slots)
    weights = np.asarray(meta["populations"], dtype=np.float32)
    starts = np.asarray(meta["starts"], dtype=np.int64)
    bounds = np.r_[0, starts + 12, time_steps]
    decoded = np.empty((time_steps, slots, features), dtype=np.float64)
    for i, row in enumerate(record):
        factor = meta["scaler_std"][i] * 2 ** (meta["quantization_j"] / 4.)
        low = row[:lo_count*slots].reshape(slots, lo_count).T.astype(np.float64) * factor
        high = row[lo_count*slots:].reshape(slots, hi_count).T.astype(np.float64) * factor
        result = inverse(low, high, bounds)
        for a, b in meta["pairs"]:
            common, difference = result[:, a].copy(), result[:, b].copy()
            wa, wb = float(weights[a]), float(weights[b])
            result[:, a] = common + np.sqrt(wb/wa) * difference
            result[:, b] = common - np.sqrt(wa/wb) * difference
        decoded[..., i] = result
    return decoded, weights, meta


def make_patch(original, level, base_sha):
    diff = np.bitwise_xor(original.view("<u4"), level.view("<u4"))
    body = diff.tobytes()
    meta = json.dumps({"base": base_sha, "sha256": hashlib.sha256(body).hexdigest(), "shape": list(level.shape)},
                      sort_keys=True, separators=(",", ":")).encode()
    return PATCH_MAGIC + struct.pack("<I", len(meta)) + meta + zlib.compress(body, 6)


def restore_patch(blob, base, base_sha):
    if not blob.startswith(PATCH_MAGIC):
        raise ValueError("Unrecognized gridded target correction")
    n = struct.unpack("<I", blob[8:12])[0]
    header = json.loads(blob[12:12+n])
    raw = zlib.decompress(blob[12+n:])
    if (header["base"] != base_sha or hashlib.sha256(raw).hexdigest() != header["sha256"]
            or header["shape"] != list(base.shape)):
        raise ValueError("Gridded target correction does not match the base archive")
    bits = np.frombuffer(raw, dtype="<u4").reshape(base.shape)
    return np.bitwise_xor(base.view("<u4"), bits).view("<f4")
