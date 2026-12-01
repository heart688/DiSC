"""Traffic DARE and the traffic base and target bitstreams."""

import base64
import json
import struct
import zlib

import numpy as np

from .common import blob_sha
from .lifting import inverse, transform


MAGIC = b"ST187v1\0"
PATCH_MAGIC = b"ST235v1\0"


def split_merge(raw, labels, slots, scale, dates):
    """Choose disjoint split/merge actions with positive net gain in both halves."""
    midpoint = len(raw) // 2
    early, late = dates[dates + 24 <= midpoint], dates[dates >= midpoint]

    def increments(starts):
        future = raw[starts[:, None] + np.arange(12, 24)]
        delta = (future - raw[starts + 11, None, :]) / scale
        return delta.transpose(2, 0, 1).reshape(len(labels), -1).astype(np.float64)

    first, last = map(increments, (early, late))
    counts = np.bincount(labels, minlength=slots)
    mean0, mean1 = (np.stack([values[labels == k].mean(axis=0) for k in range(slots)])
                    for values in (first, last))
    norm = (mean0 * mean0).sum(axis=1)
    distance = np.maximum(norm[:, None] + norm[None, :] - 2 * mean0 @ mean0.T, 0)
    np.fill_diagonal(distance, np.inf)
    nearest = distance.argmin(axis=1)
    pairs = sorted({tuple(sorted((k, int(neighbor)))) for k, neighbor in enumerate(nearest)})
    splits = {}
    for parent in range(slots):
        ids = np.flatnonzero(labels == parent)
        if len(ids) < 4:
            continue
        observations = first[ids]
        u, s, vt = np.linalg.svd(observations - observations.mean(axis=0, keepdims=True), full_matrices=False)
        sign = 1. if vt[0, np.argmax(np.abs(vt[0]))] >= 0 else -1.
        score = u[:, 0] * s[0] * sign if s[0] != 0 else np.zeros(len(ids))
        left, right = np.split(ids[np.lexsort((ids, score))], [len(ids) // 2])
        mass = len(left) * len(right) / len(ids)
        gain = [float(mass * np.square(z[left].mean(axis=0) - z[right].mean(axis=0)).sum() / z.shape[1])
                for z in (first, last)]
        splits[parent] = left, right, gain
    merges = []
    for a, b in pairs:
        mass = counts[a] * counts[b] / (counts[a] + counts[b])
        loss = [float(mass * np.square(c[a] - c[b]).sum() / c.shape[1]) for c in (mean0, mean1)]
        merges.append(loss)

    selected, used = [], set()
    cap = round(.025 * slots)
    for _ in range(cap):
        best = None
        for parent, (_, _, gains) in splits.items():
            if parent in used:
                continue
            for (a, b), loss in zip(pairs, merges):
                if parent in (a, b) or a in used or b in used:
                    continue
                net = [gain - cost for gain, cost in zip(gains, loss)]
                score = min(net)
                if score > 0 and (best is None or score > best[0] + 1e-14):
                    best = score, parent, a, b, net
        if best is None:
            break
        _, parent, a, b, net = best
        selected.append((parent, a, b, net))
        used.update((parent, a, b))

    final = labels.copy()
    children = []
    for parent, a, b, _ in selected:
        left, right, _ = splits[parent]
        final[labels == b] = a
        final[left], final[right] = parent, b
        children.append(sorted((parent, b)))
    assert set(np.unique(final)) == set(range(slots))
    return final, children, {
        "cap": cap, "first_windows": len(early), "last_windows": len(late),
        "actions": [{"split_parent": p, "merge_pair": [a, b], "net_two_halves": net} for p, a, b, net in selected],
    }


def encode(domain, series, weights, pairs, mean, scale, dates):
    mixed = series.copy()
    for a, b in pairs:
        first, second = series[:, a], series[:, b]
        wa, wb = float(weights[a]), float(weights[b])
        mixed[:, a] = (wa * first + wb * second) / (wa + wb)
        mixed[:, b] = np.sqrt(wa * wb) * (first - second) / (wa + wb)
    low, high = transform(mixed, np.r_[0, dates + 12, len(series)])
    step = scale * 2 ** (-10 / 4.)
    coefficients = np.concatenate([np.rint(v / step).astype("<i4").T.ravel() for v in (low, high)])
    payload = coefficients.astype("<i4").tobytes()
    zero_bits = np.packbits((series == 0).T.reshape(-1), bitorder="little").tobytes()
    zero_mask = zlib.compress(zero_bits, 6)
    raw_weights = np.asarray(weights, dtype="<f4").tobytes()
    meta = {
        "version": 1, "domain": domain, "T": len(series), "K": len(weights), "scaler_mean": mean, "scaler_std": scale,
        "w_float32": base64.b64encode(raw_weights).decode(), "zero_mask": base64.b64encode(zero_mask).decode(),
        "pairs": pairs, "j": -10, "step_raw": step, "nlow": len(low), "nhigh": len(high),
        "start_rule": f"rint(linspace(0,{len(series) - 24},{len(dates)}))",
        "transform": "CDF 5/3 critical lifting, nearest endpoint; signed int32 coefficients",
        "stream_sha256": blob_sha(payload),
    }
    header = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode()
    return MAGIC + struct.pack("<I", len(header)) + header + zlib.compress(payload, 6)


def read_header(blob):
    if not blob.startswith(MAGIC):
        raise ValueError("Unrecognized traffic base format")
    head_length = struct.unpack("<I", blob[8:12])[0]
    return json.loads(blob[12:12 + head_length])


def decode_base(blob, dates):
    head = read_header(blob)
    head_length = struct.unpack("<I", blob[8:12])[0]
    k, length = head["K"], head["T"]
    lo, hi = head["nlow"], head["nhigh"]
    assert lo + hi == length
    stream = zlib.decompress(blob[12 + head_length:])
    assert blob_sha(stream) == head["stream_sha256"]
    coef = np.frombuffer(stream, dtype="<i4")
    assert len(coef) == k * length
    scale = head["step_raw"]
    low = coef[:lo * k].reshape(k, lo).T.astype(np.float64) * scale
    high = coef[lo * k:].reshape(k, hi).T.astype(np.float64) * scale
    series = inverse(low, high, np.r_[0, dates + 12, length])
    weights = np.frombuffer(base64.b64decode(head["w_float32"]), dtype="<f4").copy()
    for a, b in head["pairs"]:
        common, difference = series[:, a].copy(), series[:, b].copy()
        wa, wb = float(weights[a]), float(weights[b])
        series[:, a] = common + np.sqrt(wb / wa) * difference
        series[:, b] = common - np.sqrt(wa / wb) * difference
    bits = np.frombuffer(zlib.decompress(base64.b64decode(head["zero_mask"])), dtype=np.uint8)
    zero = np.unpackbits(bits, bitorder="little")[:k * length].reshape(k, length).T.astype(bool)
    series[zero] = 0
    return series, weights, head


def make_patch(base, changed, base_hash):
    raw_a = np.ascontiguousarray(base).view("<u4")
    raw_b = np.ascontiguousarray(changed).view("<u4")
    delta = np.bitwise_xor(raw_a, raw_b).astype("<u4", copy=False).tobytes()
    meta = {"version": 1, "base_sha256": base_hash, "shape": list(raw_a.shape), "dtype": "float32", "byte_order": "little", "delta_sha256": blob_sha(delta)}
    header = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    return PATCH_MAGIC + struct.pack("<I", len(header)) + header + zlib.compress(delta, 6)


def restore_patch(blob, base, base_hash):
    if not blob.startswith(PATCH_MAGIC):
        raise ValueError("Unrecognized traffic target correction")
    n = struct.unpack("<I", blob[8:12])[0]
    meta = json.loads(blob[12:12 + n])
    delta = zlib.decompress(blob[12 + n:])
    if meta["base_sha256"] != base_hash or blob_sha(delta) != meta["delta_sha256"] or meta["shape"] != list(base.shape):
        raise ValueError("Traffic target correction does not match the base archive")
    bits = np.frombuffer(delta, dtype="<u4").reshape(base.shape)
    return np.bitwise_xor(np.ascontiguousarray(base).view("<u4"), bits).view("<f4")
