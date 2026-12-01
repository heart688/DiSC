"""Construct DiSC archives using the official train split."""

from functools import partial
from io import BytesIO
import random
import time

import numpy as np
import torch

from . import climate, traffic
from .codec import forecast_dates, write_package
from .common import atomic_path, blob_sha, check_sha, digest, load_upstream, read, save, stage_lock
from .data import array, checked_input


def configure(device_name, seed):
    device = torch.device(device_name)
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use the reference CUDA stack or run the CPU smoke example.")
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(seed)
    return device


def synchronized(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def save_tensors(path, tensors, use_stream=False):
    with atomic_path(path) as temporary:
        if use_stream:
            with temporary.open("wb") as stream:
                torch.save(tensors, stream)
        else:
            torch.save(tensors, temporary)
    return digest(path)


def write_array(path, values):
    with atomic_path(path) as temporary:
        np.save(temporary, values, allow_pickle=False)
    return digest(path)


def bytes_hash(values):
    return blob_sha(np.ascontiguousarray(values).tobytes())


def normalized_copy(x, means, scales):
    values = np.array(x, copy=True, order="C")
    for feature, (mean, scale) in enumerate(zip(means, scales)):
        values[..., feature] = (values[..., feature] - mean) / scale
    return values


def timeline(x, y, dates):
    raw = np.concatenate((x[0], y[0], y[1:, -1]), axis=0)
    for i in range(0, len(dates), 8):
        offsets = dates[i:i + 8, None] + np.arange(12)
        if not (np.array_equal(raw[offsets], x[dates[i:i + 8]])
                and np.array_equal(raw[offsets + 12], y[dates[i:i + 8]])):
            raise ValueError("Expected contiguous, stride-one 12-to-12 windows")
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite value in the training record")
    return raw


def train_statistics(path, spec, dates, *, cpu_cost=False):
    channels = spec["features"]
    x, y = (array(path, key)[..., :channels] for key in ("x", "y"))
    grid = spec["family"] == "climate"
    if cpu_cost:
        # Include materializing the training histories and targets in the measurement.
        x, y = (np.array(values, copy=True, order="C") for values in (x, y))
    raw = timeline(x, y, np.arange(len(x)) if grid or cpu_cost else dates)
    means = np.array([x[..., i].mean() for i in range(channels)], dtype=x.dtype)
    scales = np.array([x[..., i].std() for i in range(channels)], dtype=x.dtype)
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("Each training feature must have positive finite scale")
    graph = None
    if grid or not cpu_cost:
        normalized = normalized_copy(x, means, scales)
        graph = normalized.mean(axis=0).transpose(1, 0, 2).reshape(spec["nodes"], -1).astype(np.float32, copy=False)
    if grid or cpu_cost:
        occurrences = np.bincount((np.arange(len(x))[:, None] + np.arange(12)).ravel())
        unique = ((raw[:len(occurrences)] - means) / scales).astype(np.float32, copy=False)
        weighted = (unique * np.sqrt(occurrences).astype(np.float32)[:, None, None]).transpose(1, 0, 2)
        features = np.ascontiguousarray(weighted).reshape(spec["nodes"], -1)
        axes = (len(occurrences), 1, channels)
    else:
        features = normalized.transpose(2, 0, 1, 3).reshape(spec["nodes"], -1)
        axes = (len(x), 12, channels)
    return raw, means, scales, graph, features, axes


def choose_labels(util, features, axes, spec, build_id, device, expected, supplied):
    slots = spec["downstream"]["shape"][1]
    if supplied is not None:
        if not expected:
            raise ValueError("An initial-label override requires a reference SHA-256 for this build")
        check_sha(supplied, expected)
        labels = np.load(supplied, allow_pickle=False)
        if labels.dtype != np.dtype("int64"):
            raise ValueError("Initial labels must be the archived int64 NPY")
        return labels

    # The early traffic archives can also be recovered with the upstream default cap.
    limits = (300, None) if expected and spec["family"] == "traffic" and build_id < 2 else (300,)
    original = util.KMeans
    for limit in limits:
        configure(str(device), build_id)
        util.KMeans = original if limit is None else partial(original, max_iter=limit)
        try:
            _, labels = util.robust_kmeans(features, slots, *axes, device=device)
        finally:
            util.KMeans = original
        labels = np.asarray(labels, dtype=np.int64)
        if expected is None:
            return labels
        # Use the original NPY representation for the membership checksum.
        buffer = BytesIO()
        np.save(buffer, labels, allow_pickle=False)
        if blob_sha(buffer.getvalue()) == expected:
            return labels
    raise ValueError(f"Seed {build_id} did not recover the reference initial groups ({expected}). "
                     "Use the reference CUDA stack or an archived NPY with --initial-labels. "
                     "Use cpu-cost for a fresh portable CPU traffic build.")


def construct(folder, train, domain, spec, build_id, util, device, expected, supplied=None, *, cpu_cost=False):
    windows, slots = spec["downstream"]["shape"]
    dates = forecast_dates(spec["partitions"]["train"]["windows"], windows)
    started = time.perf_counter()
    raw, means, scales, graph, features, axes = train_statistics(train, spec, dates, cpu_cost=cpu_cost)
    labels = choose_labels(util, features, axes, spec, build_id, device, expected, supplied)
    del features
    if labels.shape != (spec["nodes"],) or not np.array_equal(np.unique(labels), np.arange(slots)):
        raise ValueError("Initial groups must assign each location and populate every slot")
    if spec["family"] == "traffic":
        members, pairs, selection = traffic.split_merge(raw[..., 0], labels, slots, float(scales[0]), dates)
    else:
        members, pairs, selection = climate.directed_groups(raw, labels, slots, dates, float(scales[0]))
    population = np.bincount(members, minlength=slots)
    grouped = np.stack([raw[:, members == i].mean(axis=1, dtype=np.float64) for i in range(slots)], axis=1)
    files, tensors = write_package(folder, domain, spec["family"], grouped, population, pairs, dates, means, scales)
    synchronized(device)
    seconds = time.perf_counter() - started
    return files, tensors, labels, members, graph, dates, means, scales, selection, seconds


def verify_files(folder, manifest):
    for name, sha in manifest["files"].items():
        check_sha(folder / name, sha)


def build_start(root, data, upstream, domain, spec, build_id, device_name, supplied=None):
    train, train_sha = checked_input(data, domain, spec, "train")
    folder = root / domain / f"b{build_id}" / "build"
    with stage_lock(folder):
        receipt = folder / "build.json"
        if receipt.is_file():
            cached = read(receipt)
            if cached["spec"] != spec or cached["train_sha256"] != train_sha:
                raise ValueError("Existing build uses different inputs or settings")
            if supplied and digest(supplied) != cached["files"]["initial.npy"]:
                raise ValueError("Existing build uses different initial labels")
            verify_files(folder, cached)
            return cached
        util, _ = load_upstream(upstream)
        device = configure("cpu" if spec["family"] == "climate" else device_name, build_id)
        expected = spec.get("reference_builds", {}).get(str(build_id), {})
        files, tensors, initial, members, graph, dates, means, scales, selection, seconds = construct(
            folder, train, domain, spec, build_id, util, device, expected.get("initial_sha256"), supplied
        )
        base, patch = files
        hashes = {
            "initial.npy": write_array(folder / "initial.npy", initial),
            "members.npy": write_array(folder / "members.npy", members),
            "inference_graph.npy": write_array(folder / "inference_graph.npy", graph),
            base.name: digest(base), patch.name: digest(patch),
            "candidate.pt": save_tensors(folder / "candidate.pt",
                                         {k: torch.from_numpy(v) for k, v in tensors.items()},
                                         use_stream=spec["family"] == "traffic" and build_id != 0),
        }
        graph_sha = bytes_hash(graph)
        if spec.get("inference_graph_sha256", graph_sha) != graph_sha:
            raise ValueError("Full-domain inference graph differs from the reference")
        pairs = (("initial_sha256", "initial.npy"), ("members_sha256", "members.npy"),
                 ("candidate_sha256", "candidate.pt"), ("base_sha256", base.name), ("patch_sha256", patch.name))
        matches = {key: hashes[name] == expected[key] for key, name in pairs if key in expected}
        if expected and not (matches["members_sha256"] and (matches["candidate_sha256"]
                             or (matches.get("base_sha256", False) and matches.get("patch_sha256", False)))):
            raise ValueError(f"{domain} b{build_id} differs from the reference build: {matches}. "
                             "See the reference environment in README.md.")
        result = {
            "domain": domain, "build": build_id, "spec": spec, "train_sha256": train_sha,
            "files": hashes, "dates": dates.tolist(), "means": means.tolist(), "scales": scales.tolist(),
            "inference_graph_sha256": graph_sha, "selection": selection, "reference_matches": matches,
            "delivery_bytes": base.stat().st_size + patch.stat().st_size,
            "construction_seconds": seconds, "construction_device": str(device),
        }
        save(receipt, result)
        return result


def cpu_cost(root, data, upstream, domain, spec):
    folder = root / "cpu-cost" / domain
    sized = {**spec, "features": spec["source_features"]}
    train, sha = checked_input(data, domain, sized, "train")
    with stage_lock(folder):
        receipt = folder / "cpu_build.json"
        if receipt.is_file():
            cached = read(receipt)
            if (cached["train_sha256"], cached["features"]) != (sha, sized["features"]):
                raise ValueError("Existing CPU measurement uses different inputs")
            verify_files(folder, cached)
            return cached
        util, _ = load_upstream(upstream)
        device = configure("cpu", 0)
        parts = construct(folder, train, domain, sized, 0, util, device, None, cpu_cost=True)
        files, seconds = parts[0], parts[-1]
        report = {"domain": domain, "build": 0, "features": sized["features"], "train_sha256": sha,
                  "cpu_threads": torch.get_num_threads(), "construction_device": "cpu",
                  "construction_seconds": seconds, "delivery_bytes": sum(p.stat().st_size for p in files),
                  "files": {p.name: digest(p) for p in files}}
        save(receipt, report)
        return report
