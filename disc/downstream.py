"""Train MTGNN on a DiSC dataset and score the validation-selected checkpoint."""

from contextlib import contextmanager
import math
import random
import time

import numpy as np
import torch

from .build import bytes_hash, configure, normalized_copy, save_tensors, synchronized, verify_files
from .common import check_sha, load_upstream, read, save, stage_lock
from .data import array, checked_input


@contextmanager
def score_rng(seed, device):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = [device.index] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices, device_type="cuda"):
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def model_for(factory, spec, plan, device):
    return factory(True, True, 2, spec["nodes"], device, predefined_A=None, use_static_feat=True,
                   dropout=.3, subgraph_size=20, node_dim=10, dilation_exponential=1, seq_length=12,
                   in_dim=spec["features"], out_dim=1, layers=3, propalpha=.05, tanhalpha=3,
                   layer_norm_affline=True, ne_dim=plan["node_embedding"]).to(device)


class SplitScore:
    def __init__(self, util, path, spec, prep, plan, device):
        self.util, self.device = util, device
        source = array(path, "x")[..., :spec["features"]]
        self.y = array(path, "y")[..., 0]
        self.means = np.array(prep["means"], dtype=source.dtype)
        self.scales = np.array(prep["scales"], dtype=source.dtype)
        self.x = normalized_copy(source, self.means, self.scales)
        self.batch = plan["eval_batch"]
        self.climate = spec["family"] == "climate"
        if self.climate:
            total = torch.zeros((), device=device, dtype=torch.float32)
            count = torch.zeros_like(total)
            self.support = 0
            for i in range(0, len(self.y), self.batch):
                yy = torch.tensor(self.y[i:i+self.batch], device=device, dtype=torch.float32)
                if not torch.isfinite(yy).all():
                    raise ValueError(f"{path}: non-finite targets")
                total += yy.sum()
                nonzero = yy.ne(0).float().sum()
                count += nonzero
                self.support += int(nonzero.item())
            self.center = total / count
        else:
            mask = self.y != 0
            self.support = int(mask.sum())
            self.center = float(self.y[mask].mean()) if self.support else None
        if not self.support:
            raise ValueError(f"{path}: no nonzero observations")

    @torch.no_grad()
    def score(self, model, graph):
        model.eval()
        model.embed_forward(graph)
        totals = np.zeros(4, dtype=np.float64)
        for i in range(0, len(self.y), self.batch):
            x = torch.tensor(self.x[i:i+self.batch], device=self.device, dtype=torch.float32).transpose(1, 3)
            y = torch.tensor(self.y[i:i+self.batch], device=self.device, dtype=torch.float32)
            prediction = model(x).squeeze(-1) * float(self.scales[0]) + float(self.means[0])
            if self.climate and self.support != self.y.size:
                ae, den_ae = self.util.masked_ae2(prediction, y, 0., self.center)
                se, den_se = self.util.masked_se2(prediction, y, 0., self.center)
            else:
                error, offset = prediction - y, y - self.center
                if self.climate:
                    ae, se, den_ae, den_se = error.abs().sum(), error.square().sum(), offset.abs().sum(), offset.square().sum()
                else:
                    mask = y.ne(0).float()
                    offset = offset * mask
                    ae, se = (error.abs() * mask).sum(), (error.square() * mask).sum()
                    den_ae, den_se = offset.abs().sum(), offset.square().sum()
            totals += [v.item() for v in (ae, se, den_ae, den_se)]
        ae, se, den_ae, den_se = totals
        if not np.isfinite(totals).all() or min(den_ae, den_se) <= 0:
            raise ValueError("Scoring requires finite predictions and positive relative-error denominators")
        return {"rmae": float(ae / den_ae), "rrmse": float(math.sqrt(se / den_se))}


def best_validation(curve, epochs, interval):
    if [row["epoch"] for row in curve] != list(range(interval, epochs + 1, interval)):
        raise ValueError("Validation curve must cover the full scheduled set of epochs")
    return min(curve, key=lambda row: row["rrmse"])


def build_bundle(root, data, domain, spec, build):
    room = root / domain / f"b{build}" / "build"
    prep = read(room / "build.json")
    _, train_sha = checked_input(data, domain, spec, "train")
    if prep["spec"] != spec or prep["train_sha256"] != train_sha or (prep["domain"], prep["build"]) != (domain, build):
        raise ValueError("Condensed tensors do not match this build and official training split")
    verify_files(room, prep)
    return room, prep


def infer_graph(start, prep, device):
    summary = np.load(start / "inference_graph.npy", allow_pickle=False)
    if bytes_hash(summary) != prep["inference_graph_sha256"]:
        raise ValueError("Inference graph differs from the build receipt")
    return torch.tensor(summary, device=device, dtype=torch.float32)


def cell_path(root, domain, build, seed):
    return root / domain / f"b{build}" / f"s{seed}"


def train_cell(root, data, upstream, domain, spec, build, seed, device_name, plan):
    build_room, prep = build_bundle(root, data, domain, spec, build)
    val, val_sha = checked_input(data, domain, spec, "val")
    room = cell_path(root, domain, build, seed)
    with stage_lock(room):
        lock = room / "validation.json"
        identity = {"domain": domain, "build": build, "seed": seed, "validation_sha256": val_sha,
                    "train_sha256": prep["train_sha256"], "candidate_sha256": prep["files"]["candidate.pt"],
                    "inference_graph_sha256": prep["inference_graph_sha256"], "score_seed": plan["rng_seed"],
                    "epochs": spec["downstream"]["epochs"], "learning_rate": spec["downstream"]["lr"],
                    "features": spec["features"]}
        checkpoint = room / "selected.pt"
        if lock.is_file():
            result = read(lock)
            if any(result[k] != v for k, v in identity.items()):
                raise ValueError("Existing validation lock belongs to different inputs")
            verify_lock(result, checkpoint, spec, plan, (domain, build, seed), val_sha, prep)
            return result
        util, factory = load_upstream(upstream)
        device = configure(device_name, seed)
        scorer = SplitScore(util, val, spec, prep, plan, device)
        if scorer.support != spec.get("validation_support", scorer.support):
            raise ValueError("Validation target support differs from the locked split")
        full_graph = infer_graph(build_room, prep, device)
        saved = torch.load(build_room / "candidate.pt", map_location="cpu", weights_only=True)
        x, y, w = (saved[k].to(device) for k in ("x", "y", "w"))
        windows, slots = spec["downstream"]["shape"]
        if (x.shape != (windows, 12, slots, spec["features"]) or y.shape != x.shape[:-1]
                or w.shape != (1, 1, slots) or (w <= 0).any() or int(w.sum()) != spec["nodes"]):
            raise ValueError("Condensed X, Y or group populations differ from the configuration")
        history_graph = x.mean(0).transpose(0, 1).reshape(slots, -1)
        graph_sha = bytes_hash(history_graph.cpu().numpy())
        model = model_for(factory, spec, plan, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=spec["downstream"]["lr"])
        group_size = round(slots / 4)
        best, best_state, curve = None, None, []
        training_seconds = validation_seconds = 0.0
        for epoch in range(1, identity["epochs"] + 1):
            synchronized(device)
            tick = time.monotonic()
            model.train()
            order = list(range(slots))
            random.shuffle(order)
            for group in range(4):
                selection = order[group * group_size:(group + 1) * group_size if group < 3 else None]
                idx = torch.tensor(selection, device=device, dtype=torch.long)
                weight = w.index_select(2, idx)
                weight = weight / weight.sum() * group_size
                model.embed_forward(history_graph.index_select(0, idx))
                prediction = model(x.index_select(2, idx).transpose(1, 3)).squeeze(-1)
                loss = ((prediction - y.index_select(2, idx)).square() * weight).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            synchronized(device)
            training_seconds += time.monotonic() - tick
            if epoch % plan["validate_every"] == 0:
                tick = time.monotonic()
                with score_rng(plan["rng_seed"], device):
                    row = {"epoch": epoch, **scorer.score(model, full_graph)}
                synchronized(device)
                validation_seconds += time.monotonic() - tick
                curve.append(row)
                print(f"Validation {domain} b{build}/s{seed} epoch {epoch}: {row['rmae']:.8f} / {row['rrmse']:.8f}", flush=True)
                if best is None or row["rrmse"] < best["rrmse"]:
                    best, best_state = row, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        assert best == best_validation(curve, identity["epochs"], plan["validate_every"])
        checkpoint_sha = save_tensors(checkpoint, best_state)
        result = {**identity, **best, "validation_curve": curve, "checkpoint_sha256": checkpoint_sha,
                  "validation_windows": len(scorer.y), "validation_support": scorer.support, "test_loaded": False,
                  "training_graph_sha256": graph_sha, "training_device": str(device),
                  "training_seconds": training_seconds, "validation_seconds": validation_seconds}
        save(lock, result)
        return result


def verify_lock(lock, checkpoint, spec, plan, key, val_sha, prep):
    selected = best_validation(lock["validation_curve"], spec["downstream"]["epochs"], plan["validate_every"])
    if (any(lock[k] != v for k, v in selected.items()) or lock["test_loaded"] is not False
            or (lock["domain"], lock["build"], lock["seed"]) != key
            or lock["validation_sha256"] != val_sha or lock["train_sha256"] != prep["train_sha256"]
            or lock["score_seed"] != plan["rng_seed"]
            or lock["candidate_sha256"] != prep["files"]["candidate.pt"]
            or lock["inference_graph_sha256"] != prep["inference_graph_sha256"]
            or lock["epochs"] != spec["downstream"]["epochs"] or lock["learning_rate"] != spec["downstream"]["lr"]
            or lock["features"] != spec["features"] or lock["validation_windows"] != spec["partitions"]["val"]["windows"]):
        raise ValueError("Validation lock is inconsistent with the selected epoch or the frozen inputs")
    check_sha(checkpoint, lock["checkpoint_sha256"])


def score_cell(root, data, upstream, domain, spec, build, seed, device_name, plan):
    build_room, prep = build_bundle(root, data, domain, spec, build)
    _, val_sha = checked_input(data, domain, spec, "val")
    room = cell_path(root, domain, build, seed)
    with stage_lock(room):
        checkpoint = room / "selected.pt"
        lock = read(room / "validation.json")
        verify_lock(lock, checkpoint, spec, plan, (domain, build, seed), val_sha, prep)
        test, test_sha = checked_input(data, domain, spec, "test")
        identity = {"domain": domain, "build": build, "seed": seed, "epoch": lock["epoch"],
                    "checkpoint_sha256": lock["checkpoint_sha256"], "test_sha256": test_sha,
                    "candidate_sha256": prep["files"]["candidate.pt"],
                    "test_rng_seed": plan["rng_seed"], "test_used_for_selection": False, "smoke": bool(plan.get("smoke"))}
        output = room / "official.json"
        if output.is_file():
            cached = read(output)
            if any(cached[k] != v for k, v in identity.items()):
                raise ValueError("Existing score belongs to different inputs or weights")
            return cached
        util, factory = load_upstream(upstream)
        device = configure(device_name, seed)
        graph = infer_graph(build_room, prep, device)
        scorer = SplitScore(util, test, spec, prep, plan, device)
        if scorer.support != spec.get("test_support", scorer.support):
            raise ValueError("Test target support differs from the locked split")
        model = model_for(factory, spec, plan, device)
        model.eval()
        with torch.no_grad():
            model.embed_forward(graph)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
            if spec["family"] == "traffic":
                model.embed_forward(graph)
        tick = time.monotonic()
        with score_rng(plan["rng_seed"], device):
            metrics = scorer.score(model, graph)
        synchronized(device)
        result = {**identity, **metrics, "features": spec["features"], "test_windows": len(scorer.y),
                  "test_support": scorer.support, "test_batch": plan["eval_batch"], "test_seconds": time.monotonic() - tick}
        save(output, result)
        return result
