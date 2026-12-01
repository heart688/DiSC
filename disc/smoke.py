"""Small traffic and gridded checks that use the same construction and scoring commands."""

from pathlib import Path
import tempfile

import numpy as np

from .common import protocol


def setup():
    plan = {**protocol(), "experiment": "DiSC CPU smoke", "smoke": True, "model_seeds": [0]}
    specs = {}
    for domain, family, channels, dtype in (
        ("toy-traffic", "traffic", 1, "float64"),
        ("toy-grid", "climate", 6, "float32"),
    ):
        specs[domain] = {
            "family": family, "source_features": channels, "features": 1, "nodes": 32,
            "dtype": dtype, "target": "synthetic channel 0", "main_builds": [0],
            "reference_builds": {"0": {}},
            "downstream": {"shape": [8, 8], "epochs": 10, "lr": .001},
            "partitions": {key: {"windows": n} for key, n in (("train", 41), ("val", 11), ("test", 13))},
        }
    return plan, specs


def write_splits(folder, spec):
    folder.mkdir()
    random = np.random.default_rng(4527 if spec["family"] == "traffic" else 8523)
    nodes, features = spec["nodes"], spec["source_features"]
    for split, options in spec["partitions"].items():
        n = options["windows"]
        time = np.arange(n + 23)[:, None, None]
        phase = random.uniform(-np.pi, np.pi, size=(1, nodes, features))
        values = np.sin(time / 4 + phase) + random.normal(0, .15, size=(n + 23, nodes, features))
        values += random.uniform(1, 4, size=(1, nodes, features))
        if spec["family"] == "climate":
            values[..., 0] -= 2.5
        values[::7, ::4, 0] = 0
        values = values.astype(spec["dtype"])
        origins = np.arange(n)[:, None] + np.arange(12)
        np.savez(folder / f"{split}.npz", x=values[origins], y=values[origins + 12])


def run(args, execute):
    _, specs = setup()
    prefix = ["--profile", "smoke", "--device", "cpu", "--data", str(args.data),
              "--runs", str(args.runs), "--upstream", str(args.upstream)]
    with tempfile.TemporaryDirectory(prefix="disc-fixtures-") as temporary:
        for domain, spec in specs.items():
            folder = Path(temporary) / domain
            write_splits(folder, spec)
            stages = (
                ("prepare", domain, "train", "--source", str(folder)),
                ("prepare", domain, "val", "--source", str(folder)),
                ("build", domain, "0"),
                ("train", domain, "0", "0"),
                ("prepare", domain, "test", "--source", str(folder)),
                ("score", domain, "0", "0"),
                ("cpu-cost", domain),
            )
            for stage in stages:
                execute([*prefix, *stage])
    return execute([*prefix, "summarize"])
