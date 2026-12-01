"""Build, decode, train and score the DiSC main-table configuration."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .common import install_upstream, protocol, specification


def parser_for():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("upstream/STemDist"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda:0", help="cpu or CUDA device, e.g. cuda:0")
    parser.add_argument("--profile", choices=("formal", "smoke"), default="formal", help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("upstream", help="Fetch and verify the pinned external checkout")
    commands.add_parser("smoke", help="Run the traffic and grid toy examples on CPU")
    prepare = commands.add_parser("prepare", help="Verify and stage an official split")
    prepare.add_argument("domain")
    prepare.add_argument("split", choices=("train", "val", "test"))
    prepare.add_argument("--source", required=True, type=Path, help="Dataset ZIP, split directory, or the split NPZ")
    for action, title in (
        ("build", "Build one DiSC dataset from the training split"),
        ("train", "Train MTGNN and select on validation"),
        ("score", "Score the locked checkpoint on the official test split"),
        ("cpu-cost", "Measure one CPU construction for the main-table timing row"),
    ):
        sub = commands.add_parser(action, help=title)
        sub.add_argument("domain")
        if action != "cpu-cost":
            sub.add_argument("build", type=int)
        if action in ("train", "score"):
            sub.add_argument("seed", type=int)
        if action == "build":
            sub.add_argument("--initial-labels", type=Path, help="Exact archived initial labels, verified by SHA-256")
    decode = commands.add_parser("decode", help="Restore X/Y/W from the base and target-correction files")
    decode.add_argument("base", type=Path)
    decode.add_argument("correction", type=Path)
    decode.add_argument("--output", required=True, type=Path)
    summary = commands.add_parser("summarize", help="Aggregate the fixed seed grid into CSV and JSON")
    summary.add_argument("--allow-partial", action="store_true")
    full = commands.add_parser("main-table", help="Build, train, score and summarize the paper's DiSC rows")
    full.add_argument("--source", type=Path, default=Path("official"))
    full.add_argument("--domain", choices=tuple(protocol()["domains"]))
    full.add_argument("--skip-cpu-cost", action="store_true", help="Produce the official accuracy row only")
    return parser


def locate_source(root, domain, single_domain):
    if single_domain and root.is_file() and root.suffix.lower() == ".zip":
        return root
    for path in (root / domain, root / f"{domain}.zip"):
        if path.is_file() and path.suffix.lower() == ".zip":
            return path
        if path.is_dir() and all((path / f"{split}.npz").is_file() for split in ("train", "val", "test")):
            return path
    if single_domain and root.is_dir() and all((root / f"{split}.npz").is_file() for split in ("train", "val", "test")):
        return root
    raise ValueError(f"Expected {domain}.zip or {domain}/train.npz, val.npz and test.npz under {root}")


def main_table(args, plan, specs, root):
    selected = {args.domain: specs[args.domain]} if args.domain else specs
    sources = {domain: locate_source(args.source, domain, args.domain is not None) for domain in selected}
    prefix = [sys.executable, "-m", "disc", "--upstream", str(args.upstream),
              "--data", str(args.data), "--runs", str(args.runs), "--device", args.device]

    def stage(*tail):
        subprocess.run(prefix + [str(v) for v in tail], check=True)

    for domain, spec in selected.items():
        for split in ("train", "val"):
            stage("prepare", domain, split, "--source", sources[domain])
        for build in spec["main_builds"]:
            stage("build", domain, build)
            for seed in plan["model_seeds"]:
                stage("train", domain, build, seed)
        stage("prepare", domain, "test", "--source", sources[domain])
        for build in spec["main_builds"]:
            for seed in plan["model_seeds"]:
                stage("score", domain, build, seed)
        if not args.skip_cpu_cost:
            stage("cpu-cost", domain)
    from .summary import summarize

    name = f"main_table.{args.domain}" if args.domain else "main_table"
    return summarize(root, selected, plan, name=name)


def execute(argv=None):
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "4"
    parser = parser_for()
    args = parser.parse_args(argv)
    if args.action == "upstream":
        install_upstream(args.upstream.resolve())
        return {"revision": protocol()["upstream"]["revision"]}
    if args.action == "smoke":
        from .smoke import run

        return run(args, execute)
    if args.action == "decode":
        import torch

        from .build import save_tensors
        from .codec import restore

        tensors = restore(args.base.read_bytes(), args.correction.read_bytes())
        sha = save_tensors(args.output, {key: torch.from_numpy(value) for key, value in tensors.items()})
        return {"output": str(args.output), "sha256": sha, "shapes": {k: list(v.shape) for k, v in tensors.items()}}
    if args.profile == "smoke":
        from .smoke import setup

        plan, specs = setup()
    else:
        plan = protocol()
        specs = {name: specification(name) for name in plan["domains"]}
    root, data = args.runs / args.profile, args.data / args.profile
    if args.action == "summarize":
        from .summary import summarize

        report = summarize(root, specs, plan, allow_partial=args.allow_partial)
        return {k: report[k] for k in ("complete", "count", "table_csv")}
    if args.device != "cpu" and not (args.device.startswith("cuda:") and args.device[5:].isdigit()):
        parser.error("--device must be cpu or cuda followed by a device index, e.g. cuda:0")
    if args.action == "main-table":
        if args.profile != "formal":
            parser.error("Use smoke to run the synthetic examples")
        report = main_table(args, plan, specs, root)
        return {k: report[k] for k in ("complete", "count", "table_csv")}
    if args.domain not in specs:
        parser.error(f"Domain must be one of {', '.join(specs)}")
    spec = specs[args.domain]
    if args.action == "prepare":
        from .data import import_split

        return import_split(data, args.domain, spec, args.split, args.source)
    if args.action == "cpu-cost":
        from .build import cpu_cost

        return cpu_cost(root, data, args.upstream.resolve(), args.domain, spec)
    if str(args.build) not in spec["reference_builds"]:
        parser.error("Build seed must belong to the domain configuration")
    if getattr(args, "seed", plan["model_seeds"][0]) not in plan["model_seeds"]:
        parser.error("Model seed must belong to the selected configuration")
    base = root, data, args.upstream.resolve(), args.domain, spec, args.build
    if args.action == "build":
        from .build import build_start

        result = build_start(*base, args.device, args.initial_labels)
        return {k: result[k] for k in ("domain", "build", "delivery_bytes", "reference_matches", "construction_device")}
    from .downstream import score_cell, train_cell

    operation = train_cell if args.action == "train" else score_cell
    result = operation(*base, args.seed, args.device, plan)
    return {k: result[k] for k in ("domain", "build", "seed", "epoch", "rmae", "rrmse")}


def main():
    try:
        print(json.dumps(execute(), indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
