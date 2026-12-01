"""Produce the DiSC row from the fixed build and model seed grid."""

import csv
import math
import statistics

from .common import atomic_path, check_sha, read, save


def summarize(root, specs, plan, *, allow_partial=False, name="main_table"):
    rows, individual, missing = [], [], []
    for domain, spec in specs.items():
        build_seeds, model_seeds = spec["main_builds"], plan["model_seeds"]
        domain_scores, checkpoints = [], set()
        for build in build_seeds:
            home = root / domain / f"b{build}"
            for seed in model_seeds:
                case = home / f"s{seed}"
                path = case / "official.json"
                if not path.is_file():
                    missing.append(f"{domain}/b{build}/s{seed}")
                    continue
                fit, score = read(case / "validation.json"), read(path)
                build_info = read(home / "build" / "build.json")
                if (
                    (score["domain"], score["build"], score["seed"]) != (domain, build, seed)
                    or score["epoch"] != fit["epoch"] or score["checkpoint_sha256"] != fit["checkpoint_sha256"]
                    or score["candidate_sha256"] != fit["candidate_sha256"]
                    or score["candidate_sha256"] != build_info["files"]["candidate.pt"] or build_info["spec"] != spec
                    or score["test_used_for_selection"] is not False or score["smoke"] != bool(plan.get("smoke"))
                    or score["test_windows"] != spec["partitions"]["test"]["windows"]
                    or score["features"] != spec["features"] or score["test_rng_seed"] != plan["rng_seed"]
                    or score["test_batch"] != plan["eval_batch"] or score["checkpoint_sha256"] in checkpoints
                    or score["test_support"] != spec.get("test_support", score["test_support"])
                    or not all(math.isfinite(score[m]) and score[m] >= 0 for m in ("rmae", "rrmse"))
                ):
                    raise ValueError(f"{path} does not match the official evaluation protocol")
                check_sha(case / "selected.pt", score["checkpoint_sha256"])
                checkpoints.add(score["checkpoint_sha256"])
                domain_scores.append(score)
        individual.extend(domain_scores)
        row = {
            "dataset": domain, "input_features": spec["features"],
            "build_seeds": " ".join(map(str, build_seeds)), "model_seeds": " ".join(map(str, model_seeds)),
            "official_count": len(domain_scores),
        }
        for metric in ("rmae", "rrmse"):
            values = [item[metric] for item in domain_scores]
            row[f"{metric}_mean"] = statistics.mean(values) if values else None
            row[f"{metric}_sample_sd"] = statistics.stdev(values) if len(values) >= 2 else None
        cost_file = root / "cpu-cost" / domain / "cpu_build.json"
        cost = read(cost_file) if cost_file.is_file() else None
        if cost and (cost["features"] != spec["source_features"] or cost["construction_device"] != "cpu"
                     or cost["domain"] != domain or cost["build"] != 0
                     or not (math.isfinite(cost["construction_seconds"]) and cost["construction_seconds"] > 0)):
            raise ValueError(f"{cost_file} is not the CPU construction receipt for this domain")
        row["cpu_build_features"] = cost["features"] if cost else None
        row["cpu_build_seconds"] = cost["construction_seconds"] if cost else None
        rows.append(row)

    if missing and not allow_partial:
        raise ValueError(f"Missing {len(missing)} official scores, beginning with {', '.join(missing[:5])}")
    output = root / (name + (".partial" if missing else "") + ".csv")
    result = {"experiment": plan["experiment"], "complete": not missing, "count": len(individual),
              "table_csv": str(output), "missing": missing, "rows": rows, "official_scores": individual}
    with atomic_path(output) as temporary, temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    save(output.with_suffix(".json"), result)
    return result
