"""Reproduce the fixed comparison. No test feedback enters choose()."""
import argparse
import csv
import json
import platform
import traceback
from pathlib import Path

import numpy as np

from .data import DATA, SPLITS, acquire, cells, nuisance, sha
from .policies import GRID, compile_model, examples, fit
from .replay import Batch, Channel

CASES = {"primary": Channel(), "reliable": Channel(loss=0),
         "delay2": Channel(delay=2), "delay3": Channel(delay=3),
         "loss30": Channel(loss=.30), "two_scans": Channel(k=2),
         "common_fade": Channel()}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def average(rows, key="miss_pct"):
    return float(np.mean([r[key] for r in rows]))


def train(raw, out):
    x, members = cells(raw, "train")
    rows = examples(x)
    print(f"Training on {len(rows)} histories from {len(x)} groups", flush=True)
    models = {name: fit(rows, name) for name in ("risk", "value", "blind")}
    write_json(out / "models.json", models)
    return {name: compile_model(m) for name, m in models.items()}, members


def choose(raw, out, models):
    x, members = cells(raw, "validation")
    records, front, choice, scores = [], [], {}, {}
    b = Batch(x, seed=2039)
    for name, levels in GRID.items():
        grid = {}
        for bonus in levels:
            for k in (1, 2):
                ch = Channel(k=k)
                result = b.run(name, bonus, models.get(name), ch)
                rows = list(b.metrics(result, ch))
                records.extend(dict(method=name, bonus=bonus, k=k, **r) for r in rows)
                for r in rows:
                    front.append(dict(method=f"{name}/{bonus}/k{k}", group=r["cell"],
                                      quality=r["miss_pct"], cost=r["readings"]/r["steps"]))
                if k == 1:
                    grid[bonus] = average(rows)
        best = min(grid, key=grid.get)
        choice[name] = best
        scores[name] = grid[best]
    table(out / "validation.csv", records)
    table(out / "front_input.csv", front)

    def select(order):
        target = min(scores[n] for n in order)
        return next(n for n in order if scores[n] <= target+.25)

    selected = dict(bonuses=choice, validation_pct=scores,
                    conventional=select(["round_robin", "oldest", "drop"]),
                    learned=select(["blind", "risk", "value"]))
    write_json(out / "selected.json", selected)
    print("Validation", selected, flush=True)
    return selected, members


def paired(rows, a, b):
    groups = {}
    for row in rows:
        key = row["cell"]
        pair = groups.setdefault(key, {})
        if row["method"] in pair:
            raise ValueError("Duplicate group")
        pair[row["method"]] = row["miss_pct"]
    rng = np.random.default_rng(764)
    boot = np.zeros(10000)
    delta = {key: g[a]-g[b] for key, g in groups.items()}
    for s in sorted({key.split("-")[0] for key in groups}):
        z = [v for key, v in delta.items() if key.split("-")[0] == s]
        boot += rng.choice(z, (len(boot), len(z))).sum(1)
    lo, hi = np.percentile(boot/len(groups), [2.5, 97.5])
    return dict(improvement_pp=float(np.mean(list(delta.values()))), lo=lo, hi=hi,
                wins=int(sum(v > 1e-9 for v in delta.values())), cells=len(groups))


def evaluate(raw, out, selected, models):
    x, members = cells(raw, "test")
    records, cases, demo = [], {}, {}
    a, b = selected["conventional"], selected["learned"]
    batch = Batch(x)
    for case, ch in CASES.items():
        run = Batch(nuisance(x)) if case == "common_fade" else batch
        results, summary = [], {}
        for name, bonus in selected["bonuses"].items():
            z = run.run(name, bonus, models.get(name), ch)
            m = list(run.metrics(z, ch))
            results.extend(dict(case=case, method=name, **r) for r in m)
            summary[name] = {k: average(m, k) for k in
                             ("miss_pct", "mean_db", "p95_db", "worst_link_pct")}
            summary[name]["scenarios"] = {
                str(s): average([r for r in m if r["cell"].startswith(f"S{s}-")])
                for s in SPLITS["test"]}
            if case == "primary":
                # Fixed examples, first loss mask, no raw power vector exports.
                for key in ("S7-01", "S8-01", "S9-01"):
                    i = batch.keys.index(key)*batch.repeats
                    n = len(x[key])
                    clip = demo.setdefault(key, {"best": batch.best[:n,i].tolist(), "runs": {}})
                    clip["runs"][name] = {k: v[:n,i].round(3).tolist() if k == "regret"
                                          else v[:n,i].astype(int).tolist() for k, v in z.items()}
        records.extend(results)
        cases[case] = dict(channel=vars(ch), policies=summary, paired=paired(results, a, b))
    p = cases["primary"]["paired"]
    for name in ("oldest", "round_robin", "blind"):
        if cases["primary"]["policies"][name]["miss_pct"] != cases["common_fade"]["policies"][name]["miss_pct"]:
            raise ValueError("Unexpected common-mode response")
    table(out / "test.csv", records)
    write_json(out / "demo.json", demo)
    decision = b if p["improvement_pp"] >= 1 and p["lo"] > 0 else a
    write_json(out / "summary.json", dict(decision=decision, comparisons=cases))
    print("Decision", decision, p)
    return members


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("scratch"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    status = dict(python=platform.python_version(), numpy=np.__version__,
                  machine=platform.machine(), system=platform.system(),
                  split=SPLITS, validation_seed=2039, test_seed=2051,
                  bootstrap_seed=764, masks=8, bootstrap_samples=10000,
                  code={p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
                  inputs={p.name: sha(p) for p in sorted(DATA.glob("*")) if p.suffix in (".json", ".csv")})
    try:
        acquire(args.raw, args.fetch)
        models, train_members = train(args.raw, out)
        selected, val_members = choose(args.raw, out, models)
        members = train_members + val_members
        if not args.validate_only:
            members += evaluate(args.raw, out, selected, models)
        if len({(r["scenario"], r["sequence"]) for r in members}) != len(members):
            raise ValueError("Sequence reused")
        table(out / "split.csv", members)
        status["status"] = "validation" if args.validate_only else "complete"
    except Exception:
        status.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        write_json(out / "run.json", status)


if __name__ == "__main__":
    main()
