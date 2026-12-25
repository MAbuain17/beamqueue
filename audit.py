"""Check the published tables without fetching data or importing the trainer."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(folder, name):
    with (folder / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def audit(folder):
    root = Path(__file__).resolve().parent
    run = json.loads((folder / "run.json").read_text())
    check(run["status"] == "complete", "Incomplete run")
    for kind, subdir in [("code", "beamqueue"), ("inputs", "data")]:
        for name, expected in run[kind].items():
            data = (root / subdir / name).read_bytes().replace(b"\r\n", b"\n")
            check(hashlib.sha256(data).hexdigest() == expected, "Changed input " + name)
    members = read(folder, "split.csv")
    check(len(members) == len({(r["scenario"], r["sequence"]) for r in members}) == 444,
          "Unexpected membership")
    for r in members:
        check(int(r["scenario"]) in run["split"][r["split"]], "Split leakage")
    cells = {r["cell"]: int(r["stop"])-int(r["start"])-1 for r in members if r["split"] == "test"}
    rows = read(folder, "test.csv")
    summary = json.loads((folder / "summary.json").read_text())
    choices = json.loads((folder / "selected.json").read_text())
    check(len(rows) == 58*7*6, "Missing test rows")
    for case, detail in summary["comparisons"].items():
        k = detail["channel"]["k"]
        rates = {}
        for name, values in detail["policies"].items():
            sub = [r for r in rows if r["case"] == case and r["method"] == name]
            check(len(sub) == 58 and {r["cell"] for r in sub} == set(cells), "Missing pairs")
            for r in sub:
                n = cells[r["cell"]]
                check(int(r["steps"]) == n and int(r["scans"]) == 4+k*n
                      and int(r["readings"]) == 256+n*(4+64*k), "Budget error")
                misses = float(r["miss_pct"]) * n*4*8 / 100
                check(abs(misses-round(misses)) < 1e-8, "Invalid event count")
            for field in ("miss_pct", "worst_link_pct", "p95_db", "mean_db"):
                check(abs(mean(float(r[field]) for r in sub)-values[field]) < 1e-9, field)
            rates[name] = {r["cell"]: float(r["miss_pct"]) for r in sub}
        a, b = [rates[choices[key]] for key in ("conventional", "learned")]
        rng = np.random.default_rng(764)
        samples = []
        for scenario in (7, 8, 9):
            delta = [a[key]-b[key] for key in sorted(a) if key.startswith(f"S{scenario}-")]
            samples.append(rng.choice(delta, size=(10000, len(delta))))
        interval = np.quantile(np.hstack(samples).mean(1), [.025, .975])
        report = detail["paired"]
        np.testing.assert_allclose(interval, [report["lo"], report["hi"]], atol=1e-10)
        check(abs(mean(a.values())-mean(b.values())-report["improvement_pp"]) < 1e-9, case)
    validation = read(folder, "front_input.csv")
    check(len(validation) == 28*19, "Unexpected validation grid")
    scores = {}
    for name in {r["method"] for r in validation}:
        subset = [r for r in validation if r["method"] == name]
        check(len({r["group"] for r in subset}) == 19, "Unpaired validation groups")
        scores[name] = tuple(mean(float(r[k]) for r in subset) for k in ("quality", "cost"))
    front = {name for name, (q, c) in scores.items() if not any(
        u <= q and v <= c and (u < q or v < c) for u, v in scores.values())}
    print("Verified 444 passes, 532 validation rows and 2,436 test rows.")
    print("method,mean_quality,mean_cost")
    for name in sorted(front, key=lambda key: scores[key][1]):
        print(name, *scores[name], sep=",")


if __name__ == "__main__":
    audit(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
