"""Post hoc diagnostic. Exact minimum misses with one sweep, delay one, no erasures."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from beamqueue.data import acquire, cells
from beamqueue.experiment import table
from beamqueue.replay import Batch, Channel


def costs(x):
    """miss[t, u, s] is the miss at row t using the winning beam from row s."""
    best = x.argmax(-1)
    return (x.max(-1)[:, :, None] -
            x[:, np.arange(4)[:, None], best.T] > 3).astype(int)


def optimum(x):
    miss = costs(x)
    # States are equivalence classes of previous sweep times. Two times are
    # interchangeable on a link if all their remaining miss indicators agree.
    tail = np.zeros((4, len(x)), int)
    classes = {}
    for t in range(len(x)-1, 0, -1):
        key = 2*tail + miss[t]
        tail = np.array([np.unique(row, return_inverse=True)[1] for row in key])
        classes[t] = tail
    states = {(0, 0, 0, 0): 0}
    for t in range(1, len(x)):
        # Values before this step are minimal accumulated costs per class.
        # Decode current miss and following suffix class using any member.
        lookup = []
        for u in range(4):
            _, reps = np.unique(classes[t][u], return_index=True)
            nxt = classes[t+1][u] if t+1 < len(x) else np.zeros(len(x), int)
            lookup.append(list(zip(miss[t,u,reps].tolist(), nxt[reps].tolist())))
        if t == 1:
            states = {tuple(classes[t][:,0]): 0}
        after = {}
        for state, total in states.items():
            decoded = [lookup[u][state[u]] for u in range(4)]
            score = total + sum(z[0] for z in decoded)
            if t == len(x)-1:
                after[()] = min(score, after.get((), score))
                continue
            held = [z[1] for z in decoded]
            for u in range(4):
                updated = held.copy()
                updated[u] = int(classes[t+1][u,t])
                k = tuple(updated)
                if k not in after or score < after[k]:
                    after[k] = score
        states = after
    return states[()]


def exhaustive(x):
    """Small-instance reference using explicit beam IDs and all action strings."""
    best = x.argmax(2)
    answer = 4*len(x)
    for actions in product(range(4), repeat=len(x)-2):
        held = best[0].copy()
        total = 0
        for t in range(1, len(x)):
            total += (x[t].max(1)-x[t, np.arange(4), held] > 3).sum()
            if t < len(x)-1:
                u = actions[t-1]
                held[u] = best[t,u]
        answer = min(answer, total)
    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--out", type=Path, default=Path("scratch/oracle.csv"))
    args = parser.parse_args()
    acquire(args.raw)
    x, _ = cells(args.raw, "test")
    batch = Batch(x, repeats=1)
    ch = Channel(loss=0)
    base = batch.run("round_robin", channel=ch)
    rows = []
    for r in batch.metrics(base, ch):
        key = r["cell"]
        count = optimum(x[key])
        floor = 100*count/(4*r["steps"])
        if floor > r["miss_pct"]+1e-9:
            raise ValueError("A feasible policy beat the oracle")
        rows.append(dict(cell=key, observations=4*r["steps"], misses=count,
                         oracle_pct=floor, round_robin_pct=r["miss_pct"]))
    table(args.out, rows)
    print("No-loss oracle and round robin (%)",
          np.mean([[r["oracle_pct"], r["round_robin_pct"]] for r in rows], axis=0))
