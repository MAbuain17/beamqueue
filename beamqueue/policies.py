"""A small squared-error gradient booster and causal priority functions."""
import numpy as np

# age, drop since scan, drop since previous sample, scan margin, edge distance
CUTS = ((1, 2, 3, 4, 6, 9), (-2, 0, 1, 2, 3, 4, 6, 9),
        (-2, -1, 0, 1, 2, 4), (.2, .5, 1, 2, 3, 6), (4, 10, 16, 24))
GRID = {"round_robin": [0], "oldest": [0], "drop": [0, .25, 1],
        "blind": [0, .01, .04], "risk": [0, .01, .04], "value": [0, .01, .04]}


def features(age, reference, serving, previous, margin, beam):
    return np.stack([age, reference-serving, previous-serving,
                     margin, np.minimum(beam, 63-beam)], axis=-1)


def examples(traces):
    """Enumerate feasible held-beam histories. Only training sees both outcomes."""
    blocks = []
    for x in traces.values():
        peak = x.max(2)
        margin = peak - np.partition(x, -2, axis=2)[:, :, -2]
        beam = x.argmax(2)
        u = np.arange(4)
        for lag in range(1, min(13, len(x)-1)):
            t = np.arange(lag, len(x)-1)[:, None]
            old = beam[t-lag, u]
            obs = features(np.full_like(old, lag), peak[t-lag, u], x[t,u,old],
                           x[t-1,u,old], margin[t-lag,u], old)
            hold = (peak[t+1,u] - x[t+1,u,old] > 3).astype(float)
            scan = (peak[t+1,u] - x[t+1,u,beam[t,u]] > 3).astype(float)
            blocks.append(np.concatenate((obs, hold[..., None], (hold-scan)[..., None]), 2))
    return np.concatenate(blocks).reshape(-1, 7)


def fit(rows, mode):
    # At each depth select a single split shared across nodes (oblivious trees).
    allowed = (0, 3, 4) if mode == "blind" else range(5)
    cuts = [(i, v) for i in allowed for v in CUTS[i]]
    masks = np.array([rows[:, i] > v for i, v in cuts], dtype=np.int8)
    y = rows[:, 5 if mode == "risk" else 6]
    model = {"bias": float(y.mean()), "trees": []}
    residual = y - y.mean()
    for _ in range(32):
        leaf = np.zeros(len(y), np.int8)
        tests = []
        for depth in range(2):
            def score(mask):
                idx = 2*leaf + mask
                totals = np.bincount(idx, weights=residual)
                return (totals**2 / (np.bincount(idx) + 20)).sum()
            j = int(np.argmax([score(mask) for mask in masks]))
            tests.append(cuts[j])
            leaf = 2*leaf + masks[j]
        weights = .15*np.bincount(leaf, weights=residual, minlength=4)
        weights /= np.bincount(leaf, minlength=4) + 20
        residual -= weights[leaf]
        model["trees"].append([tests, weights.tolist()])
    return model


def compile_model(model):
    tests, weights = zip(*model["trees"])
    axes, cuts = np.array(tests).transpose(2, 0, 1)
    return model["bias"], axes.astype(int), cuts, np.asarray(weights)


def predict(model, x):
    bias, axes, cuts, weights = model
    bits = x[..., axes] > cuts
    leaf = 2*bits[..., 0] + bits[..., 1]
    return bias + weights[np.arange(len(weights)), leaf].sum(axis=-1)


def priority(name, bonus, x, model, t, k):
    age = x[..., 0]
    if name == "round_robin":
        return np.broadcast_to(-((np.arange(4) - (t-1)*k) % 4), age.shape)
    if name == "oldest":
        return age
    if name == "drop":
        return x[..., 1] + bonus*age
    return predict(model, x) + bonus*age
