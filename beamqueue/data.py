"""Reconstruct disjoint virtual cells. Time is a row ordinal, never a clock."""
import csv
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BASE = "https://raw.githubusercontent.com/jmoraispk/Position-Beam-Prediction/a95188eb527b94cc93d83e0b56d0f8cc27ae4dbf/Gathered_data_DEV/"
SPLITS = {"train": (1, 2, 3, 5), "validation": (4, 6), "test": (7, 8, 9)}
SIZES = (2422, 2974, 1487, 1867, 2300, 915, 856, 4043, 5964)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def acquire(directory, fetch=False):
    directory.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((DATA / "sha256.json").read_text())
    for name, expected in manifest.items():
        path = directory / name
        if not path.exists() and fetch:
            with urllib.request.urlopen(BASE + name, timeout=60) as stream:
                content = stream.read()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"Unexpected download for {name}")
            path.write_bytes(content)
        if not path.exists():
            raise FileNotFoundError(f"Missing {name}. Use --fetch or supply --raw.")
        if sha(path) != expected:
            raise ValueError(f"Checksum mismatch for {path}")


def partition(ids, power, scenario):
    ids = np.asarray(ids)
    if ids.ndim != 1 or not np.isfinite(ids).all() or (ids != ids.astype(int)).any():
        raise ValueError("Invalid sequence IDs")
    if power.shape != (len(ids), 64) or not np.isfinite(power).all() or (power <= 0).any():
        raise ValueError("Expected a finite positive linear power matrix, N x 64")
    cuts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
    if len(np.unique(ids)) != len(cuts) - 1:
        raise ValueError("Fragmented sequence")
    runs = sorted((b - a, int(ids[a]), a) for a, b in zip(cuts, cuts[1:]) if b - a >= 16)
    rng = np.random.default_rng(731 + scenario)
    for i in range(0, len(runs) - 3, 4):
        t = int(runs[i][0])
        key = f"S{scenario}-{1+i//4:02d}"
        members, traces = [], []
        for j in rng.permutation(4):
            length, seq, start = runs[i + j]
            left = int(start + (length - t) // 2)
            members.append(dict(cell=key, scenario=scenario, link=len(members),
                                sequence=seq, source_rows=int(length), start=left, stop=left+t))
            traces.append(10 * np.log10(power[left:left+t].astype(float)))
        yield key, members, np.stack(traces, axis=1)


def cells(directory, split):
    traces, members = {}, []
    for s in SPLITS[split]:
        def read(kind):
            path = directory / f"scenario{s}_{kind}_1-{SIZES[s-1]}.npy"
            return np.load(path, allow_pickle=False)
        ids = read("seq_index")
        if ids.size != SIZES[s-1]:
            raise ValueError("Unexpected row count")
        for key, rows, x in partition(ids, read("unit1_pwr_60ghz"), s):
            traces[key] = x
            members.extend(dict(split=split, **row) for row in rows)
    return traces, members


def nuisance(traces):
    with (DATA / "immerse.csv").open() as stream:
        offsets = np.array([r[2:] for r in csv.reader(stream)], float)
    offsets -= np.median(offsets, axis=1, keepdims=True)
    result = {}
    for i, (key, x) in enumerate(traces.items()):
        idx = np.linspace(0, 239, len(x)).round().astype(int)
        bias = offsets[(4*i + np.arange(4)) % len(offsets)][:, idx].T
        result[key] = x + bias[..., None]
    return result
