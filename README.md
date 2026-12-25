# BeamQueue (`beamqueue`)

**With one 64-beam sweep per step across four moving links, which link should a 60 GHz receiver refresh under delayed and erased feedback?**

![BeamQueue overview](docs/figures/showcase_01_flagship_cover_1080p.png)

> **Executive Summary:** On **DeepSense 6G** measured 60 GHz power traces (scenarios `1–9`, `20,628` retained 64-beam vectors, `58` held-out four-link cells across scenarios `7–9`), a gradient-boosted risk ranker (`learned risk`) and a conventional power-drop + age rule (`drop + age`) perform identically under the primary replay (`d = 1`, `10%` report loss, `K = 1` sweep/step): **`41.64%` vs. `41.70%` misses** (`> 3 dB` below the instantaneous best beam; **`+0.06 pp`**, 95% paired bootstrap CI **`[-0.31, +0.43]`**, `30/58` cells). Because the `1.0 pp` improvement threshold was not met, the receiver keeps the simple rule. **Feedback delay and scan budget dominate ranker choice:** adding one step of delay (`d = 1 → 2`) jumps `drop + age` misses from **`41.70%` to `56.07%`**, while adding a second sweep (`K = 1 → 2`) drops misses to **`23.73%`**. Under an artificial common-mode fade stress drawn from **IMMERSE** industrial RSRP traces, `drop + age` degrades to `46.88%` while `learned risk` stays at **`41.77%` (`+5.11 pp`, CI `[+4.00, +6.28]`, `48/58` cells)** and pure age (`oldest`) remains invariant at `41.28%`. An exact dynamic-programming oracle with full future knowledge and zero erasures still misses **`29.07%`** under the same one-sweep, one-step-delay loop.

---

## Key Results

| Evaluation | Metric | Result | Reference / Note |
| :--- | :--- | :--- | :--- |
| Dataset & split | Retained DeepSense 6G vectors (`S1–S9`) | `20,628` / `22,828` | `34` train · `19` val · `58` test cells (`444` passes) |
| Primary comparison | `learned risk` vs. `drop + age` (`d=1, 10%, K=1`) | `41.64%` vs. `41.70%` | `+0.06 pp`, CI `[-0.31, +0.43]`, `30/58` cells |
| Decision | `1.0 pp` improvement rule | Keep `drop + age` | CI crosses zero; `oldest` reaches `41.28%` |
| Delay sweep | `drop + age` at `d = 1 → 2 → 3` | `41.70% → 56.07% → 64.38%` | `+22.68 pp` penalty for two extra steps of lag |
| Erasure sweep | `drop + age` at `loss = 0% → 10% → 30%` | `39.13% → 41.70% → 47.57%` | 8 paired erasure masks per cell |
| Scan budget | `drop + age` at `K = 1 → 2` sweeps/step | `41.70% → 23.73%` | `-17.97 pp` for `+64` readings/step |
| Common-fade stress | `learned risk` vs. `drop + age` (IMMERSE) | `41.77%` vs. `46.88%` | `+5.11 pp`, CI `[+4.00, +6.28]`, `48/58` cells |
| Oracle lower bound | Exact DP (`d=1, loss=0%, K=1`, full future) | `29.07%` misses | vs. `38.90%` round robin (`9.83 pp` ceiling gap) |
| Validation frontier | Nondominated among `28` configs | `risk/0.04/k1`, `drop/1/k2` | `35.19%` @ `78.2` · `25.70%` @ `142.2` readings/step |
| Verification | Unit tests & independent table audit | `18 / 18` pass | `532` val rows, `2,436` test rows verified |

---

## Architecture

![Receiver loop, feedback queue, and offline evaluator](docs/figures/showcase_02_system_architecture.png)

A miss is counted when the serving beam is more than `3 dB` below the instantaneous best recorded beam on that sample (`10 log₁₀` of linear power, no noise floor subtracted). Each four-link cell costs `256` initial readings plus `(N − 1) × (4 + 64K)` readings, charging failed and terminal requests alike. At most one sweep can be in flight per link. An interactive offline trace viewer is included in [`BeamQueue.html`](BeamQueue.html).

---

## Conditions & Stress Tests

![Paired effects and absolute miss rates across seven conditions](docs/figures/showcase_03_conditions_and_stress.png)

### Primary Policy Table (`d = 1`, `10%` loss, `K = 1`, `58` held-out groups)

| Priority rule | Misses ↓ | Mean loss | Group P95 | Worst-link misses | S7 (`4`) | S8 (`20`) | S9 (`34`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Round robin | `41.97%` | `3.02 dB` | `8.17 dB` | `47.24%` | `21.45%` | `37.69%` | `46.91%` |
| Oldest report | `41.28%` | `2.96 dB` | `8.04 dB` | `45.76%` | `20.95%` | `36.69%` | `46.37%` |
| **Drop + age *(locked conv.)*** | **`41.70%`** | **`3.06 dB`** | **`8.35 dB`** | **`46.48%`** | **`20.48%`** | **`36.85%`** | **`47.05%`** |
| **Learned risk *(locked ML)*** | **`41.64%`** | **`3.06 dB`** | **`8.30 dB`** | **`46.53%`** | **`19.50%`** | **`36.69%`** | **`47.15%`** |
| Learned value | `41.28%` | `3.03 dB` | `8.25 dB` | `45.84%` | `19.49%` | `36.62%` | `46.59%` |
| Value (no ΔP ablation) | `41.18%` | `2.95 dB` | `8.10 dB` | `45.45%` | `20.49%` | `36.85%` | `46.17%` |

Each learner uses `32` depth-two boosted trees (squared loss, step size `0.15`, leaf regularization `20`) trained on `85,920` causal training histories from scenarios `1, 2, 3, 5`. The ablation (`blind`, removing both power-change features) had the lowest test miss rate, while validation selected `learned risk` prior to testing.

## Oracle Bound & Scenario Breakdown

![Oracle lower bound, scenarios, and validation Pareto frontier](docs/figures/showcase_04_oracle_and_scenarios.png)

- **Why `29.07%` is unavoidable:** under zero erasures, `d = 1` delivery, `K = 1` sweep/step, and mandatory adoption of a scan's winner, even an omniscient dynamic program using exact equivalence-class state compression cannot avoid nearly three-quarters of round-robin misses (`38.90%`).
- **Scenario dominance:** Scenario `9` contributes `34` of `58` held-out groups, has the highest miss rate (`47.05%`–`47.15%`), and flips the sign of `risk` vs. `drop + age` relative to Scenarios `7` and `8`.
- **Common-mode fade interpretation:** the IMMERSE stress adds measured industrial RSRP offsets identically across all 64 beams on one link, leaving the true best beam unchanged. `drop + age` misreads the common drop as beam misalignment and wastes sweeps (`46.88%` misses, `57.71%` worst-link). Pure age (`oldest`) and the power-change ablation (`blind`) stay unchanged.

---

## Figures

| | |
| :---: | :---: |
| ![Primary six-policy comparison](docs/figures/fig1_policy_comparison_primary.png) | ![Delay, erasure, and budget sweeps](docs/figures/fig2_delay_and_budget_sweep.png) |
| ![Common-fade stress test](docs/figures/fig3_common_fade_stress.png) | ![Oracle DP gap across 58 cells](docs/figures/fig4_oracle_gap_by_cell.png) |

---

## Repository Layout & Reproduction

```text
beamqueue/
├── beamqueue/
│   ├── data.py                # DeepSense 6G loader, integrity checks, deterministic grouping
│   ├── replay.py              # Delayed/erased sweep queue, reading accounting, offline scorer
│   ├── policies.py            # Round robin, oldest, drop+age, boosted-tree risk/value/ablation
│   └── experiment.py          # Training histories, validation frontier, locked test runner
├── tests/
│   ├── test_core.py           # Budget, delay, erasure, causality, and label tests (15 checks)
│   └── test_oracle.py         # Exact DP vs. exhaustive enumeration on short traces (3 checks)
├── data/
│   ├── immerse.csv            # Resampled IMMERSE common-fade offsets (CC BY 4.0)
│   ├── sha256.json            # Hashes for 18 pinned DeepSense 6G NumPy arrays
│   └── README.md              # Data provenance and upstream source terms
├── results/                   # Locked summary.json, selected.json, test/validation/oracle CSVs
├── docs/                      # protocol.md, record.md, research.md, figures/, SVGs
├── audit.py                   # Independent check of split, frontier, hashes, and bootstrap CIs
├── oracle.py                  # Exact zero-erasure DP lower bound
├── figures.py                 # Rebuilds docs/*.svg and BeamQueue.html from results/
├── figures_showcase.py        # Rebuilds docs/figures/*.png from results/
├── BeamQueue.html             # Self-contained offline trace explorer
├── pyproject.toml             # Package metadata (Apache-2.0)
└── requirements.txt           # numpy==2.3.5
```

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python audit.py results
```

Full rerun from upstream recordings (see [`data/README.md`](data/README.md) for source terms):

```sh
python -m beamqueue.experiment --fetch --out scratch
python audit.py scratch
python oracle.py --raw raw --out scratch/oracle.csv
python figures.py
python figures_showcase.py  # requires matplotlib and pandas
```

## Scope & Limitations

- **Synthetic multi-link clock:** each cell groups four separately recorded passes onto one simulated clock; simultaneous multiuser interference, airtime, and throughput are not modeled.
- **No physical timestamps or calibrated absolute powers:** recordings provide 64 linear powers in sample order; `d` counts sample steps, not milliseconds.
- **Conditional uncertainty:** `10,000` paired bootstrap resamples operate over the `58` constructed groups within scenarios `7–9`; shared roads or devices can correlate groups.
- **Secondary stress control:** IMMERSE offsets test sensitivity to nuisance common-mode attenuation without claiming time, carrier, or site alignment.

## Data & License

- **Primary data:** [DeepSense 6G](https://arxiv.org/abs/2211.09769) via [Position-Beam-Prediction](https://github.com/jmoraispk/Position-Beam-Prediction) (raw arrays excluded; fetched by SHA-256).
- **Sensitivity control:** [IMMERSE](https://github.com/tudo-cni/immerse_dataset) (M. Haferkamp et al., IEEE Globecom Workshops 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- **License:** original source code under [Apache-2.0](LICENSE). Upstream recordings retain their respective source licenses (see [`data/README.md`](data/README.md)).
