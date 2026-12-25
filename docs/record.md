# Experiment record

## Locked decision

The primary comparison was specified in the [protocol](protocol.md). Training used 8,180 vectors, validation 2,352 and test 10,096. Of 22,828 input rows, 2,200 were excluded by the minimum length, incomplete groups and centre cropping. All 20,628 retained vectors were distinct. Each pass appears in one group. The [manifest](../results/split.csv) uses zero-based, half-open row intervals.

The conventional score is the stored peak minus current serving power in dB plus one point per step of age. We tried age coefficients 0, 0.25 and 1. Learned scores used coefficients 0, 0.01 and 0.04. Exact ties go to the lowest link index after a seeded permutation. Round robin and oldest have no fitted parameters. Validation selected the best coefficient per family. The priority order within 0.25 percentage points was round robin, oldest, drop for conventional rules, and ablation, risk, value for learners. The validation frontier was computed with a Pareto frontier check and recomputed independently by `audit.py`.

## Interpretation

The ranking problem has two sources of error. The receiver may choose the wrong vehicle, and even a well-chosen scan can be old by the time the beam changes. Doubling the scan count and delaying reports had much larger effects than changing the priority function. The learned model did not clear the primary threshold. A common fade changes the measured drop without changing the best beam within a row. The learned risk score resisted this stress better than drop + age, while age alone was insensitive. This secondary result is a diagnostic, with no multiplicity correction.

Training constructs histories for each original pass by holding a previous row's winner for 1 to 12 steps. Each row contributes to all feasible lags. The learned value target assumes successful delivery one step later. It ignores longer-term scheduling externalities. The eight erasure fields in evaluation are simulated draws shared across methods, keyed by row and link. Units of inference are the 58 synthetic groups, never mask repetitions or overlapping training histories.

## Post hoc bound

Let the four stored scan times before row t be a state. Charge one miss for each stored winner more than 3 dB below the current peak. Replace exactly one stored time by t for the next row, and keep the lowest accumulated cost per resulting state. For each link, scan times that would give identical miss sequences on every remaining row are interchangeable. A backward pass constructs these equivalence classes, then a forward pass solves the recurrence. This compression is exact because the action overwrites one entry and future penalties for unchanged entries are identical. The final request is charged but cannot affect any scored row.

The 29.07% bound applies only to the zero-loss, one-step, mandatory adoption model. A system allowed to extrapolate, withhold a report, skip scans or choose arbitrary beams would have a different action space. The bound was added after the primary analysis and did not enter selection.

## Run history

| Stage | Outcome |
|---|---|
| Framework preflight | Five CSI checks and seven frontier checks passed. |
| Validation | The 28 configurations gave two nondominated points. Selected parameters were locked before test analysis. |
| First export | Summary serialisation rejected a NumPy integer after the test table was written. The win counter was converted to a Python integer. |
| Reproduction | The audit exposed a line-ending mismatch in the JSON hash list. The manifest was normalised to LF and the same experiment reproduced the original test CSV byte for byte. No hyperparameters or test scenarios changed. |
| Independent verification | All 18 unit tests passed, including 18 small exhaustive comparisons inside the oracle test. The audit reconstructed the seven paired intervals and checked 2,436 test rows. |

Test table SHA-256 is `abe57e8ce5b7e40d031beeac0bf53424abde7eb41ee3d8edc11195b13e446b20`. The run used a Windows x86-64 CPU, Python 3.12.16 and NumPy 2.3.5. [Run metadata](../results/run.json) records the code hashes and seeds. The original inputs were obtained via GitHub and evaluated with the offline path. The optional raw GitHub download path was not used for the recorded run.
