# Research plan and engineering review

## 1. The decision

A roadside receiver can afford one full sweep per step. Four vehicles need tracking. One link has a conspicuous power drop. Another has an old report. Which one should get the next sweep?

The useful distinction is between predicting trouble and predicting what a new measurement can fix. A link can face a large loss under either action. Training with a recorded sweep permits scoring both hypothetical actions one sample later. In operation the ranker sees only the allowed history.

## 2. What the six projects contributed

Reviews cover the pinned files below, accessed 25 December 2026. They are source inspections. No upstream hardware or full software stack was reproduced.

| Project and evidence | What the code establishes | Design consequence |
|---|---|---|
| [Open 6G AI O-RU 7.2x](https://github.com/fidel-makatia/open-6g-ai-oru-7p2x/blob/b32dd6da4c16c8041c4b9875767d254694071c8e/aerial_validation/run_nvidia_aerial_benchmark.py#L379-L408) | The system-level comparison varies CSI reporting, transmit power and estimation error together. The README links performance to individual subsystems. | Retain its numbered, visual, evidence-first presentation. Change one scheduler at a time with paired inputs. |
| [Tiny Twin OCUDU](https://github.com/ucsdwcsng/Tiny_Twin-OCUDU/blob/cbb37785b9735d655f6f986b056978a6f0c1d55b/openairinterface5g/radio/zmq/README.md) | The driver consumes a trace row per receive callback or accepted write. Timing depends on execution. | Preserve sample order. Never call a replay row a slot or translate it to latency without a clock. Beam powers alone cannot recover complex taps. |
| [SRS Agentic Estimation](https://github.com/rajibdash/srs-agentic-estimation/blob/e4450b078d85727c56e7c5b84819108d0267d26b/pipelines/train_pipeline.py#L61-L99) | The inspected training path builds mock tensors and simulates work. Its targets do not establish measured gains. | Train directly against recorded outcomes. Keep delayed feedback explicit and charge erased requests. No SRS waveform is claimed. |
| [Network-Aware 5G ML](https://github.com/saynakiani68/network-aware-5g-ml/blob/19b0a5ddff964522bc512b343234f34b91b9badb/notebooks/02_network_aware_throughput_modeling.ipynb) | Backward time joins and measurement ages distinguish fresh and stale features. Its target is throughput. | Treat a report's capture time as its timestamp. The current project scores alignment, with no inference about data rates. |
| [V2X AI Beam Prediction Twin](https://github.com/fidel-makatia/v2x-ai-beam-prediction-twin/blob/1f9645df221f98b0f373290f4492f63eba24f07d/06_ai/train_eval.py) | Candidate scoring uses simulated beam histories and geometry. The geographic split checks vehicle position at each decision. | Use whole recorded scenarios. Make the history depend on previous actions. Remove access to unscheduled best-beam reports and GPS. |
| [The AI Telco Engineer](https://github.com/NVlabs/the-ai-telco-engineer/blob/be94f40f4bdd255b3e4dfa8bf32798821813311b/tasks/pilotless/eval/eval.py) | The pilotless evaluation harness separates warm-up and timing from quality evaluation. The framework searches cost and quality jointly. | Keep the evaluator outside candidate policies and publish the validation frontier. The cost here is observations. No NVIDIA workers, GPU tools or model timing measurements are implied. |

## 3. Why this experiment

A neural beam predictor would overlap the V2X twin. A full fronthaul implementation would require independent packet, clock and hardware validation. A synthetic SRS estimator would leave the measurement question unresolved. BeamQueue can test one choice against held-out measurements with an explicit counterfactual and a reproducible CPU budget.

Adaptive tracking and multiuser scheduling already have substantial prior work. [Lee and Ekici](https://opendl.ifip-tc6.org/db/conf/wiopt/wiopt2019/1570519981.pdf) couple alignment overhead to rate constraints under mobility. [Khatibi et al.](https://www.sciencedirect.com/science/article/pii/S1874490726001308) use mobility and path transitions to adapt reuse. [Nalavade et al.](https://arxiv.org/abs/2503.18133) allocate limited transmission beams across queues. Our comparison concerns **one shared observation opportunity**, with no traffic queue or supplied mobility state. It exposes the difference between a risk target and an action-value target under the same delayed observations. The comparison is specific to the work inspected. There is no claim of algorithmic priority.

## 4. Build order and acceptance

| Milestone | Check |
|---|---|
| Establish the input contract | Verify 18 source hashes, positive powers, contiguous IDs and disjoint membership. |
| Freeze the radio decision | [Protocol](protocol.md) defines the measurement budget, clock, erasures, split and go/no-go threshold. |
| Falsify the evaluator | Check flat inputs, a scripted beam jump, a rejected overspend, pending requests and a modified future. |
| Select on validation | Train risk, net value and a feature ablation once. Compare at one and two scans. Lock the one-scan comparison in selected.json. |
| Evaluate and explain | Average paired masks inside each cell. Inspect scenario results, the tail and a nuisance stress. Release an offline replay alongside the numeric record. |

## 5. Next experiment

Use synchronised, timestamped per-user sweeps from the same roadside receiver. Log sweep start and end times, packet delivery times and the cost of obtaining the serving-power reading. Keep one entire capture day sealed. Reapply the same decision threshold and compare a one-sample target with a target integrated until the next expected service. This would test both the shared-clock assumption and whether the one-step learning target is too short.
