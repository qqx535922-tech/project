# Experiment protocol and implementation traceability

The manuscript specifies fixed model/training parameters in Table III and the evaluation design in Sections IV-C–G. This repository fixes the remaining implementation parameters to make the reproduction executable and comparable across settings. These values are not claims about undocumented settings of the original experiments.

## Design decisions

- Study bounds: Beijing uses the original project bounds; Porto uses the fixed WGS84 rectangle in README. Public OSM GraphML is snapshotted locally at preparation time, with recorded hash. The vocabulary preserves directed parallel edges.
- HMM: radius 150 m, emission sigma 30 m, transition beta 50 m, up to 8 candidates. Viterbi uses emission distance and network-vs-observed displacement. Consecutive duplicate states collapse; skipped road links are not silently filled in.
- Road topology: GAT self-loops are representation-only. Hard transition masking uses true directed neighbors. Dead-end episodes are marked failed, assigned penalty 10 during training, and excluded transparently from paired evaluations with success counts.
- Cohort: fixed training sizes 32000, 6400, 64000; sample totals ceiling(N/0.75), training N, remainder test. Seed 42. Preparation errors on insufficient eligible trajectories; no resizing to match target budgets silently.
- Generation: public start segment, trip length uniformly sampled over [5,200], hour and weekday independently uniform and held across each trip. Training experiment seeds 42/43/44; sensitive Poisson/noise RNGs use separately generated private seeds, not stored. GPU and DP randomness prevent guarantee of bitwise replay.
- HD uses projected road geometry vertices (km); length JSD uses 1 km histogram bins, natural logarithms for JSD and MI. MI is empirical paired-position mutual information.
- MIA: balanced 300 train/test candidates, nearest-HD score to synthetic pool of 1,000 independent public-conditioned attempts, actual successful pool count reported. Exact implementation is potentially expensive.
- Sensitivity: from 300 fixed clean held-out trips, Original/Down-2/Down-4/noise(20 m) observations are rematched, then the same checkpoint is used for hard-mask on/off with shared conditions. Matched-HD compares perturbed mapping against original mapped road sequence. The held-out cohort was already successfully matched, so Original MSR is expected to be 100% when rematching deterministically on the same graph; this differs from the manuscript's reported Original MSR in two datasets.
- Report: three seeds, sample SD, Student-t 95% CI; paper-style bar error bars are sample SD. External baseline metrics are only accepted from real predictions; the repository does not supply or emulate their training code.

## Paper mapping

| Manuscript | Implementation |
|---|---|
| III-A/B and Eq. 1 | preprocess.py, road_graph.py, map_matching.py |
| III-B/C Eq. 2–12 | models.py: GATLayer, Generator |
| III-D Eq. 13–15 | models.py: Discriminator |
| III-E Eq. 16–18 | train.py |
| III-F Eq. 19–21 | privacy.py, train.py |
| IV-C/E Eq. 22–25 | metrics.py, evaluate.py |
| IV-F | models.py variant, run_experiments.py |
| IV-G Eq. 26 | sensitivity.py |
| Tables V–X and Figures 2–4 | summarize.py, report.py |

## DP scope

The mechanism assumes trajectory add/remove adjacency on the prepared training set, fixed public sampling rate/schedule, and ideal randomized Gaussian sampling. DP-SGD is implemented explicitly with joint per-record norm clipping. NumPy/PyTorch PRNGs are research-grade, not cryptographically audited. Run configuration and released models are separate from private lab logs. Real-data evaluation, raw preprocessing counts, timing side channels, private trajectories and multiple model releases are not covered by a single training budget.
