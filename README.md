# HierFAVG — Distributed Learning Lab

Distributed Systems term project: Federated Learning at the Edge.

## Setup (Windows PowerShell)
Use Python 3.12. From the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy pandas matplotlib streamlit plotly pytest
python -c "from torchvision.datasets import MNIST; MNIST('data',train=True,download=True); MNIST('data',train=False,download=True)"
python -m pytest tests -v
python -m dashboard.auth
python -m streamlit run dashboard/app.py
```
For CPU-only machines install torch and torchvision from the CPU wheel index instead. CUDA is optional.

If PowerShell refuses to run `Activate.ps1`, first run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, which applies to the current window only.

## Dashboard login and privacy
The dashboard is a **single-user research application** and is protected by a username and password. Create the account once, and run the same command to change it or to replace a forgotten password:
```powershell
python -m dashboard.auth
python -m streamlit run dashboard/app.py
```
- Without a valid login, the page shows no results and cannot start experiments. **Log out** is in the sidebar. Reloading the page also ends the session.
- The username and a salted scrypt hash of the password are stored in `.auth/credentials.json`. Git ignores this folder; the password itself is never stored. Anyone who submits or copies the project should leave this folder out and create a new account.
- After 5 failed attempts, login is blocked for up to 60 seconds. Changing the password signs out all sessions.
- **Privacy:** the application uses only MNIST images of handwritten digits and collects no personal information. Streamlit's usage statistics are turned off.
- **Limits:** the dashboard is reachable only from the same computer (`.streamlit/config.toml`). It uses HTTP without encryption, so do not open it to a network. The login protects the dashboard, not the command line or the files: anyone with access to the computer account can still run the programs or replace the credentials file. Messages between the cloud, edges and clients are not authenticated.

## Run a quick comparison
```powershell
python -m src.distributed.runner --algorithm fedavg --rounds 20 --output results/metrics/repro_fedavg.csv
python -m src.distributed.runner --algorithm hierfavg --rounds 10 --edge-steps 2 --output results/metrics/repro_hierfavg.csv
```
These are quick single runs; the reported results come from `experiments.py` below. The defaults are four clients, two edges, 4096 training samples, 1000 test samples, seed 42, one local epoch, SGD with learning rate 0.01 and batch size 64. Clients train on CPU by default; evaluation uses CUDA when available. Cloud delay is 20 ms and edge delay 2 ms per direction. The cloud runs in the parent process; clients and edges use separate spawned processes and localhost TCP. The cloud contacts its children in parallel, and so does each edge; every round waits for its slowest child (synchronous aggregation). Speedup is limited by the number of CPU cores. The dashboard can launch new experiments and displays their output. It also shows the recorded results.

## Edge failure recovery
Stop Edge 2 in the middle of cloud round 5, after its first edge step:
```powershell
python -m src.distributed.runner --algorithm hierfavg --rounds 10 --fail-edge 2 --fail-round 5 --output results/metrics/demo_crash.csv
python -m src.distributed.runner --algorithm hierfavg --rounds 10 --fail-edge 2 --fail-round 5 --fail-mode hang --failure-timeout 20 --output results/metrics/demo_hang.csv
```
A crash is detected when the connection breaks. A hang is detected when the edge does not answer within `--failure-timeout` seconds (default: `--timeout`), which must be longer than a normal round. Once the other edges have answered, the cloud moves the failed edge's clients to the surviving edges and redoes their work from the same global model, so no client is lost or counted twice. The failed edge stays out for the rest of the run. The run stops if no edge is left, if a client fails, or if the cloud fails.

Recovery gives **exactly-once aggregation, not exactly-once execution**. The cloud tracks which clients have been accepted in the round, and checks that the final set is complete. A client whose edge failed may train again, but the lost result is never aggregated. If another edge fails during recovery, only the contributions still missing are redone.

### Metrics
| Column | Meaning |
|---|---|
| `round_seconds` | Time for this cloud round, without evaluation. Its running total is the training time used in comparisons. |
| `elapsed_seconds` | End-to-end time since the first evaluation, including every evaluation but not process startup. |
| `detection_seconds` | Time from sending the request until the failure was noticed. It includes the edge's normal work before the fault, so it is an upper bound on detection latency. |
| `recovery_seconds` | Time spent redoing lost work. Waiting for the other edges to finish is in neither column. If an edge fails during recovery, the two overlap. |
| `cloud_bytes`, `client_edge_bytes`, `total_bytes` | Traffic of **successful RPCs only**, not total network traffic. |
| `failed_cloud_bytes` | Request bytes the cloud sent to edges that then failed. Partly transferred frames and the traffic between a failed edge and its clients cannot be measured and are missing. |

Each CSV has a JSON file with the full configuration, commit SHA, a hash of the source code, and the Python, PyTorch and platform versions.

## Run all experiments
```powershell
python experiments.py
```
This runs every configuration with three seeds on the full test set and writes CSVs, `summary.csv` and plots to `results/final`. It can be stopped and restarted: a finished run is skipped only if its configuration, source code hash, columns, seed, steps and live edges are all as expected. Other results are moved to `results/final/stale` and run again. Plots over time use training time without evaluation. `fedavg_e2` is FedAvg with two local epochs and 10 rounds: it separates the savings from synchronizing less often from the savings due to the edges. With `--slow-ms`, the slow clients are spread over the edges.

The recorded runs used Windows 11, Python 3.12.10, PyTorch 2.11.0+cu128 and 32 logical CPU cores, with training on the CPU and evaluation on CUDA. They were produced by commit `f8d931f`; the training code has not changed since. On a computer without CUDA the evaluation device differs, so the script moves the recorded results to `stale` and repeats every run. Exact accuracies may also differ on other hardware or library versions.

To see the results, run `python -m streamlit run dashboard/app.py`. The dashboard shows means over seeds and individual runs in separate tabs.

## Results
All 36 runs (12 combinations of configuration and data distribution, seeds 42, 43 and 44) are in `results/final`. Each trains for 20 local epochs in total on 4,096 MNIST images and is tested on all 10,000 test images. Values are mean ± sample standard deviation over the three seeds. Traffic did not vary between seeds.

| Configuration | Meaning |
|---|---|
| `fedavg` | 20 cloud rounds, 1 local epoch |
| `fedavg_e2` | 10 cloud rounds, 2 local epochs |
| `hierfavg` | 10 cloud rounds, 2 edge steps, 1 local epoch |
| `hierfavg_crash` | `hierfavg`, Edge 2 crashes in cloud round 5 |
| `hierfavg_hang` | `hierfavg`, Edge 2 stops answering in cloud round 5, 20 s timeout |
| `fedavg_slow`, `hierfavg_slow` | Two of the four clients delayed by 500 ms per request (IID only) |

| Data | Configuration | Accuracy (%) | Cloud traffic (MB) | Total traffic (MB) | Training time (s) | Elapsed time (s) |
|---|---|---|---|---|---|---|
| IID | `fedavg` | 90.77 ± 0.62 | 13.53 | 13.53 | 6.34 ± 0.05 | 24.40 ± 0.09 |
| IID | `fedavg_e2` | 90.66 ± 0.61 | 6.77 | 6.77 | 5.81 ± 0.05 | 15.56 ± 0.09 |
| IID | `hierfavg` | 90.72 ± 0.60 | 3.38 | 16.92 | 6.18 ± 0.08 | 15.97 ± 0.07 |
| IID | `hierfavg_crash` | 90.74 ± 0.60 | 2.54 | 16.07 | 8.16 ± 1.26 | 18.65 ± 1.84 |
| IID | `hierfavg_hang` | 90.74 ± 0.60 | 2.54 | 16.07 | 28.10 ± 0.36 | 38.60 ± 0.95 |
| IID | `fedavg_slow` | 90.77 ± 0.62 | 13.53 | 13.53 | 17.89 ± 0.31 | 37.16 ± 0.79 |
| IID | `hierfavg_slow` | 90.72 ± 0.60 | 3.38 | 16.92 | 17.49 ± 0.21 | 27.60 ± 0.29 |
| non-IID | `fedavg` | 79.46 ± 3.03 | 13.53 | 13.53 | 8.28 ± 0.11 | 26.90 ± 0.16 |
| non-IID | `fedavg_e2` | 75.22 ± 1.32 | 6.77 | 6.77 | 7.80 ± 0.14 | 17.84 ± 0.12 |
| non-IID | `hierfavg` | 74.66 ± 2.49 | 3.38 | 16.92 | 8.07 ± 0.17 | 18.62 ± 0.85 |
| non-IID | `hierfavg_crash` | 80.18 ± 1.97 | 2.54 | 16.07 | 8.52 ± 0.08 | 18.81 ± 0.20 |
| non-IID | `hierfavg_hang` | 80.18 ± 1.97 | 2.54 | 16.07 | 27.59 ± 0.59 | 37.58 ± 0.61 |

Traffic counts successful RPCs only. Training time excludes evaluation; elapsed time includes it.

### Communication
| IID | non-IID |
|---|---|
| ![Accuracy against cloud traffic, IID](results/final/accuracy_vs_traffic_iid.png) | ![Accuracy against cloud traffic, non-IID](results/final/accuracy_vs_traffic_non-iid.png) |

One model transfer is about 0.085 MB. Counting transfers explains the traffic:

| | Cloud transfers | Client-edge transfers | Total |
|---|---|---|---|
| `fedavg` | 20 rounds × 4 clients × 2 = 160 | 0 | 160 |
| `fedavg_e2` | 10 × 4 × 2 = 80 | 0 | 80 |
| `hierfavg` | 10 × 2 edges × 2 = 40 | 10 × 2 steps × 4 clients × 2 = 160 | 200 |

Compared with standard FedAvg, HierFAVG therefore sends **75% less cloud traffic but 25% more total successful traffic**. Half of the cloud traffic is saved by synchronizing half as often, which `fedavg_e2` achieves without edges. The edges then halve the rest, because two edges contact the cloud instead of four clients. HierFAVG is useful when cloud links are more expensive than links to the edge, not when total traffic matters.

### Training time
| IID | non-IID |
|---|---|
| ![Accuracy against training time, IID](results/final/accuracy_vs_time_iid.png) | ![Accuracy against training time, non-IID](results/final/accuracy_vs_time_non-iid.png) |

**`fedavg_e2` had the shortest training time** for both distributions and every seed. HierFAVG was not meaningfully faster than FedAvg. Elapsed time looks much better for HierFAVG and `fedavg_e2` mainly because they are evaluated 10 times instead of 20, so it must not be used to compare training speed.

### Accuracy
With IID data all methods reach about the same accuracy. With non-IID data, HierFAVG was below FedAvg for every seed, by 4.0 to 6.1 percentage points, and close to `fedavg_e2`. This is consistent with less frequent global averaging, which lets the models drift apart when clients hold different digits. Three seeds are too few for a strong statistical claim.

The non-IID failure runs ended 4.8 to 6.1 points above `hierfavg` without a failure. **This does not mean that edge failure improves accuracy.** With only two edges, the surviving edge serves all four clients after the failure. Each edge step then averages all clients, which is the same aggregation schedule as FedAvg after every local epoch, and the accuracy is close to FedAvg. With more edges, or if clients were lost, this effect would not be expected in the same form. The price is a single edge that carries the whole load and has no backup. With IID data the failure made no visible difference.

### Edge failure and recovery
| IID | non-IID |
|---|---|
| ![Failure recovery, IID](results/final/failure_recovery_iid.png) | ![Failure recovery, non-IID](results/final/failure_recovery_non-iid.png) |

| Data | Configuration | Detection (s) | Recovery (s) | Failed cloud requests (MB) |
|---|---|---|---|---|
| IID | `hierfavg_crash` | 0.50 ± 0.08 | 0.72 ± 0.15 | 0.085 |
| IID | `hierfavg_hang` | 20.03 ± 0.00 | 0.68 ± 0.07 | 0.085 |
| non-IID | `hierfavg_crash` | 0.56 ± 0.04 | 0.67 ± 0.08 | 0.085 |
| non-IID | `hierfavg_hang` | 20.03 ± 0.00 | 0.66 ± 0.12 | 0.085 |

In all 12 failure runs, the test loss after the failure round was **identical** to the run without a failure for the same seed. This supports the claim that no client contribution was lost or counted twice. Later rounds differ slightly because the clients are grouped differently.

A crash made the failure round 0.5 to 0.8 s longer than the median of rounds 1 to 4 in the same run. A hang added about 20 s, almost all of it waiting for the timeout. Cloud traffic is lower after a failure only because one edge instead of two contacts the cloud.

### Stragglers
![Slow clients, IID](results/final/stragglers_iid.png)

HierFAVG did not reduce the effect of slow clients. Both methods are synchronous, so every aggregation waits for the slowest client.

### All 36 runs
| Data | Configuration | Accuracy (%), seed 42 | 43 | 44 | Training time (s), seed 42 | 43 | 44 |
|---|---|---|---|---|---|---|---|
| IID | `fedavg` | 90.10 | 90.91 | 91.31 | 6.37 | 6.37 | 6.28 |
| IID | `fedavg_e2` | 89.96 | 90.95 | 91.07 | 5.75 | 5.85 | 5.82 |
| IID | `hierfavg` | 90.05 | 90.89 | 91.21 | 6.17 | 6.10 | 6.27 |
| IID | `hierfavg_crash` | 90.07 | 90.90 | 91.24 | 6.70 | 8.77 | 9.00 |
| IID | `hierfavg_hang` | 90.07 | 90.90 | 91.24 | 27.79 | 28.01 | 28.49 |
| IID | `fedavg_slow` | 90.10 | 90.91 | 91.31 | 18.24 | 17.76 | 17.68 |
| IID | `hierfavg_slow` | 90.05 | 90.89 | 91.21 | 17.68 | 17.27 | 17.51 |
| non-IID | `fedavg` | 76.13 | 80.19 | 82.06 | 8.36 | 8.33 | 8.16 |
| non-IID | `fedavg_e2` | 73.75 | 75.59 | 76.32 | 7.66 | 7.78 | 7.95 |
| non-IID | `hierfavg` | 71.79 | 76.21 | 75.97 | 8.01 | 7.95 | 8.27 |
| non-IID | `hierfavg_crash` | 77.93 | 81.03 | 81.59 | 8.51 | 8.45 | 8.61 |
| non-IID | `hierfavg_hang` | 77.93 | 81.03 | 81.59 | 27.98 | 27.88 | 26.92 |

The computer became slower during the experiments: from `hierfavg_crash`, IID, seed 43 onwards, normal rounds took about 0.8 s instead of 0.6 s, including rounds before the failure. This explains most of the difference in training time between `hierfavg_crash` and `hierfavg` with IID data. Times should not be compared between IID and non-IID, and small differences between configurations are not reliable. Accuracy and traffic are not affected.

## Limitations
**System:** the cloud is a single point of failure; a client failure stops the run; a failed edge cannot rejoin; a slow but healthy edge can be marked as failed if the timeout is too short; slow clients are balanced over the initial edges only, not after a failure. The dashboard requires a login, but messages between nodes have no authentication or encryption, and there is no formal privacy guarantee, so use only trusted local peers. Other transport errors stop the run, and the processes are then cleaned up.

**Measurement:** all processes share one computer, its CPU cores and one copy of the dataset. Network delays are artificial. Timings exclude process startup. TCP/IP headers, partly transferred frames and the traffic between a failed edge and its clients are not counted. Detection time includes normal work before the fault. The local runner in `src/algorithms` estimates payload sizes instead of measuring frames.

**Experiments:** three seeds, one small CNN, a subset of MNIST, four clients and two edges. Runs were not repeated in random order. Only one failure per run can be injected from the command line; repeated failures are covered by tests with simulated edges. All clients use the same shuffle seed within a step.
