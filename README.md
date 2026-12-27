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
python -m streamlit run dashboard/app.py
```
For CPU-only machines install torch and torchvision from the CPU wheel index instead. CUDA is optional.

## Reproduce the main comparison
```powershell
python -m src.distributed.runner --algorithm fedavg --rounds 20 --output results/metrics/repro_fedavg.csv
python -m src.distributed.runner --algorithm hierfavg --rounds 10 --edge-steps 2 --output results/metrics/repro_hierfavg.csv
```
The defaults are four clients, two edges, 4096 training samples, 1000 test samples, seed 42, one local epoch, SGD with learning rate 0.01 and batch size 64. Clients train on CPU by default; evaluation uses CUDA when available. Cloud delay is 20 ms and edge delay 2 ms per direction. The cloud runs in the parent process; clients and edges use separate spawned processes and localhost TCP. The cloud contacts its children in parallel, and so does each edge; every round waits for its slowest child (synchronous aggregation). Speedup is limited by the number of CPU cores. The dashboard can launch new experiments and displays their output.

## Edge failure recovery
Stop Edge 2 in the middle of cloud round 5, after its first edge step:
```powershell
python -m src.distributed.runner --algorithm hierfavg --rounds 10 --fail-edge 2 --fail-round 5 --output results/metrics/demo_crash.csv
python -m src.distributed.runner --algorithm hierfavg --rounds 10 --fail-edge 2 --fail-round 5 --fail-mode hang --failure-timeout 20 --output results/metrics/demo_hang.csv
```
A crash is detected when the connection breaks. A hang is detected when the edge does not answer within `--failure-timeout` seconds (default: `--timeout`), which must be longer than a normal round. Once the other edges have answered, the cloud moves the failed edge's clients to the surviving edges and redoes their work from the same global model, so no client is lost or counted twice. The failed edge stays out for the rest of the run. The run stops if no edge is left, if a client fails, or if the cloud fails.

The CSV records `round_seconds`, `recovery_seconds` (from detection to the end of the redone work) and `live_edges`. Traffic from the failed attempt is not counted.

## Run all experiments
```powershell
python experiments.py
```
This runs every configuration with three seeds on the full test set and writes CSVs, `summary.csv` and plots to `results/final`. Finished runs are skipped, so it can be stopped and restarted. `fedavg_e2` is FedAvg with two local epochs and 10 rounds: it separates the savings from synchronizing less often from the savings due to the edges. With `--slow-ms`, the slow clients are spread over the edges.

## Results and limitations
Recorded CSVs belong in `results/metrics`. The extended IID run achieved 88.1% HierFAVG accuracy versus 87.6% FedAvg, with 75% less cloud traffic and 25% more total application-frame traffic. These are single-run observations. Timings exclude process startup; network delays are artificial and TCP/IP headers are not counted. Local algorithm runs estimate payload sizes rather than measuring TCP frames. Data stays with client training processes logically, but all processes share one machine and dataset storage. No formal privacy guarantee, authentication, encryption or recovery from client or cloud failures is provided. Other transport errors stop the run and processes cleaned up on failure. Use only trusted local peers.
