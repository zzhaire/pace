# PACE: A Pricing-Aware Cluster Engine for Minimizing GPU Hours via Patience

> **Paper**: *PACE: A Pricing-Aware Cluster Engine for Minimizing GPU Hours via Patience*  
> Zheyuan Zhang\*, Zhiwei Yu\*, ChengZe Du, Ying Zhou, Heng Xu, Jialong Li  
> (\* Equal contribution)

PACE is a cost-oriented GPU cluster scheduling framework that minimizes total GPU hours by maximizing resource density through controlled interference. Unlike traditional schedulers that prioritize job speed or enforce strict resource exclusivity, PACE introduces an **Interference-Aware Unit Pricing (IAUP)** model and a **Topology-Aware Patience** mechanism to jointly manage fragmentation and communication overhead.

Large-scale trace-driven simulations show PACE reduces total GPU consumption by up to **54.2%** versus Rack-Aware and **12.3%** versus Pollux, while maintaining job fairness.

---

## Repository Structure

```
.
├── config/
│   └── config.py              # Cluster, task, simulator, and scheduler configs
├── core/
│   ├── cluster.py             # Cluster model (racks, GPUs, topology penalty)
│   ├── gpu.py                 # GPU resource model
│   ├── rack.py                # Rack model
│   └── task.py                # Task lifecycle (PENDING → RUNNING → COMPLETED)
├── schedulers/
│   ├── base.py                # Abstract Scheduler base class
│   ├── first_fit.py           # First-Fit baseline
│   ├── best_fit.py            # Best-Fit / Rack-Aware baseline
│   ├── rack_aware.py          # Rack-Aware (topology-first) baseline
│   ├── min_gpu_time.py        # MinGPUTime greedy baseline
│   ├── pollux.py              # Pollux (interference-aware, co-adaptive)
│   └── pace.py                    # PACE: BFD pre-sort + IAUP scoring + Patience mechanism
├── exp/
│   ├── run_scalability.py         # Scalability stress test (N = 100–1000)
│   ├── run_scalability_completion.py  # Run-to-completion analysis
│   ├── run_sensitivity.py         # Interference sensitivity analysis
│   └── run_pareto.py              # Cost-speed Pareto frontier scan
├── utils/
│   ├── task_generator.py      # Synthetic workload generator
│   ├── metrics.py             # Metrics collection and CSV export
│   ├── plotter.py             # Gantt chart plotter
│   └── plotting/              # Per-figure plot scripts (Fig 5–9 in paper)
├── simulator.py               # Event-driven scheduler simulator
├── main.py                    # Single-run and --run-all entry point
├── run_experiments.sh         # Shell wrapper for all paper experiments
├── results/                   # Output CSVs and figures (auto-generated)
└── requirements.txt
```

---

## Installation

```bash
pip install -r requirements.txt
```

Python ≥ 3.9 is required.

---

## Quick Start

### Run a single scheduler

```bash
python main.py --scheduler pace   # PACE (ours)
python main.py --scheduler pollux
python main.py --scheduler rack-aware
python main.py --scheduler min-gpu-time
python main.py --scheduler best-fit
python main.py --scheduler first-fit
```

### Compare all schedulers side-by-side

```bash
python main.py --run-all
```

Results are written to `results/` as CSV files and a `comparison.csv` summary.

---

## Reproducing Paper Experiments

Use the shell script to reproduce any figure in the paper:

```bash
# All experiments (Figures 5–9)
./run_experiments.sh all

# Individual experiments
./run_experiments.sh scalability    # Figure 5 — end-to-end scalability
./run_experiments.sh completion     # Figure 5 (bar) + Figure 6 — JCT CDF
./run_experiments.sh sensitivity    # Figure 8 — interference robustness
./run_experiments.sh pareto         # Figure 9 — cost-speed Pareto frontier

# Re-plot from existing CSV data (no re-simulation)
./run_experiments.sh plot
```

Each sub-command runs the corresponding `exp/run_*.py` script and then the matching `utils/plotting/plot_*.py` script. Output figures are saved to `results/`.

---

## Configuration

All experiment parameters live in [config/config.py](config/config.py). The defaults reproduce the paper's cluster setup:

| Parameter | Default | Description |
|---|---|---|
| `num_racks` | 8 | Number of racks in the cluster |
| `gpus_per_rack` | 8 | GPUs per rack (64 GPUs total) |
| `gpu_memory` | 80 GB | HBM capacity per GPU (A100-class) |
| `intra_rack_penalty` | 1.4 | δ\_intra — intra-rack cross-node communication overhead |
| `inter_rack_penalty` | 2.1 | δ\_inter — cross-rack communication overhead |
| `num_tasks` | 100 | Tasks per experiment run |
| `seed` | 42 | Random seed for reproducibility |
| `patience_threshold` | 1.1 | PACE: topology penalty threshold before deferring |
| `starvation_limit` | 2000 s | PACE: maximum queue wait before forced allocation |

The `sharing_penalty_map` in `SimulatorConfig` encodes η(k) — the hardware efficiency function for k co-located tasks on one GPU:

```python
{1: 1.0, 2: 0.85, 3: 0.65, 4: 0.40, 5: 0.20}
```

---

## Output Format

Each scheduler run produces three CSV files in `results/`:

| File | Contents |
|---|---|
| `summary_<scheduler>.csv` | Aggregate metrics: total GPU time, avg JCT, avg wait, starved tasks |
| `tasks_<scheduler>.csv` | Per-task: submission/start/completion time, JCT, wait, allocated GPUs |
| `timeline_<scheduler>.csv` | Time-series: GPU utilization, running/pending task counts |

A merged `comparison.csv` is produced when `--run-all` is used.

### Key metrics

- **Total GPU Time** (`Ctotal`): sum of GPU-seconds across all tasks — the primary optimization target. Lower is better.
- **Average JCT**: mean job completion time from submission to finish. Lower is better.
- **Average Wait Time**: mean queuing delay before execution starts. Lower is better.
- **Starved Tasks**: tasks that exceeded the starvation threshold. Fewer is better.

---

## Scheduler Overview

| Scheduler | Key | Description |
|---|---|---|
| `first-fit` | Baseline | Allocate to first node by index; topology-blind |
| `best-fit` | Baseline | Pack onto most-loaded node; no topology awareness |
| `rack-aware` | Baseline | Mandate intra-rack placement; queue if unavailable |
| `min-gpu-time` | Baseline | Greedy minimization of per-task GPU time |
| `pollux` | Adaptive | Co-adaptive scheduling; adjusts GPU count by goodput curve |
| `pace` | **PACE (ours)** | BFD pre-sort + IAUP scoring + Patience mechanism |

**PACE** extends Pollux with:
1. **BFD Pre-sort** — schedules memory-heavy, multi-GPU jobs first to prevent fragmentation.
2. **IAUP scoring** — unit cost `C = 1 / (k × η(k))` quantifies the marginal cost of co-location; the ROI score `S = Speed^α / C_total` selects the best placement.
3. **Patience mechanism** — defers allocation when the best candidate's topology penalty exceeds `patience_threshold`; falls back to immediate allocation once `starvation_limit` is reached.

---

## Implementing a Custom Scheduler

Subclass `Scheduler` from [schedulers/base.py](schedulers/base.py):

```python
from schedulers.base import Scheduler
from typing import List, Dict
from core.task import Task

class MyScheduler(Scheduler):
    def schedule(self, pending_tasks: List[Task], current_time: float) -> Dict[str, List[str]]:
        allocations = {}
        for task in pending_tasks:
            gpus = self._pick_gpus(task)   # your logic here
            if gpus and self.allocate(task, gpus):
                allocations[task.task_id] = gpus
        return allocations
```

Register it in [schedulers/\_\_init\_\_.py](schedulers/__init__.py) and [main.py](main.py) to use it via `--scheduler`.

---

## Citation

If you use this codebase, please cite:

```bibtex
@inproceedings{zhang2025pace,
  title     = {PACE: A Pricing-Aware Cluster Engine for Minimizing GPU Hours via Patience},
  author    = {Zhang, Zheyuan and Yu, Zhiwei and Du, ChengZe and Zhou, Ying and Xu, Heng and Li, Jialong},
  year      = {2025}
}
```
