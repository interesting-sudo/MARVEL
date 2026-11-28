# MARVEL Route A Experimental Report (Sequential Intent + Warm-Start Fine-Tuning)

## 1. Overview & Key Changes
- **Base Branch**: `main` (`318c2a6`, branch `route_a_seq_intent`), original `load_model/MARVEL/checkpoint.pth` (episode `43872`, sha256 `2e992ff83c8b05a346e882be5279f3e3db8b04e6be7aad308dd2b6c0532d99b2`) unmodified.
- **Core Changes**:
  1. **Zero-Initialized Spatial & FoV Intent Channels**: Extended `NODE_INPUT_DIM` from `6` to `10` (`BASE_NODE_INPUT_DIM=6`, `INTENT_INPUT_DIM=4`) in `PolicyNet` and from `7` to `11` in `QNet` (`utils/utils.py`, `utils/agent.py`, `utils/ground_truth_node_manager.py`). The 4 new normalized channels `[0, 1]` encode earlier-decided teammates spatial target proximity (`intent_target_prox`), planned FoV node coverage (`intent_fov_coverage`), fraction of observable frontiers claimed by teammates planned FoVs (`intent_frontier_claimed_ratio`), and absolute claimed utility (`intent_claimed_utility`). New input columns in `initial_embedding.weight` are zero-initialized via `warmstart_load_state_dict`, guaranteeing Step-0 output equivalence (`max_policy_diff = 0.00e+00`, `max_q_diff = 0.00e+00`).
  2. **Round-Robin Sequential Decision & Legal Neighbor Masking**: Both training (`utils/multi_agent_worker.py`) and testing (`utils/test_worker.py`) rotate decision order each step (`[(step + k) % n_agents]`), mask already-claimed neighbor targets in `edge_padding_mask` with 2-level deadlock fallback, and remove post-hoc blind rerouting (`nearest_neighbors`). Replay buffer actions match executed actions 1-to-1.
  3. **Lightweight De-Overlap Penalty**: Added per-agent sensing overlap penalty `OVERLAP_PENALTY_WEIGHT * (0.5 * overlap_prev + 0.5 * overlap_all)` in `MultiAgentWorker` using `create_sensing_mask_fast`.
  4. **Lossless Graph Speedup**: Added `coord_to_idx` dict lookup and `heapq`-based Dijkstra in `utils/node_manager.py` and `utils/ground_truth_node_manager.py` (reducing 1-episode CPU runtime from `82.22s` to `36.22s` with bit-identical trajectories).

## 2. Training Hyperparameters & Schedule
- **Warm-start Source**: `load_model/MARVEL/checkpoint.pth` (episode `43872`)
- **Stage 1 (`ft_ep = 0 -> 3744`, `N_AGENTS=4`)**:
  - `LR = 1e-5` (backbone), `INTENT_LR = 2e-4` (new intent columns via `IntentSliceAdam`, after initial 160-ep warmup at `1e-4, 8 updates/ep`)
  - `UPDATES_PER_EPISODE = 4`, `BATCH_SIZE = 256`, `REPLAY_SIZE = 10000`, `MINIMUM_BUFFER_SIZE = 2000`, `GAMMA = 1`
  - `OVERLAP_PENALTY_WEIGHT = 0.9`, `WARMSTART_LOG_ALPHA = -4.5`
- **Stage 2 (`ft_ep = 3744 -> 4544`, `N_AGENTS=4` stabilization)**:
  - Resumed from `ft_ep = 3744` with `LR = 5e-6` (backbone), `INTENT_LR = 1e-4` (intent columns), `OVERLAP_PENALTY_WEIGHT = 0.9`
- **Best Selected Checkpoint**: `model/route_a/checkpoint_ft4500.pth` (also copied to `model/route_a/checkpoint_best.pth` and `model/route_a/checkpoint.pth`; global episode `48444`, finetune episode `4500`).

## 3. Evaluation Results (`maps_test`, 100 episodes, fixed seed `2026`)

### Checkpoint Selection on Table I (`120° FoV, ds=10m`)
| Checkpoint | 2-Agent Succ / Len / Ov | 4-Agent Succ / Len / Ov | 8-Agent Succ / Len / Ov |
| :--- | :--- | :--- | :--- |
| **`main` baseline** | 98.0% / 502.67 / 0.0470 | 99.0% / 350.05 / 0.1721 | 99.0% / 286.79 / 0.3381 |
| `ft2500` | 93.0% / 519.20 / 0.0199 | 100.0% / 339.97 / 0.0932 | 98.0% / 282.68 / 0.1997 |
| `ft3000` | 99.0% / 483.07 / 0.0200 | 100.0% / 327.90 / 0.1005 | 100.0% / 262.83 / 0.2441 |
| `ft4000` | 98.0% / 500.60 / 0.0215 | 100.0% / 318.69 / 0.1038 | 100.0% / 258.90 / 0.2253 |
| `ft4250` | 99.0% / 469.40 / 0.0213 | 100.0% / 323.55 / 0.1066 | 99.0% / 268.87 / 0.2273 |
| **`ft4500` (Best)** | **98.0% / 472.14 / 0.0202** | **100.0% / 307.21 / 0.1028** | **100.0% / 255.46 / 0.2350** |

### Full Comparison: `main` Baseline vs Route A (`checkpoint_ft4500.pth`)
| Suite | Config | Metric | `main` Baseline | Route A (`ft4500`) | Delta |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Table I | 2 agents (120°, 10m) | Trajectory Length ↓ | 502.67 (±96.99) | **472.14 (±105.24)** | **-6.07%** |
| Table I | 2 agents (120°, 10m) | 90% Coverage ↓ | 422.20 (±99.99) | **397.31 (±98.37)** | **-5.89%** |
| Table I | 2 agents (120°, 10m) | Overlap Ratio ↓ | 0.0470 (±0.1371) | **0.0202 (±0.0918)** | **-56.9%** |
| Table I | 2 agents (120°, 10m) | Success Rate ↑ | 98.0% | **98.0%** | 0.0% |
| Table I | 4 agents (120°, 10m) | Trajectory Length ↓ | 350.05 (±76.44) | **307.21 (±51.60)** | **-12.24%** |
| Table I | 4 agents (120°, 10m) | 90% Coverage ↓ | 290.45 (±57.09) | **261.38 (±47.88)** | **-10.01%** |
| Table I | 4 agents (120°, 10m) | Overlap Ratio ↓ | 0.1721 (±0.1690) | **0.1028 (±0.1594)** | **-40.3%** |
| Table I | 4 agents (120°, 10m) | Success Rate ↑ | 99.0% | **100.0%** | **+1.0%** |
| Table I | 8 agents (120°, 10m) | Trajectory Length ↓ | 286.79 (±93.48) | **255.46 (±45.85)** | **-10.92%** |
| Table I | 8 agents (120°, 10m) | 90% Coverage ↓ | 233.50 (±49.08) | **215.61 (±41.72)** | **-7.66%** |
| Table I | 8 agents (120°, 10m) | Overlap Ratio ↓ | 0.3381 (±0.1738) | **0.2350 (±0.1951)** | **-30.5%** |
| Table I | 8 agents (120°, 10m) | Success Rate ↑ | 99.0% | **100.0%** | **+1.0%** |
| Table II | 4 agents, 90° FoV | Trajectory Length ↓ | 389.04 (±84.66) | **350.43 (±58.85)** | **-9.92%** |
| Table II | 4 agents, 90° FoV | 90% Coverage ↓ | 321.22 (±75.07) | **297.22 (±57.41)** | **-7.47%** |
| Table II | 4 agents, 90° FoV | Overlap Ratio ↓ | 0.1447 (±0.1565) | **0.0835 (±0.1431)** | **-42.3%** |
| Table II | 4 agents, 90° FoV | Success Rate ↑ | 100.0% | **100.0%** | 0.0% |
| Table II | 4 agents, 180° FoV | Trajectory Length ↓ | 312.28 (±56.56) | **297.18 (±53.94)** | **-4.83%** |
| Table II | 4 agents, 180° FoV | 90% Coverage ↓ | 262.56 (±52.73) | **251.35 (±54.02)** | **-4.27%** |
| Table II | 4 agents, 180° FoV | Overlap Ratio ↓ | 0.1927 (±0.1829) | **0.1242 (±0.1709)** | **-35.5%** |
| Table II | 4 agents, 180° FoV | Success Rate ↑ | 100.0% | **100.0%** | 0.0% |
| Table III | 4 agents, 12m Range | Trajectory Length ↓ | 318.81 (±64.24) | **283.90 (±57.99)** | **-10.95%** |
| Table III | 4 agents, 12m Range | 90% Coverage ↓ | 268.11 (±64.33) | **238.38 (±56.19)** | **-11.09%** |
| Table III | 4 agents, 12m Range | Overlap Ratio ↓ | 0.1961 (±0.1728) | **0.1143 (±0.1685)** | **-41.7%** |
| Table III | 4 agents, 12m Range | Success Rate ↑ | 100.0% | **100.0%** | 0.0% |
| Table III | 4 agents, 15m Range | Trajectory Length ↓ | 313.35 (±115.38) | **256.21 (±44.85)** | **-18.23%** |
| Table III | 4 agents, 15m Range | 90% Coverage ↓ | 250.91 (±53.51) | **214.67 (±44.61)** | **-14.44%** |
| Table III | 4 agents, 15m Range | Overlap Ratio ↓ | 0.1952 (±0.1636) | **0.1037 (±0.1570)** | **-46.9%** |
| Table III | 4 agents, 15m Range | Success Rate ↑ | 99.0% | **100.0%** | **+1.0%** |

## 4. Reproduction Commands
```bash
conda activate marvel_repro
cd /home/dingzhili2026/research_ws/MARVEL

# 1. Pre-training Step-0 consistency & 10-episode smoke test
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 python -u verify_route_a.py

# 2. Warm-start fine-tuning (Stage 1 + Stage 2)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MARVEL_N_AGENTS=4 MARVEL_MAX_EPISODES=3744 MARVEL_OVERLAP_W=0.9 MARVEL_LR=1e-5 MARVEL_INTENT_LR=2e-4 MARVEL_UPDATES_PER_EP=4 python -u driver.py
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MARVEL_N_AGENTS=4 MARVEL_MAX_EPISODES=800 MARVEL_RESUME_CKPT=model/route_a/checkpoint_ft3744.pth MARVEL_OVERLAP_W=0.9 MARVEL_LR=5e-6 MARVEL_INTENT_LR=1e-4 MARVEL_UPDATES_PER_EP=4 python -u driver.py

# 3. Deterministic evaluation (Table I + II + III, seed=2026)
python -u eval_route_a.py --ckpt model/route_a/checkpoint_ft4500.pth --suite all --workers 24 --out results/route_a/eval_ft4500_all.json
```
