"""
Deterministic fixed-seed evaluator for MARVEL Route A (and comparison against main baseline).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import random
import time
import numpy as np
import torch
torch.set_num_threads(1)
import ray

from utils.model import PolicyNet
from utils.test_worker import TestWorker
from test_parameter import NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN

SEED_BASE = 2026


@ray.remote(num_cpus=1)
class EvalRunner:
    def __init__(self, meta_agent_id, node_input_dim):
        torch.set_num_threads(1)
        self.meta_agent_id = meta_agent_id
        self.device = torch.device("cpu")
        self.local_network = PolicyNet(node_input_dim, EMBEDDING_DIM, NUM_ANGLES_BIN).to(self.device)

    def job(self, weights, episode_number, n_agent, fov, sensor_range, utility_range):
        seed = SEED_BASE + episode_number
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.local_network.load_state_dict(weights)
        self.local_network.eval()
        worker = TestWorker(
            self.meta_agent_id,
            self.local_network,
            episode_number,
            n_agent,
            fov,
            sensor_range,
            utility_range,
            device=self.device,
            save_image=False,
            greedy=True,
        )
        worker.run_episode()
        return worker.perf_metrics, {"id": self.meta_agent_id, "episode_number": episode_number}


def eval_config(meta_agents, weights, n_agent, fov, sensor_range, num_test=100):
    utility_range = sensor_range * 0.9
    curr_test = 0
    dist_history, explore_rate, success_rate, dist_to_0_90 = [], [], [], []
    all_overlap_ratio_history = []
    ep_overlap_means = []

    job_list = []
    for meta_agent in meta_agents:
        if curr_test < num_test:
            job_list.append(meta_agent.job.remote(weights, curr_test, n_agent, fov, sensor_range, utility_range))
            curr_test += 1

    completed = 0
    while completed < num_test:
        done_id, job_list = ray.wait(job_list)
        done_jobs = ray.get(done_id)
        for metrics, info in done_jobs:
            completed += 1
            dist_history.append(float(metrics["travel_dist"]))
            explore_rate.append(float(metrics["explored_rate"]))
            success_rate.append(float(metrics["success_rate"]))
            if metrics["dist_to_0_90"]:
                dist_to_0_90.append(float(metrics["dist_to_0_90"]))
            all_overlap_ratio_history.extend([float(x) for x in metrics["overlap_ratio_history"]])
            ep_overlap_means.append(float(np.mean(metrics["overlap_ratio_history"])))
            if curr_test < num_test:
                job_list.append(meta_agents[info["id"]].job.remote(weights, curr_test, n_agent, fov, sensor_range, utility_range))
                curr_test += 1

    res = {
        "n_agent": n_agent,
        "fov": fov,
        "sensor_range": sensor_range,
        "num_test": num_test,
        "traj_len_mean": float(np.mean(dist_history)),
        "traj_len_std": float(np.std(dist_history)),
        "cov90_mean": float(np.mean(dist_to_0_90)) if dist_to_0_90 else None,
        "cov90_std": float(np.std(dist_to_0_90)) if dist_to_0_90 else None,
        "overlap_step_mean": float(np.mean(all_overlap_ratio_history)),
        "overlap_step_std": float(np.std(all_overlap_ratio_history)),
        "overlap_ep_mean": float(np.mean(ep_overlap_means)),
        "explored_rate_mean": float(np.mean(explore_rate)),
        "success_rate_pct": float(np.mean(success_rate) * 100.0),
    }
    return res


def print_comparison(results, baseline_path):
    baseline = {}
    if baseline_path and os.path.exists(baseline_path):
        with open(baseline_path, "r") as f:
            baseline = json.load(f)

    header = f"{'Config':<16} | {'Succ%':>7} | {'TrajLen (Base)':>20} | {'90%Cov (Base)':>20} | {'Overlap (Base)':>20}"
    print("\n" + header)
    print("-" * len(header))
    for name, r in results.items():
        b = baseline.get(name)
        if b:
            t_delta = (r["traj_len_mean"] - b["traj_len_mean"]) / b["traj_len_mean"] * 100.0
            c_delta = (r["cov90_mean"] - b["cov90_mean"]) / b["cov90_mean"] * 100.0 if (r["cov90_mean"] and b["cov90_mean"]) else 0.0
            o_delta = (r["overlap_step_mean"] - b["overlap_step_mean"]) / b["overlap_step_mean"] * 100.0
            t_str = f"{r['traj_len_mean']:6.2f} ({t_delta:+5.2f}%)"
            c_str = f"{r['cov90_mean']:6.2f} ({c_delta:+5.2f}%)" if r["cov90_mean"] else "   N/A"
            o_str = f"{r['overlap_step_mean']:.4f} ({o_delta:+5.1f}%)"
            s_str = f"{r['success_rate_pct']:5.1f}/{b['success_rate_pct']:4.1f}"
        else:
            t_str = f"{r['traj_len_mean']:6.2f}"
            c_str = f"{r['cov90_mean']:6.2f}" if r["cov90_mean"] else "   N/A"
            o_str = f"{r['overlap_step_mean']:.4f}"
            s_str = f"{r['success_rate_pct']:5.1f}%"
        print(f"{name:<16} | {s_str:>7} | {t_str:>20} | {c_str:>20} | {o_str:>20}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="model/route_a/checkpoint.pth")
    parser.add_argument("--suite", type=str, default="table1", choices=["table1", "table23", "all", "spot"])
    parser.add_argument("--num_test", type=int, default=100)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--out", type=str, default="results/route_a/eval_results.json")
    parser.add_argument("--baseline", type=str, default="results/route_a_baseline/baseline_results.json")
    args = parser.parse_args()

    t0 = time.time()
    ray.init(ignore_reinit_error=True)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    in_dim = int(ckpt["policy_model"]["initial_embedding.weight"].shape[1])
    assert in_dim == NODE_INPUT_DIM, f"Checkpoint dim {in_dim} != NODE_INPUT_DIM {NODE_INPUT_DIM}"
    net = PolicyNet(in_dim, EMBEDDING_DIM, NUM_ANGLES_BIN)
    net.load_state_dict(ckpt["policy_model"])
    weights = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    print(f"Loaded {args.ckpt} (episode={ckpt.get('episode')}, ft_ep={ckpt.get('finetune_episode')})", flush=True)

    meta_agents = [EvalRunner.remote(i, in_dim) for i in range(args.workers)]

    table1 = [
        ("TableI_2ag", 2, 120, 10),
        ("TableI_4ag", 4, 120, 10),
        ("TableI_8ag", 8, 120, 10),
    ]
    table23 = [
        ("TableII_fov90", 4, 90, 10),
        ("TableII_fov180", 4, 180, 10),
        ("TableIII_r12", 4, 120, 12),
        ("TableIII_r15", 4, 120, 15),
    ]
    if args.suite == "table1":
        configs = table1
    elif args.suite == "table23":
        configs = table23
    elif args.suite == "spot":
        configs = [("TableI_4ag", 4, 120, 10), ("TableI_8ag", 8, 120, 10)]
    else:
        configs = table1 + table23

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    results = {}
    for name, n_ag, fov, sr in configs:
        print(f"=== Evaluating {name} (n={n_ag}, fov={fov}, r={sr}, num_test={args.num_test}) ===", flush=True)
        res = eval_config(meta_agents, weights, n_ag, fov, sr, num_test=args.num_test)
        res["ckpt"] = args.ckpt
        res["episode"] = ckpt.get("episode")
        res["finetune_episode"] = ckpt.get("finetune_episode")
        results[name] = res
        print(json.dumps(res), flush=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

    print_comparison(results, args.baseline)
    print(f"\nCompleted in {time.time() - t0:.1f}s", flush=True)
    for a in meta_agents:
        ray.kill(a)
    ray.shutdown()


if __name__ == "__main__":
    main()
