"""
Runs distributed testing for MARVEL Route A exploration policy using Ray.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import ray
import numpy as np
import torch
torch.set_num_threads(1)
import time
import random

from utils.model import PolicyNet
from utils.test_worker import TestWorker
from test_parameter import *


SEED_BASE = int(os.environ.get("MARVEL_EVAL_SEED", 2026))


def run_test():
    device = torch.device("cuda") if USE_GPU else torch.device("cpu")
    global_network = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN).to(device)

    ckpt_file = f"{load_path}/checkpoint.pth" if os.path.isdir(load_path) else load_path
    checkpoint = torch.load(ckpt_file, map_location=device)
    global_network.load_state_dict(checkpoint["policy_model"])

    meta_agents = [Runner.remote(i) for i in range(NUM_META_AGENT)]
    weights = {k: v.detach().cpu() for k, v in global_network.state_dict().items()}

    all_fov = [120]
    all_n_agent = [2, 4, 8]
    all_sensor_range = [10]
    all_utility_range = [range_val * 0.9 for range_val in all_sensor_range]

    for n_agent in all_n_agent:
        for fov in all_fov:
            for sensor_range, utility_range in zip(all_sensor_range, all_utility_range):
                curr_test = 0
                dist_history, explore_rate, success_rate, dist_to_0_90 = [], [], [], []
                all_length_history, all_explored_rate_history, all_overlap_ratio_history = [], [], []

                job_list = []
                for meta_agent in meta_agents:
                    if curr_test < NUM_TEST:
                        job_list.append(meta_agent.job.remote(weights, curr_test, n_agent, fov, sensor_range, utility_range))
                        curr_test += 1

                try:
                    while len(dist_history) < NUM_TEST:
                        done_id, job_list = ray.wait(job_list)
                        done_jobs = ray.get(done_id)

                        for job in done_jobs:
                            metrics, info = job
                            dist_history.append(metrics["travel_dist"])
                            explore_rate.append(metrics["explored_rate"])
                            success_rate.append(metrics["success_rate"])
                            if metrics["dist_to_0_90"]:
                                dist_to_0_90.append(metrics["dist_to_0_90"])
                            all_length_history.extend(metrics["length_history"])
                            all_explored_rate_history.extend(metrics["explored_rate_history"])
                            all_overlap_ratio_history.extend(metrics["overlap_ratio_history"])

                            if curr_test < NUM_TEST:
                                job_list.append(meta_agents[info["id"]].job.remote(weights, curr_test, n_agent, fov, sensor_range, utility_range))
                                curr_test += 1

                    print("|#Test set:", TEST_SET)
                    print("|#Total test:", NUM_TEST)
                    print("|#Number of agents:", n_agent)
                    print("|#FOV (degrees):", fov)
                    print("|#Sensor range (m):", sensor_range)
                    print("|#Average max length:", np.array(dist_history).mean())
                    print("|#Std max length:", np.array(dist_history).std())
                    print("|#Average explored rate:", np.array(explore_rate).mean())
                    print("|#Average success rate:", np.array(success_rate).mean())
                    print("|#Average distance to {} explored:".format(INITIAL_EXPLORED_RATE), np.array(dist_to_0_90).mean())
                    print("|#Std distance to {} explored:".format(INITIAL_EXPLORED_RATE), np.array(dist_to_0_90).std())
                    print("|#Average overlap ratio:", np.array(all_overlap_ratio_history).mean())
                    print("|#Std overlap ratio:", np.array(all_overlap_ratio_history).std(), flush=True)

                except KeyboardInterrupt:
                    print("CTRL_C pressed. Killing remote workers")
                    for a in meta_agents:
                        ray.kill(a)


@ray.remote(num_cpus=1, num_gpus=NUM_GPU / NUM_META_AGENT if USE_GPU else 0)
class Runner(object):
    def __init__(self, meta_agent_id):
        torch.set_num_threads(1)
        self.meta_agent_id = meta_agent_id
        self.device = torch.device("cuda") if USE_GPU else torch.device("cpu")
        self.local_network = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN).to(self.device)

    def set_weights(self, weights):
        self.local_network.load_state_dict(weights)
        self.local_network.eval()

    def do_job(self, episode_number, n_agent, fov, sensor_range, utility_range):
        seed = SEED_BASE + episode_number
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        save_img = (episode_number % SAVE_IMG_GAP == 0) if SAVE_GIFS else False
        worker = TestWorker(
            self.meta_agent_id, self.local_network, episode_number,
            n_agent, fov, sensor_range, utility_range,
            device=self.device, save_image=save_img, greedy=GREEDY,
        )
        worker.run_episode()
        return worker.perf_metrics

    def job(self, weights, episode_number, n_agent, fov, sensor_range, utility_range):
        self.set_weights(weights)
        metrics = self.do_job(episode_number, n_agent, fov, sensor_range, utility_range)
        return metrics, {"id": self.meta_agent_id, "episode_number": episode_number}


if __name__ == "__main__":
    start_time = time.time()
    ray.init(ignore_reinit_error=True)
    for _ in range(NUM_RUN):
        run_test()
    print("Total time taken: {}".format(time.time() - start_time))
