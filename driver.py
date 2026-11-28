"""
Main driver script for training / warm-start fine-tuning MARVEL Route A.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
import random
import numpy as np
import torch
torch.set_num_threads(1)
import torch.optim as optim
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import ray

from utils.model import PolicyNet, QNet
from utils.runner import RLRunner
from utils.utils import warmstart_load_state_dict
from parameter import *


class IntentSliceAdam:
    """Applies independent Adam updates with lr_intent to newly expanded columns
    of initial_embedding.weight while zeroing those columns grads for the backbone Adam."""
    def __init__(self, weight_param, base_cols, lr=1e-4, betas=(0.9, 0.999), eps=1e-8):
        self.param = weight_param
        self.base_cols = base_cols
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.step_num = 0
        self.m = None
        self.v = None

    def step_and_zero_slice_grad(self):
        if self.param.grad is None or self.base_cols >= self.param.shape[1]:
            return
        g = self.param.grad.data[:, self.base_cols:].clone()
        self.param.grad.data[:, self.base_cols:] = 0.0
        if self.m is None:
            self.m = torch.zeros_like(g)
            self.v = torch.zeros_like(g)
        self.step_num += 1
        self.m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
        self.v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
        m_hat = self.m / (1.0 - self.beta1 ** self.step_num)
        v_hat = self.v / (1.0 - self.beta2 ** self.step_num)
        self.param.data[:, self.base_cols:].addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.lr)

    def state_dict(self):
        return {
            "step_num": self.step_num,
            "lr": self.lr,
            "m": self.m.detach().cpu() if self.m is not None else None,
            "v": self.v.detach().cpu() if self.v is not None else None,
        }

    def load_state_dict(self, state, device):
        self.step_num = int(state.get("step_num", 0))
        self.m = state["m"].to(device) if state.get("m") is not None else None
        self.v = state["v"].to(device) if state.get("v") is not None else None


def save_checkpoint(
    path,
    global_policy_net,
    global_q_net1,
    global_q_net2,
    log_alpha,
    global_policy_optimizer,
    global_q_net1_optimizer,
    global_q_net2_optimizer,
    log_alpha_optimizer,
    policy_intent_opt,
    q1_intent_opt,
    q2_intent_opt,
    curr_episode,
    total_finetune_episode,
):
    checkpoint = {
        "policy_model": global_policy_net.state_dict(),
        "q_net1_model": global_q_net1.state_dict(),
        "q_net2_model": global_q_net2.state_dict(),
        "log_alpha": log_alpha.detach().cpu(),
        "policy_optimizer": global_policy_optimizer.state_dict(),
        "q_net1_optimizer": global_q_net1_optimizer.state_dict(),
        "q_net2_optimizer": global_q_net2_optimizer.state_dict(),
        "log_alpha_optimizer": log_alpha_optimizer.state_dict(),
        "policy_intent_optimizer": policy_intent_opt.state_dict(),
        "q1_intent_optimizer": q1_intent_opt.state_dict(),
        "q2_intent_optimizer": q2_intent_opt.state_dict(),
        "episode": curr_episode,
        "finetune_episode": total_finetune_episode,
        "node_input_dim": NODE_INPUT_DIM,
        "overlap_penalty_weight": OVERLAP_PENALTY_WEIGHT,
        "n_agents": N_AGENTS,
        "lr": LR,
        "intent_lr": INTENT_LR,
        "updates_per_episode": UPDATES_PER_EPISODE,
    }
    tmp_path = path + ".tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)


def main():
    ray.init(ignore_reinit_error=True)
    print(
        f"Welcome to MARVEL Route A! N_AGENTS={N_AGENTS}, NODE_INPUT_DIM={NODE_INPUT_DIM}, "
        f"LR={LR}, INTENT_LR={INTENT_LR}, UPDATES_PER_EP={UPDATES_PER_EPISODE}, "
        f"OVERLAP_W={OVERLAP_PENALTY_WEIGHT}, LOG_ALPHA={WARMSTART_LOG_ALPHA}, "
        f"MAX_FINETUNE_EPISODES={MAX_FINETUNE_EPISODES}, FOLDER={FOLDER_NAME}",
        flush=True,
    )

    writer = SummaryWriter(train_path)
    os.makedirs(model_path, exist_ok=True)
    os.makedirs(gifs_path, exist_ok=True)
    os.makedirs(load_path, exist_ok=True)

    device = torch.device("cuda") if (USE_GPU_GLOBAL and torch.cuda.is_available()) else torch.device("cpu")
    local_device = torch.device("cuda") if (USE_GPU and torch.cuda.is_available()) else torch.device("cpu")
    print(f"Using driver device={device}, worker device={local_device}", flush=True)

    global_policy_net = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN).to(device)
    global_q_net1 = QNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN, TRAIN_ALGO).to(device)
    global_q_net2 = QNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN, TRAIN_ALGO).to(device)
    log_alpha = torch.FloatTensor([WARMSTART_LOG_ALPHA]).to(device)
    log_alpha.requires_grad = True

    global_target_q_net1 = QNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN, TRAIN_ALGO).to(device)
    global_target_q_net2 = QNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN, TRAIN_ALGO).to(device)

    global_policy_optimizer = optim.Adam(global_policy_net.parameters(), lr=LR)
    global_q_net1_optimizer = optim.Adam(global_q_net1.parameters(), lr=LR)
    global_q_net2_optimizer = optim.Adam(global_q_net2.parameters(), lr=LR)
    log_alpha_optimizer = optim.Adam([log_alpha], lr=1e-4)

    policy_intent_opt = IntentSliceAdam(global_policy_net.initial_embedding.weight, BASE_NODE_INPUT_DIM, lr=INTENT_LR)
    q1_intent_opt = IntentSliceAdam(global_q_net1.initial_embedding.weight, BASE_NODE_INPUT_DIM + 1, lr=INTENT_LR)
    q2_intent_opt = IntentSliceAdam(global_q_net2.initial_embedding.weight, BASE_NODE_INPUT_DIM + 1, lr=INTENT_LR)

    entropy_target = 0.05 * (-np.log(1 / K_SIZE))

    curr_episode = 0
    prev_finetune_episode = 0
    target_q_update_counter = 1

    if USE_WANDB:
        import wandb
        import parameter
        vars(parameter).__delitem__("__builtins__")
        wandb.init(project="Directional", name=FOLDER_NAME, config=vars(parameter), resume="allow")
        wandb.watch([global_policy_net, global_q_net1], log="all", log_freq=1000, log_graph=False)

    ckpt_to_load = None
    if RESUME_CHECKPOINT and os.path.exists(RESUME_CHECKPOINT):
        ckpt_to_load = RESUME_CHECKPOINT
    elif LOAD_MODEL:
        ckpt_to_load = WARMSTART_PATH

    if ckpt_to_load is not None:
        print(f"Loading checkpoint from {ckpt_to_load} ...", flush=True)
        checkpoint = torch.load(ckpt_to_load, map_location=device)
        exp_p = warmstart_load_state_dict(global_policy_net, checkpoint["policy_model"])
        exp_q1 = warmstart_load_state_dict(global_q_net1, checkpoint["q_net1_model"])
        exp_q2 = warmstart_load_state_dict(global_q_net2, checkpoint["q_net2_model"])
        curr_episode = int(checkpoint["episode"])
        if exp_p or exp_q1 or exp_q2:
            print(
                f"Zero-initialized expanded input channels (base episode={curr_episode}). "
                f"Using fresh Adam optimizers (backbone_lr={LR}, intent_lr={INTENT_LR}) and WARMSTART_LOG_ALPHA={WARMSTART_LOG_ALPHA}.",
                flush=True,
            )
            prev_finetune_episode = 0
        else:
            print(f"Resuming expanded Route A checkpoint from episode={curr_episode}.", flush=True)
            log_alpha = checkpoint["log_alpha"].detach().clone().to(device)
            log_alpha.requires_grad = True
            log_alpha_optimizer = optim.Adam([log_alpha], lr=1e-4)
            if "policy_optimizer" in checkpoint:
                global_policy_optimizer.load_state_dict(checkpoint["policy_optimizer"])
                for pg in global_policy_optimizer.param_groups:
                    pg["lr"] = LR
            if "q_net1_optimizer" in checkpoint:
                global_q_net1_optimizer.load_state_dict(checkpoint["q_net1_optimizer"])
                for pg in global_q_net1_optimizer.param_groups:
                    pg["lr"] = LR
            if "q_net2_optimizer" in checkpoint:
                global_q_net2_optimizer.load_state_dict(checkpoint["q_net2_optimizer"])
                for pg in global_q_net2_optimizer.param_groups:
                    pg["lr"] = LR
            if "log_alpha_optimizer" in checkpoint:
                log_alpha_optimizer.load_state_dict(checkpoint["log_alpha_optimizer"])
            if "policy_intent_optimizer" in checkpoint:
                policy_intent_opt.load_state_dict(checkpoint["policy_intent_optimizer"], device)
            if "q1_intent_optimizer" in checkpoint:
                q1_intent_opt.load_state_dict(checkpoint["q1_intent_optimizer"], device)
            if "q2_intent_optimizer" in checkpoint:
                q2_intent_opt.load_state_dict(checkpoint["q2_intent_optimizer"], device)
            prev_finetune_episode = int(checkpoint.get("finetune_episode", 0))

    global_target_q_net1.load_state_dict(global_q_net1.state_dict())
    global_target_q_net2.load_state_dict(global_q_net2.state_dict())
    global_target_q_net1.eval()
    global_target_q_net2.eval()

    meta_agents = [RLRunner.remote(i) for i in range(NUM_META_AGENT)]

    weights_set = [{k: v.detach().to(local_device) for k, v in global_policy_net.state_dict().items()}]

    use_dp = (device.type == "cuda" and torch.cuda.device_count() > 1)
    dp_policy = nn.DataParallel(global_policy_net) if use_dp else global_policy_net
    dp_q_net1 = nn.DataParallel(global_q_net1) if use_dp else global_q_net1
    dp_q_net2 = nn.DataParallel(global_q_net2) if use_dp else global_q_net2
    dp_target_q_net1 = nn.DataParallel(global_target_q_net1) if use_dp else global_target_q_net1
    dp_target_q_net2 = nn.DataParallel(global_target_q_net2) if use_dp else global_target_q_net2

    job_list = []
    dispatched_finetune = 0
    completed_finetune = 0
    for meta_agent in meta_agents:
        if dispatched_finetune < MAX_FINETUNE_EPISODES:
            curr_episode += 1
            dispatched_finetune += 1
            job_list.append(meta_agent.job.remote(weights_set, curr_episode))

    metric_name = ["travel_dist", "success_rate", "explored_rate", "overlap_rate", "collision_count"]
    training_data = []
    perf_metrics = {n: [] for n in metric_name}
    experience_buffer = [[] for _ in range(NUM_EPISODE_BUFFER)]
    start_time = time.time()

    try:
        while len(job_list) > 0:
            done_id, job_list = ray.wait(job_list)
            done_jobs = ray.get(done_id)

            for job in done_jobs:
                job_results, metrics, info = job
                completed_finetune += 1
                total_ft = prev_finetune_episode + completed_finetune
                for i in range(len(experience_buffer)):
                    experience_buffer[i] += job_results[i]
                for n in metric_name:
                    perf_metrics[n].append(metrics[n])

                if dispatched_finetune < MAX_FINETUNE_EPISODES:
                    curr_episode += 1
                    dispatched_finetune += 1
                    job_list.append(meta_agents[info["id"]].job.remote(weights_set, curr_episode))

                if len(experience_buffer[0]) >= MINIMUM_BUFFER_SIZE:
                    if len(experience_buffer[0]) > REPLAY_SIZE:
                        for i in range(len(experience_buffer)):
                            experience_buffer[i] = experience_buffer[i][-REPLAY_SIZE:]

                    indices = range(len(experience_buffer[0]))
                    for _ in range(UPDATES_PER_EPISODE):
                        sample_indices = random.sample(indices, BATCH_SIZE)
                        rollouts = [[experience_buffer[i][index] for index in sample_indices] for i in range(len(experience_buffer))]

                        node_inputs = torch.stack(rollouts[0]).to(device)
                        node_padding_mask = torch.stack(rollouts[1]).to(device)
                        local_edge_mask = torch.stack(rollouts[2]).to(device)
                        current_local_index = torch.stack(rollouts[3]).to(device)
                        current_local_edge = torch.stack(rollouts[4]).to(device)
                        local_edge_padding_mask = torch.stack(rollouts[5]).to(device)
                        frontier_distribution = torch.stack(rollouts[6]).to(device)
                        heading_visited = torch.stack(rollouts[7]).to(device)
                        action = torch.stack(rollouts[8]).to(device)
                        reward = torch.stack(rollouts[9]).to(device)
                        done = torch.stack(rollouts[10]).to(device)
                        next_node_inputs = torch.stack(rollouts[11]).to(device)
                        next_node_padding_mask = torch.stack(rollouts[12]).to(device)
                        next_local_edge_mask = torch.stack(rollouts[13]).to(device)
                        next_current_local_index = torch.stack(rollouts[14]).to(device)
                        next_current_local_edge = torch.stack(rollouts[15]).to(device)
                        next_local_edge_padding_mask = torch.stack(rollouts[16]).to(device)
                        next_frontier_distribution = torch.stack(rollouts[17]).to(device)
                        next_heading_visited = torch.stack(rollouts[18]).to(device)
                        neighbor_best_headings = torch.stack(rollouts[38]).to(device)
                        next_neighbor_best_headings = torch.stack(rollouts[39]).to(device)

                        if TRAIN_ALGO in (2, 3):
                            gt_node_inputs = torch.stack(rollouts[19]).to(device)
                            gt_node_padding_mask = torch.stack(rollouts[20]).to(device)
                            gt_edge_mask = torch.stack(rollouts[21]).to(device)
                            gt_current_index = torch.stack(rollouts[22]).to(device)
                            gt_current_edge = torch.stack(rollouts[23]).to(device)
                            gt_edge_padding_mask = torch.stack(rollouts[24]).to(device)
                            gt_frontier_distribution = torch.stack(rollouts[25]).to(device)
                            gt_heading_visited = torch.stack(rollouts[26]).to(device)
                            gt_next_node_inputs = torch.stack(rollouts[27]).to(device)
                            gt_next_node_padding_mask = torch.stack(rollouts[28]).to(device)
                            gt_next_edge_mask = torch.stack(rollouts[29]).to(device)
                            gt_next_current_index = torch.stack(rollouts[30]).to(device)
                            gt_next_current_edge = torch.stack(rollouts[31]).to(device)
                            gt_next_edge_padding_mask = torch.stack(rollouts[32]).to(device)
                            gt_next_frontier_distribution = torch.stack(rollouts[33]).to(device)
                            gt_next_heading_visited = torch.stack(rollouts[34]).to(device)

                        if TRAIN_ALGO in (1, 3):
                            all_agent_indices = torch.stack(rollouts[35]).to(device)
                            all_agent_next_indices = torch.stack(rollouts[36]).to(device)
                            next_all_agent_next_indices = torch.stack(rollouts[37]).to(device)

                        observation = [
                            node_inputs, node_padding_mask, local_edge_mask, current_local_index,
                            current_local_edge, local_edge_padding_mask, frontier_distribution,
                            heading_visited, neighbor_best_headings,
                        ]
                        next_observation = [
                            next_node_inputs, next_node_padding_mask, next_local_edge_mask,
                            next_current_local_index, next_current_local_edge, next_local_edge_padding_mask,
                            next_frontier_distribution, next_heading_visited, next_neighbor_best_headings,
                        ]

                        if TRAIN_ALGO == 0:
                            state = observation
                            next_state = next_observation
                        elif TRAIN_ALGO == 1:
                            state = [*observation, all_agent_indices, all_agent_next_indices]
                            next_state = [*next_observation, all_agent_next_indices, next_all_agent_next_indices]
                        elif TRAIN_ALGO == 2:
                            state = [
                                gt_node_inputs, gt_node_padding_mask, gt_edge_mask, gt_current_index,
                                gt_current_edge, gt_edge_padding_mask, gt_frontier_distribution,
                                gt_heading_visited, neighbor_best_headings,
                            ]
                            next_state = [
                                gt_next_node_inputs, gt_next_node_padding_mask, gt_next_edge_mask,
                                gt_next_current_index, gt_next_current_edge, gt_next_edge_padding_mask,
                                gt_next_frontier_distribution, gt_next_heading_visited, next_neighbor_best_headings,
                            ]
                        elif TRAIN_ALGO == 3:
                            state = [
                                gt_node_inputs, gt_node_padding_mask, gt_edge_mask, gt_current_index,
                                gt_current_edge, gt_edge_padding_mask, gt_frontier_distribution,
                                gt_heading_visited, neighbor_best_headings, all_agent_indices, all_agent_next_indices,
                            ]
                            next_state = [
                                gt_next_node_inputs, gt_next_node_padding_mask, gt_next_edge_mask,
                                gt_next_current_index, gt_next_current_edge, gt_next_edge_padding_mask,
                                gt_next_frontier_distribution, gt_next_heading_visited, next_neighbor_best_headings,
                                all_agent_next_indices, next_all_agent_next_indices,
                            ]

                        with torch.no_grad():
                            q_values1 = dp_q_net1(*state)
                            q_values2 = dp_q_net2(*state)
                            q_values = torch.min(q_values1, q_values2)

                        logp = dp_policy(*observation)
                        policy_loss = torch.sum(
                            (logp.exp().unsqueeze(2) * (log_alpha.exp().detach() * logp.unsqueeze(2) - q_values.detach())),
                            dim=1,
                        ).mean()

                        global_policy_optimizer.zero_grad()
                        policy_loss.backward()
                        policy_grad_norm = torch.nn.utils.clip_grad_norm_(global_policy_net.parameters(), max_norm=100, norm_type=2)
                        policy_intent_opt.step_and_zero_slice_grad()
                        global_policy_optimizer.step()

                        with torch.no_grad():
                            next_logp = dp_policy(*next_observation)
                            next_q_values1 = dp_target_q_net1(*next_state)
                            next_q_values2 = dp_target_q_net2(*next_state)
                            next_q_values = torch.min(next_q_values1, next_q_values2)
                            value_prime = torch.sum(
                                next_logp.unsqueeze(2).exp() * (next_q_values - log_alpha.exp() * next_logp.unsqueeze(2)),
                                dim=1,
                            ).unsqueeze(1)
                            target_q_batch = reward + GAMMA * (1 - done) * value_prime

                        mse_loss = nn.MSELoss()

                        q_values1 = dp_q_net1(*state)
                        q1 = torch.gather(q_values1, 1, action)
                        q1_loss = mse_loss(q1, target_q_batch.detach()).mean()
                        global_q_net1_optimizer.zero_grad()
                        q1_loss.backward()
                        q_grad_norm = torch.nn.utils.clip_grad_norm_(global_q_net1.parameters(), max_norm=20000, norm_type=2)
                        q1_intent_opt.step_and_zero_slice_grad()
                        global_q_net1_optimizer.step()

                        q_values2 = dp_q_net2(*state)
                        q2 = torch.gather(q_values2, 1, action)
                        q2_loss = mse_loss(q2, target_q_batch.detach()).mean()
                        global_q_net2_optimizer.zero_grad()
                        q2_loss.backward()
                        torch.nn.utils.clip_grad_norm_(global_q_net2.parameters(), max_norm=20000, norm_type=2)
                        q2_intent_opt.step_and_zero_slice_grad()
                        global_q_net2_optimizer.step()

                        entropy = (logp * logp.exp()).sum(dim=-1)
                        alpha_loss = -(log_alpha * (entropy.detach() + entropy_target)).mean()

                        log_alpha_optimizer.zero_grad()
                        alpha_loss.backward()
                        log_alpha_optimizer.step()
                        log_alpha.data.clamp_(-12.0, -1.0)

                        target_q_update_counter += 1

                    perf_data = [np.nanmean(perf_metrics[n]) for n in metric_name]
                    data = [
                        reward.mean().item(),
                        value_prime.mean().item(),
                        policy_loss.item(),
                        q1_loss.item(),
                        (-entropy).mean().item(),
                        policy_grad_norm.item(),
                        q_grad_norm.item(),
                        log_alpha.item(),
                        alpha_loss.item(),
                        *perf_data,
                    ]
                    training_data.append(data)

                if len(training_data) >= SUMMARY_WINDOW:
                    p_intent_rms = global_policy_net.initial_embedding.weight[:, BASE_NODE_INPUT_DIM:].pow(2).mean().sqrt().item()
                    q_intent_rms = global_q_net1.initial_embedding.weight[:, BASE_NODE_INPUT_DIM + 1:].pow(2).mean().sqrt().item()
                    write_to_tensor_board(writer, training_data, total_ft, time.time() - start_time, p_intent_rms, q_intent_rms)
                    training_data = []
                    perf_metrics = {n: [] for n in metric_name}

                weights_set = [{k: v.detach().to(local_device) for k, v in global_policy_net.state_dict().items()}]

                if target_q_update_counter > 64:
                    target_q_update_counter = 1
                    global_target_q_net1.load_state_dict(global_q_net1.state_dict())
                    global_target_q_net2.load_state_dict(global_q_net2.state_dict())
                    global_target_q_net1.eval()
                    global_target_q_net2.eval()

                if total_ft % SAVE_INTERVAL == 0:
                    save_checkpoint(
                        f"./{model_path}/checkpoint.pth",
                        global_policy_net, global_q_net1, global_q_net2, log_alpha,
                        global_policy_optimizer, global_q_net1_optimizer, global_q_net2_optimizer, log_alpha_optimizer,
                        policy_intent_opt, q1_intent_opt, q2_intent_opt,
                        curr_episode, total_ft,
                    )
                if SNAPSHOT_INTERVAL > 0 and total_ft % SNAPSHOT_INTERVAL == 0:
                    snap_path = f"./{model_path}/checkpoint_ft{total_ft}.pth"
                    save_checkpoint(
                        snap_path,
                        global_policy_net, global_q_net1, global_q_net2, log_alpha,
                        global_policy_optimizer, global_q_net1_optimizer, global_q_net2_optimizer, log_alpha_optimizer,
                        policy_intent_opt, q1_intent_opt, q2_intent_opt,
                        curr_episode, total_ft,
                    )
                    print(f"[Snapshot] Saved {snap_path}", flush=True)

        total_ft = prev_finetune_episode + completed_finetune
        save_checkpoint(
            f"./{model_path}/checkpoint.pth",
            global_policy_net, global_q_net1, global_q_net2, log_alpha,
            global_policy_optimizer, global_q_net1_optimizer, global_q_net2_optimizer, log_alpha_optimizer,
            policy_intent_opt, q1_intent_opt, q2_intent_opt,
            curr_episode, total_ft,
        )
        print(f"Training completed! ft_ep={total_ft}, global_ep={curr_episode}, elapsed={time.time()-start_time:.1f}s", flush=True)

    except KeyboardInterrupt:
        print("CTRL_C pressed. Killing remote workers", flush=True)
    finally:
        for a in meta_agents:
            ray.kill(a)
        ray.shutdown()
        if USE_WANDB:
            import wandb
            wandb.finish(quiet=True)


def write_to_tensor_board(writer, tensorboard_data, step_idx, elapsed_sec, p_intent_rms=0.0, q_intent_rms=0.0):
    arr = np.array(tensorboard_data)
    vals = list(np.nanmean(arr, axis=0))
    (
        reward, value, policy_loss, q_value_loss, entropy,
        policy_grad_norm, q_value_grad_norm, log_alpha, alpha_loss,
        travel_dist, success_rate, explored_rate, overlap_rate, collision_count,
    ) = vals

    writer.add_scalar(tag="Losses/Value", scalar_value=value, global_step=step_idx)
    writer.add_scalar(tag="Losses/Policy Loss", scalar_value=policy_loss, global_step=step_idx)
    writer.add_scalar(tag="Losses/Alpha Loss", scalar_value=alpha_loss, global_step=step_idx)
    writer.add_scalar(tag="Losses/Q Value Loss", scalar_value=q_value_loss, global_step=step_idx)
    writer.add_scalar(tag="Losses/Entropy", scalar_value=entropy, global_step=step_idx)
    writer.add_scalar(tag="Losses/Policy Grad Norm", scalar_value=policy_grad_norm, global_step=step_idx)
    writer.add_scalar(tag="Losses/Q Value Grad Norm", scalar_value=q_value_grad_norm, global_step=step_idx)
    writer.add_scalar(tag="Losses/Log Alpha", scalar_value=log_alpha, global_step=step_idx)
    writer.add_scalar(tag="Perf/Reward", scalar_value=reward, global_step=step_idx)
    writer.add_scalar(tag="Perf/Travel Distance", scalar_value=travel_dist, global_step=step_idx)
    writer.add_scalar(tag="Perf/Explored Rate", scalar_value=explored_rate, global_step=step_idx)
    writer.add_scalar(tag="Perf/Success Rate", scalar_value=success_rate, global_step=step_idx)
    writer.add_scalar(tag="Perf/Overlap Rate", scalar_value=overlap_rate, global_step=step_idx)
    writer.add_scalar(tag="Perf/Collision Count", scalar_value=collision_count, global_step=step_idx)
    writer.add_scalar(tag="Weights/Policy Intent RMS", scalar_value=p_intent_rms, global_step=step_idx)
    writer.add_scalar(tag="Weights/QNet Intent RMS", scalar_value=q_intent_rms, global_step=step_idx)
    writer.flush()

    print(
        f"[ft_ep={step_idx:5d} | {elapsed_sec:6.0f}s] "
        f"dist={travel_dist:6.2f} succ={success_rate*100:5.1f}% exp={explored_rate:.4f} "
        f"ov={overlap_rate:.4f} coll={collision_count:.2f} | "
        f"rew={reward:+.3f} q_loss={q_value_loss:.3f} pi_loss={policy_loss:.3f} "
        f"H={entropy:.3f} log_a={log_alpha:.2f} p_gn={policy_grad_norm:.2f} q_gn={q_value_grad_norm:.1f} | "
        f"w_rms=({p_intent_rms:.4f},{q_intent_rms:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
