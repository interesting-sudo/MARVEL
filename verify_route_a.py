"""
Pre-training verification suite for MARVEL Route A:
  1. Step-0 output consistency check vs original checkpoint.pth (episode 43872)
  2. 10-episode training smoke test + GPU SAC gradient update check (no NaN/OOM/collisions)
  3. 2-episode TestWorker verification on N_AGENTS=4 and N_AGENTS=8
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import random
import numpy as np
import torch
torch.set_num_threads(1)
import torch.nn as nn
import torch.optim as optim

from parameter import *
from utils.model import PolicyNet, QNet
from utils.utils import warmstart_load_state_dict
from utils.multi_agent_worker import MultiAgentWorker
from utils.test_worker import TestWorker
from utils.motion_model import compute_allowable_heading


def test_step0_consistency():
    print("=== [1/3] Step-0 Output Consistency Verification ===", flush=True)
    ckpt = torch.load(WARMSTART_PATH, map_location="cpu")
    assert ckpt["episode"] == 43872, f"Unexpected episode {ckpt['episode']}"

    orig_policy = PolicyNet(BASE_NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN)
    orig_policy.load_state_dict(ckpt["policy_model"])
    orig_policy.eval()

    orig_q1 = QNet(BASE_NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN, TRAIN_ALGO)
    orig_q1.load_state_dict(ckpt["q_net1_model"])
    orig_q1.eval()

    new_policy = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN)
    exp_p = warmstart_load_state_dict(new_policy, ckpt["policy_model"])
    assert exp_p is True
    new_policy.eval()

    new_q1 = QNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN, TRAIN_ALGO)
    exp_q1 = warmstart_load_state_dict(new_q1, ckpt["q_net1_model"])
    assert exp_q1 is True
    new_q1.eval()

    # Check exact zero initialization of newly added columns
    assert torch.all(new_policy.initial_embedding.weight[:, BASE_NODE_INPUT_DIM:] == 0.0)
    assert torch.all(new_q1.initial_embedding.weight[:, BASE_NODE_INPUT_DIM + 1:] == 0.0)

    np.random.seed(2026)
    random.seed(2026)
    torch.manual_seed(2026)

    worker = MultiAgentWorker(0, new_policy, 0, device="cpu", save_image=False)
    for r in worker.robot_list:
        r.update_graph(worker.env.belief_info, worker.env.robot_locations[r.id].copy())
    for r in worker.robot_list:
        r.update_planning_state(worker.env.robot_locations)

    teammate_intents = []
    claimed_targets = []
    max_policy_diff = 0.0
    max_q_diff = 0.0
    intent_nonzero_seen = False

    curr_node_indices = np.array([r.current_index for r in worker.robot_list])
    next_node_indices = [r.current_index for r in worker.robot_list]

    for turn_idx, r in enumerate(worker.robot_list):
        obs_new = r.get_observation(pad=True, teammate_intents=teammate_intents, claimed_targets=claimed_targets)
        gt_obs_new = r.ground_truth_node_manager.get_ground_truth_observation(
            r.location, worker.env.robot_locations, teammate_intents=teammate_intents, belief_map_info=worker.env.belief_info
        )

        # Turn 0 must have zero intent channels; later turns must have non-zero bounded [0, 1] channels
        intent_slice_p = obs_new[0][:, :, BASE_NODE_INPUT_DIM:]
        intent_slice_q = gt_obs_new[0][:, :, BASE_NODE_INPUT_DIM + 1:]
        if turn_idx == 0:
            assert torch.all(intent_slice_p == 0.0), "Turn 0 actor intent must be zero"
            assert torch.all(intent_slice_q == 0.0), "Turn 0 critic intent must be zero"
        else:
            assert intent_slice_p.max().item() > 0.0, f"Turn {turn_idx} actor intent unexpectedly all zero"
            assert intent_slice_p.min().item() >= 0.0 and intent_slice_p.max().item() <= 1.0 + 1e-6
            assert intent_slice_q.min().item() >= 0.0 and intent_slice_q.max().item() <= 1.0 + 1e-6
            intent_nonzero_seen = True

        # Strip new intent channels to feed orig_policy / orig_q1 with identical masks
        obs_orig = [obs_new[0][:, :, :BASE_NODE_INPUT_DIM], *obs_new[1:]]
        all_idx_t = torch.tensor(curr_node_indices).reshape(1, -1, 1)
        next_idx_t = torch.tensor(next_node_indices).reshape(1, -1, 1)
        gt_state_new = [*gt_obs_new, obs_new[8], all_idx_t, next_idx_t]
        gt_state_orig = [gt_obs_new[0][:, :, :BASE_NODE_INPUT_DIM + 1], *gt_obs_new[1:], obs_new[8], all_idx_t, next_idx_t]

        with torch.no_grad():
            logp_new = new_policy(*obs_new)
            logp_orig = orig_policy(*obs_orig)
            q_new = new_q1(*gt_state_new)
            q_orig = orig_q1(*gt_state_orig)

        p_diff = (logp_new - logp_orig).abs().max().item()
        q_diff = (q_new - q_orig).abs().max().item()
        max_policy_diff = max(max_policy_diff, p_diff)
        max_q_diff = max(max_q_diff, q_diff)

        next_loc, next_idx, _, next_h_idx = r.select_next_waypoint(obs_new, greedy=True)
        h_deg = compute_allowable_heading(r.location, next_loc, r.heading, next_h_idx * (360 / NUM_ANGLES_BIN), r.velocity, r.yaw_rate)
        teammate_intents.append((next_loc, h_deg))
        claimed_targets.append(next_loc)

    assert intent_nonzero_seen
    assert max_policy_diff < 1e-5, f"Policy Step-0 diff too high: {max_policy_diff}"
    assert max_q_diff < 1e-5, f"QNet Step-0 diff too high: {max_q_diff}"
    print(f"PASS Step-0 consistency: max_policy_diff={max_policy_diff:.2e}, max_q_diff={max_q_diff:.2e}", flush=True)


def test_10_episode_smoke():
    print("\n=== [2/3] 10-Episode Smoke Test & GPU SAC Update Check ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Smoke test training device: {device}", flush=True)

    ckpt = torch.load(WARMSTART_PATH, map_location=device)
    policy_net = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN).to(device)
    q_net1 = QNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN, TRAIN_ALGO).to(device)
    q_net2 = QNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN, TRAIN_ALGO).to(device)
    target_q1 = QNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN, TRAIN_ALGO).to(device)
    target_q2 = QNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN, TRAIN_ALGO).to(device)

    warmstart_load_state_dict(policy_net, ckpt["policy_model"])
    warmstart_load_state_dict(q_net1, ckpt["q_net1_model"])
    warmstart_load_state_dict(q_net2, ckpt["q_net2_model"])
    target_q1.load_state_dict(q_net1.state_dict())
    target_q2.load_state_dict(q_net2.state_dict())

    log_alpha = torch.FloatTensor([WARMSTART_LOG_ALPHA]).to(device)
    log_alpha.requires_grad = True
    p_opt = optim.Adam(policy_net.parameters(), lr=LR)
    q1_opt = optim.Adam(q_net1.parameters(), lr=LR)
    q2_opt = optim.Adam(q_net2.parameters(), lr=LR)
    a_opt = optim.Adam([log_alpha], lr=1e-4)
    entropy_target = 0.05 * (-np.log(1 / K_SIZE))

    local_policy = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN).to("cpu")
    exp_buf = [[] for _ in range(NUM_EPISODE_BUFFER)]
    total_collisions = 0
    overlaps, dists, succs = [], [], []

    for ep in range(10):
        local_policy.load_state_dict({k: v.detach().cpu() for k, v in policy_net.state_dict().items()})
        np.random.seed(100 + ep)
        random.seed(100 + ep)
        w = MultiAgentWorker(0, local_policy, ep, device="cpu", save_image=False)
        w.run_episode()
        buf_lens = [len(b) for b in w.episode_buffer]
        assert len(set(buf_lens)) == 1 and buf_lens[0] > 0, f"Buffer length mismatch: {buf_lens}"

        # Verify action consistency: every saved action_index is valid (not masked out in saved edge_padding_mask)
        for step_k in range(buf_lens[0]):
            act = int(w.episode_buffer[8][step_k].item())
            wp_idx = act // NUM_HEADING_CANDIDATES
            mask = w.episode_buffer[5][step_k]
            assert mask[0, wp_idx].item() == 0, f"Saved action {act} (wp {wp_idx}) was masked!"

        for bi in range(NUM_EPISODE_BUFFER):
            exp_buf[bi] += w.episode_buffer[bi]

        total_collisions += w.perf_metrics["collision_count"]
        overlaps.append(w.perf_metrics["overlap_rate"])
        dists.append(w.perf_metrics["travel_dist"])
        succs.append(float(w.perf_metrics["success_rate"]))
        print(
            f"  ep {ep+1}/10: steps={buf_lens[0]//N_AGENTS}, dist={w.perf_metrics['travel_dist']:.2f}, "
            f"succ={w.perf_metrics['success_rate']}, ov={w.perf_metrics['overlap_rate']:.4f}, "
            f"coll={w.perf_metrics['collision_count']}",
            flush=True,
        )

    assert total_collisions == 0, f"Expected 0 collisions, got {total_collisions}"
    print(f"Collected {len(exp_buf[0])} transitions across 10 episodes. Running 8 SAC updates on {device}...", flush=True)

    indices = range(len(exp_buf[0]))
    batch_sz = min(BATCH_SIZE, len(exp_buf[0]))
    for upd in range(8):
        sample_idx = random.sample(indices, batch_sz)
        rollouts = [[exp_buf[i][idx] for idx in sample_idx] for i in range(NUM_EPISODE_BUFFER)]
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
        all_agent_indices = torch.stack(rollouts[35]).to(device)
        all_agent_next_indices = torch.stack(rollouts[36]).to(device)
        next_all_agent_next_indices = torch.stack(rollouts[37]).to(device)

        obs = [node_inputs, node_padding_mask, local_edge_mask, current_local_index, current_local_edge, local_edge_padding_mask, frontier_distribution, heading_visited, neighbor_best_headings]
        next_obs = [next_node_inputs, next_node_padding_mask, next_local_edge_mask, next_current_local_index, next_current_local_edge, next_local_edge_padding_mask, next_frontier_distribution, next_heading_visited, next_neighbor_best_headings]
        state = [gt_node_inputs, gt_node_padding_mask, gt_edge_mask, gt_current_index, gt_current_edge, gt_edge_padding_mask, gt_frontier_distribution, gt_heading_visited, neighbor_best_headings, all_agent_indices, all_agent_next_indices]
        next_state = [gt_next_node_inputs, gt_next_node_padding_mask, gt_next_edge_mask, gt_next_current_index, gt_next_current_edge, gt_next_edge_padding_mask, gt_next_frontier_distribution, gt_next_heading_visited, next_neighbor_best_headings, all_agent_next_indices, next_all_agent_next_indices]

        with torch.no_grad():
            q_min = torch.min(q_net1(*state), q_net2(*state))
        logp = policy_net(*obs)
        p_loss = torch.sum((logp.exp().unsqueeze(2) * (log_alpha.exp().detach() * logp.unsqueeze(2) - q_min.detach())), dim=1).mean()
        p_opt.zero_grad()
        p_loss.backward()
        p_gn = torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=100, norm_type=2)
        p_opt.step()

        with torch.no_grad():
            next_logp = policy_net(*next_obs)
            next_q = torch.min(target_q1(*next_state), target_q2(*next_state))
            v_prime = torch.sum(next_logp.unsqueeze(2).exp() * (next_q - log_alpha.exp() * next_logp.unsqueeze(2)), dim=1).unsqueeze(1)
            target_q = reward + GAMMA * (1 - done) * v_prime

        mse = nn.MSELoss()
        q1_loss = mse(torch.gather(q_net1(*state), 1, action), target_q.detach()).mean()
        q1_opt.zero_grad()
        q1_loss.backward()
        q_gn = torch.nn.utils.clip_grad_norm_(q_net1.parameters(), max_norm=20000, norm_type=2)
        q1_opt.step()

        q2_loss = mse(torch.gather(q_net2(*state), 1, action), target_q.detach()).mean()
        q2_opt.zero_grad()
        q2_loss.backward()
        torch.nn.utils.clip_grad_norm_(q_net2.parameters(), max_norm=20000, norm_type=2)
        q2_opt.step()

        entropy = (logp * logp.exp()).sum(dim=-1)
        a_loss = -(log_alpha * (entropy.detach() + entropy_target)).mean()
        a_opt.zero_grad()
        a_loss.backward()
        a_opt.step()
        log_alpha.data.clamp_(-12.0, -1.0)

        for name_val, val in [("p_loss", p_loss), ("q1_loss", q1_loss), ("q2_loss", q2_loss), ("a_loss", a_loss), ("p_gn", p_gn), ("q_gn", q_gn)]:
            assert torch.isfinite(val).all(), f"Non-finite {name_val}: {val}"

    # Verify gradients actually reached the newly initialized intent weights
    assert policy_net.initial_embedding.weight[:, BASE_NODE_INPUT_DIM:].abs().max().item() > 0.0, "Policy intent weights received zero update!"
    assert q_net1.initial_embedding.weight[:, BASE_NODE_INPUT_DIM + 1:].abs().max().item() > 0.0, "QNet intent weights received zero update!"

    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / 1024 ** 2
        print(f"PASS 10-ep smoke + GPU SAC update: peak VRAM={peak_mb:.1f} MB, p_loss={p_loss.item():.4f}, q1_loss={q1_loss.item():.4f}", flush=True)
    else:
        print(f"PASS 10-ep smoke + CPU SAC update: p_loss={p_loss.item():.4f}, q1_loss={q1_loss.item():.4f}", flush=True)


def test_eval_worker_sanity():
    print("\n=== [3/3] TestWorker Sanity Check (4 & 8 agents) ===", flush=True)
    ckpt = torch.load(WARMSTART_PATH, map_location="cpu")
    net = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN)
    warmstart_load_state_dict(net, ckpt["policy_model"])
    net.eval()

    for n_ag in [4, 8]:
        np.random.seed(2026)
        random.seed(2026)
        tw = TestWorker(0, net, 0, n_ag, 120, 10, 9.0, device="cpu", save_image=False, greedy=True)
        tw.run_episode()
        m = tw.perf_metrics
        print(f"  TestWorker n_agent={n_ag}: dist={m['travel_dist']:.2f}, ov={np.mean(m['overlap_ratio_history']):.4f}, succ={m['success_rate']}", flush=True)


if __name__ == "__main__":
    test_step0_consistency()
    test_10_episode_smoke()
    test_eval_worker_sanity()
    print("\nALL PRE-TRAINING CHECKS PASSED!", flush=True)
