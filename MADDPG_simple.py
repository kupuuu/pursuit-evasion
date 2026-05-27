import os

os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

import argparse
import math
import multiprocessing as mp
import re
import time
from copy import deepcopy
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter

from Buffer import Buffer
from env_restruction import ToyEnv

try:
    import psutil
except Exception:
    psutil = None

try:
    import pynvml
except Exception:
    pynvml = None

DEFAULT_MAX_TURN_RAD = 1.0


class Actor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_1: int = 128, hidden_2: int = 128):
        super().__init__()
        self.l1 = nn.Linear(obs_dim, hidden_1)
        self.l2 = nn.Linear(hidden_1, hidden_2)
        self.mu_head = nn.Linear(hidden_2, action_dim)
        self.log_std_head = nn.Linear(hidden_2, action_dim)
        self.log_std_min = -5.0
        self.log_std_max = 1.0

    def forward(self, x):
        h = F.relu(self.l1(x))
        h = F.relu(self.l2(h))
        mu = self.mu_head(h)
        log_std = torch.clamp(self.log_std_head(h), self.log_std_min, self.log_std_max)
        return mu, log_std

    def deterministic_policy_vector(self, x):
        mu, _ = self.forward(x)
        return torch.tanh(mu)


class Critic(nn.Module):
    def __init__(self, dim_info: dict[str, list[int]], hidden_1: int = 256, hidden_2: int = 256):
        super().__init__()
        global_obs_act_dim = sum(sum(value) for value in dim_info.values())
        self.l1 = nn.Linear(global_obs_act_dim, hidden_1)
        self.l2 = nn.Linear(hidden_1, hidden_2)
        self.l3 = nn.Linear(hidden_2, 1)

    def forward(self, states, actions):
        sa = torch.cat(list(states) + list(actions), dim=1)
        q = F.relu(self.l1(sa))
        q = F.relu(self.l2(q))
        return self.l3(q)


class Agent:
    def __init__(self, obs_dim, action_dim, dim_info, actor_lr, critic_lr, device):
        self.actor = Actor(obs_dim, action_dim).to(device)
        self.actor_target = deepcopy(self.actor)
        self.critic1 = Critic(dim_info).to(device)
        self.critic2 = Critic(dim_info).to(device)
        self.critic1_target = deepcopy(self.critic1)
        self.critic2_target = deepcopy(self.critic2)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=critic_lr)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=critic_lr)

    def update_actor(self, loss):
        self.actor_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.actor_optimizer.step()

    def update_critics(self, loss1, loss2):
        self.critic1_optimizer.zero_grad()
        loss1.backward()
        torch.nn.utils.clip_grad_norm_(self.critic1.parameters(), 0.5)
        self.critic1_optimizer.step()

        self.critic2_optimizer.zero_grad()
        loss2.backward()
        torch.nn.utils.clip_grad_norm_(self.critic2.parameters(), 0.5)
        self.critic2_optimizer.step()


class MADDPG:
    def __init__(
        self,
        dim_info,
        is_continue,
        actor_lr,
        critic_lr,
        buffer_size,
        device,
        trick=None,
        max_turn_rad=DEFAULT_MAX_TURN_RAD,
        policy_delay=2,
        gumbel_tau=1.0,
        angle_entropy_coef=1e-3,
    ):
        self.agents = {}
        self.buffers = {}
        for agent_id, (obs_dim, action_dim) in dim_info.items():
            self.agents[agent_id] = Agent(obs_dim, action_dim, dim_info, actor_lr, critic_lr, device)
            self.buffers[agent_id] = Buffer(buffer_size, obs_dim, action_dim if is_continue else 1, device=device)

        self.device = device
        self.is_continue = is_continue
        self.agent_x = list(self.agents.keys())[0]
        self.policy_delay = max(1, int(policy_delay))
        self.action_entropy_coef = float(angle_entropy_coef)
        self.learn_step = 0

    def select_action(self, obs):
        actions = {}
        for agent_id, obs_value in obs.items():
            tensor = torch.as_tensor(obs_value, dtype=torch.float32, device=self.device).reshape(1, -1)
            action = self.agents[agent_id].actor.deterministic_policy_vector(tensor)
            actions[agent_id] = action.detach().cpu().numpy().squeeze(0)
        return actions

    def evaluate_action(self, obs):
        return self.select_action(obs)

    def add(self, obs, action, reward, next_obs, done, enabled=True):
        if not enabled:
            return False
        for agent_id, buffer in self.buffers.items():
            act = np.asarray(action[agent_id], dtype=np.float32).copy()
            act = np.clip(act, -1.0, 1.0)
            buffer.add(obs[agent_id], act, reward[agent_id], next_obs[agent_id], done[agent_id])
        return True

    def sample(self, batch_size):
        total_size = len(self.buffers[self.agent_x])
        indices = np.random.choice(total_size, batch_size, replace=False)
        obs, action, reward, next_obs, done, next_action = {}, {}, {}, {}, {}, {}
        for agent_id, buffer in self.buffers.items():
            obs[agent_id], action[agent_id], reward[agent_id], next_obs[agent_id], done[agent_id] = buffer.sample(indices)
            next_action[agent_id] = self.agents[agent_id].actor_target.deterministic_policy_vector(next_obs[agent_id])
        return obs, action, reward, next_obs, done, next_action

    def _sample_actor_train_action(self, agent_id, obs_tensor):
        actor = self.agents[agent_id].actor
        mu, log_std = actor(obs_tensor)
        std = torch.exp(log_std)
        dist = Normal(mu, std)
        raw = dist.rsample()
        action = torch.tanh(raw)
        entropy_bonus = dist.entropy().mean(dim=1, keepdim=True)
        return action, entropy_bonus

    def learn(self, batch_size, gamma, tau):
        self.learn_step += 1
        obs, action, reward, next_obs, done, next_action = self.sample(batch_size)
        for agent_id, agent in self.agents.items():
            next_q1 = agent.critic1_target(next_obs.values(), next_action.values())
            next_q2 = agent.critic2_target(next_obs.values(), next_action.values())
            next_q = torch.min(next_q1, next_q2)

            target_q = reward[agent_id] + gamma * next_q * (1 - done[agent_id])
            current_q1 = agent.critic1(obs.values(), action.values())
            current_q2 = agent.critic2(obs.values(), action.values())
            critic1_loss = F.mse_loss(current_q1, target_q.detach())
            critic2_loss = F.mse_loss(current_q2, target_q.detach())
            agent.update_critics(critic1_loss, critic2_loss)

            if self.learn_step % self.policy_delay == 0:
                sampled_action, entropy_bonus = self._sample_actor_train_action(agent_id, obs[agent_id])
                actor_action = {uid: value.clone() for uid, value in action.items()}
                actor_action[agent_id] = sampled_action
                q1_pi = agent.critic1(obs.values(), actor_action.values())
                q2_pi = agent.critic2(obs.values(), actor_action.values())
                q_pi = torch.min(q1_pi, q2_pi)
                actor_loss = -(q_pi + self.action_entropy_coef * entropy_bonus).mean()
                agent.update_actor(actor_loss)

        self.update_target(tau)

    def update_target(self, tau):
        def soft_update(target, source, tau_value):
            for target_param, source_param in zip(target.parameters(), source.parameters()):
                target_param.data.copy_(target_param.data * (1.0 - tau_value) + source_param.data * tau_value)

        for agent in self.agents.values():
            soft_update(agent.actor_target, agent.actor, tau)
            soft_update(agent.critic1_target, agent.critic1, tau)
            soft_update(agent.critic2_target, agent.critic2, tau)

    def save(self, model_dir):
        torch.save({name: agent.actor.state_dict() for name, agent in self.agents.items()}, os.path.join(model_dir, "MADDPG.pth"))

    @staticmethod
    def load(dim_info, is_continue, model_dir, trick=None, max_turn_rad=DEFAULT_MAX_TURN_RAD):
        policy = MADDPG(dim_info, is_continue, 0.0, 0.0, 1, device="cpu", max_turn_rad=max_turn_rad)
        target_device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        data = torch.load(os.path.join(model_dir, "MADDPG.pth"), map_location=target_device)
        for agent_id, agent in policy.agents.items():
            try:
                agent.actor.load_state_dict(data[agent_id])
                agent.actor_target.load_state_dict(data[agent_id])
            except RuntimeError as exc:
                raise RuntimeError(
                    "加载 MADDPG 模型失败：当前环境观测维度可能已变化。"
                    "如果刚把队友动作并入观测，旧的 39 维模型通常无法直接加载，需要重新训练或使用同维度模型。"
                ) from exc
        return policy


def get_env(env_name, render_mode=False):
    if env_name != "toy_env":
        raise ValueError(f"Unsupported env_name: {env_name}")
    env = ToyEnv(render_mode=render_mode)
    env.reset()
    dim_info = {}
    for agent_id in env.agents:
        obs_space = env.observation_space(agent_id)
        act_space = env.action_space(agent_id)
        dim_info[agent_id] = [obs_space.shape[0], act_space.shape[0]]
    return env, dim_info, 1.0, True


def _toy_env_worker(remote, rank: int, seed: int, policy_num: int, noise_a: float, noise_b: float):
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    env = ToyEnv(render_mode=False)
    while True:
        cmd, data = remote.recv()
        if cmd == "reset":
            cfg = data if isinstance(data, dict) else {}
            obs, infos = env.reset(
                policy_num=int(cfg.get("policy_num", policy_num)),
                noise_a=float(cfg.get("noise_a", noise_a)),
                noise_b=float(cfg.get("noise_b", noise_b)),
            )
            remote.send((env.Normalization(obs), infos))
        elif cmd == "step":
            next_obs, reward, terminated, truncated, infos = env.step(data)
            remote.send((env.Normalization(next_obs), reward, terminated, truncated, infos))
        elif cmd == "heuristic_red_actions":
            cfg = data if isinstance(data, dict) else {}
            remote.send(env.heuristic_actions_for_team("red", float(cfg.get("noise_a", 0.0)), float(cfg.get("noise_b", 0.0))))
        elif cmd == "patrol_red_actions":
            cfg = data if isinstance(data, dict) else {}
            remote.send(env.patrol_actions_for_red(float(cfg.get("noise_a", 0.0)), float(cfg.get("noise_b", 0.0))))
        elif cmd == "close":
            remote.close()
            break
        else:
            raise ValueError(f"Unknown worker cmd: {cmd}")


class SubprocVecToyEnv:
    def __init__(self, num_envs: int, seed: int, policy_num: int, noise_a: float, noise_b: float):
        self.num_envs = int(num_envs)
        self.parents = []
        self.procs = []
        ctx = mp.get_context("spawn")
        for rank in range(self.num_envs):
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(target=_toy_env_worker, args=(child_conn, rank, seed, policy_num, noise_a, noise_b), daemon=True)
            proc.start()
            child_conn.close()
            self.parents.append(parent_conn)
            self.procs.append(proc)

    def reset_all(self, reset_payloads=None):
        for idx, parent in enumerate(self.parents):
            payload = None if reset_payloads is None else reset_payloads[idx]
            parent.send(("reset", payload))
        return [parent.recv() for parent in self.parents]

    def reset_at(self, indices, reset_payloads=None):
        for idx in indices:
            payload = None if reset_payloads is None else reset_payloads.get(idx, None)
            self.parents[idx].send(("reset", payload))
        return {idx: self.parents[idx].recv() for idx in indices}

    def step(self, actions_batch):
        for parent, actions in zip(self.parents, actions_batch):
            parent.send(("step", actions))
        return [parent.recv() for parent in self.parents]

    def heuristic_red_actions_all(self, noise_a: float, noise_b: float):
        payload = {"noise_a": float(noise_a), "noise_b": float(noise_b)}
        for parent in self.parents:
            parent.send(("heuristic_red_actions", payload))
        return [parent.recv() for parent in self.parents]

    def patrol_red_actions_all(self, noise_a: float, noise_b: float):
        payload = {"noise_a": float(noise_a), "noise_b": float(noise_b)}
        for parent in self.parents:
            parent.send(("patrol_red_actions", payload))
        return [parent.recv() for parent in self.parents]

    def close(self):
        for parent in self.parents:
            try:
                parent.send(("close", None))
            except Exception:
                pass
        for parent in self.parents:
            try:
                parent.close()
            except Exception:
                pass
        for proc in self.procs:
            try:
                proc.join(timeout=1.0)
            except Exception:
                pass


def make_dir(env_name, policy_name="MADDPG_simple", trick=None):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    env_dir = os.path.join(script_dir, "results", env_name)
    os.makedirs(env_dir, exist_ok=True)
    prefix = policy_name + "_"
    pattern = re.compile(rf"^{prefix}\d+")
    existing_dirs = [d for d in os.listdir(env_dir) if pattern.match(d)]
    max_number = 0 if not existing_dirs else max(int(d.split("_")[-1]) for d in existing_dirs if d.split("_")[-1].isdigit())
    model_dir = os.path.join(env_dir, prefix + str(max_number + 1))
    os.makedirs(model_dir, exist_ok=False)
    return model_dir


def _mb_from_bytes(x: int) -> float:
    return float(x) / (1024 * 1024)


def _action_text_verbose(action_map):
    if not action_map:
        return "无"
    parts = []
    for uid in sorted(action_map):
        arr = np.asarray(action_map[uid], dtype=np.float32).reshape(-1)
        parts.append(f"{uid}:{[round(float(v), 4) for v in arr]}")
    return " | ".join(parts)


def _decode_action_for_log(action):
    arr = np.asarray(action, dtype=np.float32).reshape(-1)
    if arr.shape[0] != 2:
        raise ValueError(f"Action log decode expects length-2 [linear, angular], got shape={arr.shape}")
    return [round(float(arr[0]), 4), round(float(arr[1]), 4)]


def _decode_policy_action_for_log(action):
    return _decode_action_for_log(action)


def policy_action_to_env_action(policy_action, mode_noise_std: float = 0.0, angle_noise_std: float = 0.0, max_turn_rad: float = DEFAULT_MAX_TURN_RAD):
    arr = np.asarray(policy_action, dtype=np.float32).reshape(-1)
    if arr.shape[0] != 2:
        raise ValueError(f"Policy action must be length-2 [linear_cmd, angular_cmd], got shape={arr.shape}")
    env_action = arr.copy()
    if mode_noise_std > 0:
        env_action[0] += np.random.normal(0.0, float(mode_noise_std))
    if angle_noise_std > 0:
        env_action[1] += np.random.normal(0.0, float(angle_noise_std))
    env_action = np.clip(env_action, -1.0, 1.0).astype(np.float32)
    return env_action, env_action.copy()


def env_action_to_policy_action_proxy(env_action):
    arr = np.asarray(env_action, dtype=np.float32).reshape(-1)
    if arr.shape[0] != 2:
        raise ValueError(f"Env action must be length-2 [linear_cmd, angular_cmd], got shape={arr.shape}")
    return np.clip(arr, -1.0, 1.0).astype(np.float32)


def _extract_red_rl_mask(info, agent_ids):
    info = info or {}
    # The env provides a team-shared detection mask when communication is enabled.
    raw_mask = info.get("red_rl_mask", {})
    return {uid: bool(raw_mask.get(uid, False)) for uid in agent_ids}


def _joint_rl_active(red_rl_mask, agent_ids):
    values = [bool(red_rl_mask.get(uid, False)) for uid in agent_ids]
    return all(values), any(values) and not all(values)


def _parse_int_list(text: str) -> list[int]:
    return [int(item.strip()) for item in str(text).split(",") if item.strip()]


def _parse_float_list(text: str) -> list[float]:
    return [float(item.strip()) for item in str(text).split(",") if item.strip()]


def _curriculum_probs_012(global_episode_done: int, total_episodes: int):
    progress = float(global_episode_done) / max(1, int(total_episodes))
    if progress < 0.15:
        return "easy", np.array([0.20, 0.70, 0.10], dtype=np.float64)
    if progress < 0.55:
        return "mid", np.array([0.30, 0.50, 0.20], dtype=np.float64)
    return "hard", np.array([0.35, 0.35, 0.30], dtype=np.float64)


def _curriculum_probs_013(global_episode_done: int, total_episodes: int):
    progress = float(global_episode_done) / max(1, int(total_episodes))
    if progress < 0.20:
        return "easy", np.array([0.25, 0.65, 0.10], dtype=np.float64)
    if progress < 0.60:
        return "mid", np.array([0.30, 0.45, 0.25], dtype=np.float64)
    return "hard", np.array([0.20, 0.35, 0.45], dtype=np.float64)


def _curriculum_probs_0124(global_episode_done: int, total_episodes: int):
    progress = float(global_episode_done) / max(1, int(total_episodes))
    if progress < 0.15:
        return "easy", np.array([0.18, 0.62, 0.15, 0.05], dtype=np.float64)
    if progress < 0.55:
        return "mid", np.array([0.22, 0.40, 0.23, 0.15], dtype=np.float64)
    return "hard", np.array([0.14, 0.20, 0.16, 0.50], dtype=np.float64)


def _build_opponent_sampler(args):
    fixed = {"policy_num": int(args.policy_number), "noise_a": float(args.policy_noise_a), "noise_b": float(args.policy_noise_b)}
    if args.disable_opponent_mixture:
        return (lambda _global_episode_done=0: dict(fixed)), (lambda _global_episode_done=0: f"fixed policy={fixed['policy_num']}")

    pool = _parse_int_list(args.opponent_policy_pool)
    if not pool:
        return (lambda _global_episode_done=0: dict(fixed)), (lambda _global_episode_done=0: f"fixed policy={fixed['policy_num']}")

    probs = _parse_float_list(args.opponent_policy_probs)
    if probs:
        probs = np.asarray(probs, dtype=np.float64)
        probs = probs / probs.sum()
    else:
        probs = np.ones(len(pool), dtype=np.float64) / len(pool)

    a_low = min(float(args.opponent_noise_a_min), float(args.opponent_noise_a_max))
    a_high = max(float(args.opponent_noise_a_min), float(args.opponent_noise_a_max))
    b_low = min(float(args.opponent_noise_b_min), float(args.opponent_noise_b_max))
    b_high = max(float(args.opponent_noise_b_min), float(args.opponent_noise_b_max))
    rng = np.random.default_rng(args.seed + 17)

    def _get_probs(global_episode_done: int):
        if args.disable_opponent_curriculum:
            return "static", probs
        if pool == [0, 1, 2]:
            return _curriculum_probs_012(global_episode_done, args.max_episodes)
        if pool == [0, 1, 2, 4]:
            return _curriculum_probs_0124(global_episode_done, args.max_episodes)
        if pool == [0, 1, 3]:
            return _curriculum_probs_013(global_episode_done, args.max_episodes)
        return "static", probs

    def sample(global_episode_done: int = 0):
        _stage, p = _get_probs(global_episode_done)
        return {
            "policy_num": int(rng.choice(pool, p=p)),
            "noise_a": float(rng.uniform(a_low, a_high)),
            "noise_b": float(rng.uniform(b_low, b_high)),
        }

    def describe(global_episode_done: int = 0):
        stage, p = _get_probs(global_episode_done)
        p_text = ",".join(f"{pool[i]}:{p[i]:.2f}" for i in range(len(pool)))
        return f"stage={stage} probs[{p_text}]"

    return sample, describe


class ResourceMonitor:
    def __init__(self, device, log_interval_sec: float = 30.0):
        self.device = torch.device(device)
        self.log_interval_sec = max(1.0, float(log_interval_sec))
        self.start_time = time.time()
        self.last_log_time = self.start_time
        self.last_step = 0
        self.last_episode = 0

        self.proc = None
        self.cpu_cores = None
        if psutil is not None:
            self.proc = psutil.Process(os.getpid())
            self.proc.cpu_percent(interval=None)
            self.cpu_cores = max(1, int(psutil.cpu_count(logical=True)))

        self.nvml_enabled = False
        self.nvml_handle = None
        if self.device.type == "cuda" and torch.cuda.is_available() and pynvml is not None:
            try:
                pynvml.nvmlInit()
                idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
                self.nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
                self.nvml_enabled = True
            except Exception:
                self.nvml_enabled = False

    def _collect(self):
        data = {}
        if self.proc is not None:
            try:
                cpu_pct = self.proc.cpu_percent(interval=None)
                mem_info = self.proc.memory_info()
                vm = psutil.virtual_memory()
                data["proc_cpu_percent_total"] = float(cpu_pct)
                data["proc_cpu_percent_per_core"] = float(cpu_pct) / float(self.cpu_cores)
                data["proc_mem_rss_mb"] = _mb_from_bytes(mem_info.rss)
                data["sys_mem_percent"] = float(vm.percent)
            except Exception:
                pass
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
                data["gpu_mem_allocated_mb"] = _mb_from_bytes(torch.cuda.memory_allocated(idx))
            except Exception:
                pass
            if self.nvml_enabled:
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(self.nvml_handle)
                    data["gpu_util_percent"] = float(util.gpu)
                except Exception:
                    pass
        return data

    def maybe_log(self, step: int, episode_num: int, buffer_size: int, writer: Optional[SummaryWriter] = None):
        now = time.time()
        delta_t = now - self.last_log_time
        if delta_t < self.log_interval_sec:
            return None
        elapsed = now - self.start_time
        data = self._collect()
        data["step_per_sec"] = float((step - self.last_step) / max(delta_t, 1e-6))
        data["episode_per_hour"] = float((episode_num - self.last_episode) * 3600.0 / max(delta_t, 1e-6))
        data["buffer_size"] = float(buffer_size)
        if writer is not None:
            for key, value in data.items():
                writer.add_scalar(f"resource/{key}", value, step)
        self.last_log_time = now
        self.last_step = step
        self.last_episode = episode_num
        return f"[Resource] t={elapsed/60:.1f}min | step={step} | ep={episode_num} | steps/s={data['step_per_sec']:.2f} | buffer={int(data['buffer_size'])}"

    def close(self):
        if self.nvml_enabled:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_name", type=str, default="toy_env")
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_episodes", type=int, default=200000)
    parser.add_argument("--save_freq", type=int, default=10000)
    parser.add_argument("--start_steps", type=int, default=5000)
    parser.add_argument("--random_steps", type=int, default=5000)
    parser.add_argument("--warmup_action_source", type=str, default="mixed", choices=["random", "heuristic_red", "mixed"])
    parser.add_argument("--warmup_random_ratio", type=float, default=0.3)
    parser.add_argument("--warmup_heuristic_noise_a", type=float, default=0.05)
    parser.add_argument("--warmup_heuristic_noise_b", type=float, default=0.15)
    parser.add_argument("--learn_steps_interval", type=int, default=1)
    parser.add_argument("--learn_interval", type=int, default=1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--actor_lr", type=float, default=3e-4)
    parser.add_argument("--critic_lr", type=float, default=5e-4)
    parser.add_argument("--buffer_size", type=int, default=int(1e6))
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--gauss_sigma", type=float, default=0.15)
    parser.add_argument("--gauss_scale", type=float, default=1.0)
    parser.add_argument("--gauss_init_scale", type=float, default=1.0)
    parser.add_argument("--gauss_final_scale", type=float, default=0.10)
    parser.add_argument("--max_turn_rad", type=float, default=DEFAULT_MAX_TURN_RAD)
    parser.add_argument("--policy_delay", type=int, default=2)
    parser.add_argument("--gumbel_tau", type=float, default=1.0)
    parser.add_argument("--angle_entropy_coef", type=float, default=1e-3)
    parser.add_argument("--policy_name", type=str, default="MADDPG_simple")
    parser.add_argument("--trick", type=dict, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--resource_log_interval_sec", type=float, default=30.0)
    parser.add_argument("--print_action_train_every_episode", type=int, default=1000)
    parser.add_argument("--policy_number", type=int, default=1)
    parser.add_argument("--policy_noise_a", type=float, default=0.05)
    parser.add_argument("--policy_noise_b", type=float, default=0.15)
    parser.add_argument("--disable_hybrid_red_control", action="store_true")
    parser.add_argument("--red_patrol_noise_a", type=float, default=0.02)
    parser.add_argument("--red_patrol_noise_b", type=float, default=0.05)
    parser.add_argument("--disable_opponent_mixture", action="store_true")
    parser.add_argument("--opponent_policy_pool", type=str, default="0,1,2,4")
    parser.add_argument("--opponent_policy_probs", type=str, default="0.18,0.62,0.15,0.05")
    parser.add_argument("--disable_opponent_curriculum", action="store_true")
    parser.add_argument("--opponent_noise_a_min", type=float, default=0.0)
    parser.add_argument("--opponent_noise_a_max", type=float, default=0.10)
    parser.add_argument("--opponent_noise_b_min", type=float, default=0.0)
    parser.add_argument("--opponent_noise_b_max", type=float, default=0.20)
    args = parser.parse_args()

    if not (0.0 <= args.warmup_random_ratio <= 1.0):
        raise ValueError("--warmup_random_ratio 必须在 [0,1] 范围内")

    print(args)
    env, dim_info, max_action, is_continue = get_env(args.env_name)
    print(f"Env:{args.env_name} dim_info:{dim_info} max_action:{max_action}")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    model_dir = make_dir(args.env_name, policy_name=args.policy_name, trick=args.trick)
    writer = SummaryWriter(model_dir)
    device = torch.device(args.device) if torch.cuda.is_available() else torch.device("cpu")

    policy = MADDPG(
        dim_info,
        is_continue,
        args.actor_lr,
        args.critic_lr,
        args.buffer_size,
        device,
        args.trick,
        max_turn_rad=args.max_turn_rad,
        policy_delay=args.policy_delay,
        gumbel_tau=args.gumbel_tau,
        angle_entropy_coef=args.angle_entropy_coef,
    )
    resource_monitor = ResourceMonitor(device, args.resource_log_interval_sec)

    opponent_sampler, opponent_sampler_desc = _build_opponent_sampler(args)
    vec_env = SubprocVecToyEnv(
        num_envs=max(1, int(args.num_envs)),
        seed=args.seed,
        policy_num=args.policy_number,
        noise_a=args.policy_noise_a,
        noise_b=args.policy_noise_b,
    )

    episode_num = 0
    step = 0
    train_step = 0
    env_agents = list(env.agents)
    team_return_hist = []
    win_hist = []
    capture_hist = []
    episode_policy_hist = []
    episode_reward_batch = [{uid: 0.0 for uid in env_agents} for _ in range(vec_env.num_envs)]
    skipped_patrol_transitions = 0
    mixed_control_transitions = 0
    mixed_control_warned = False

    reset_cfgs = [opponent_sampler(0) for _ in range(vec_env.num_envs)]
    reset_results = vec_env.reset_all(reset_cfgs)
    obs_batch = [item[0] for item in reset_results]
    info_batch = [item[1] for item in reset_results]

    total_train_steps_est = max(1, int(args.max_episodes) * int(env.episode_length))
    last_saved_episode = -1
    last_action_logged_episode = -1
    start_time = time.time()

    try:
        while episode_num < args.max_episodes:
            if args.gauss_init_scale is not None:
                progress = min(1.0, train_step / total_train_steps_est)
                args.gauss_scale = args.gauss_init_scale + (args.gauss_final_scale - args.gauss_init_scale) * progress

            raw_action_batch = []
            env_action_batch = []
            joint_rl_batch = []
            heuristic_batch = None
            patrol_batch = None
            if train_step < args.random_steps and args.warmup_action_source in ("heuristic_red", "mixed"):
                heuristic_batch = vec_env.heuristic_red_actions_all(args.warmup_heuristic_noise_a, args.warmup_heuristic_noise_b)
            if not args.disable_hybrid_red_control:
                patrol_batch = vec_env.patrol_red_actions_all(args.red_patrol_noise_a, args.red_patrol_noise_b)

            for env_idx in range(vec_env.num_envs):
                red_rl_mask = _extract_red_rl_mask(info_batch[env_idx], env_agents)
                joint_rl_active, mixed_control = _joint_rl_active(red_rl_mask, env_agents)
                joint_rl_batch.append(joint_rl_active)
                if mixed_control:
                    mixed_control_transitions += 1
                    if not mixed_control_warned:
                        print("[Warn] 检测到同一步内红方控制模式不一致；为避免样本污染，将跳过这些联合转移。")
                        mixed_control_warned = True
                if train_step < args.random_steps:
                    use_heuristic = args.warmup_action_source == "heuristic_red"
                    if args.warmup_action_source == "mixed":
                        use_heuristic = np.random.random() >= args.warmup_random_ratio
                    if use_heuristic and heuristic_batch is not None:
                        action_raw = {uid: np.asarray(heuristic_batch[env_idx][uid], dtype=np.float32).copy() for uid in env_agents}
                    else:
                        action_raw = {uid: np.random.uniform(-1.0, 1.0, size=dim_info[uid][1]).astype(np.float32) for uid in env_agents}
                else:
                    action_raw = policy.select_action(obs_batch[env_idx])

                action_env = {}
                for uid in env_agents:
                    use_rl_control = red_rl_mask.get(uid, False) or args.disable_hybrid_red_control
                    if use_rl_control:
                        env_exec, _ = policy_action_to_env_action(
                            action_raw[uid],
                            mode_noise_std=args.gauss_scale * args.gauss_sigma,
                            angle_noise_std=args.gauss_scale * args.gauss_sigma,
                            max_turn_rad=args.max_turn_rad,
                        )
                        action_env[uid] = env_exec
                        action_raw[uid] = np.asarray(action_raw[uid], dtype=np.float32).copy()
                    else:
                        patrol_action = np.asarray(patrol_batch[env_idx][uid], dtype=np.float32).copy()
                        action_env[uid] = patrol_action
                        action_raw[uid] = env_action_to_policy_action_proxy(patrol_action)
                raw_action_batch.append(action_raw)
                env_action_batch.append(action_env)

            step_results = vec_env.step(env_action_batch)
            step += vec_env.num_envs

            for env_idx, (next_obs, reward, terminated, truncated, infos) in enumerate(step_results):
                done = {uid: terminated[uid] or truncated[uid] for uid in env_agents}
                stored = policy.add(
                    obs_batch[env_idx],
                    env_action_batch[env_idx],
                    reward,
                    next_obs,
                    done,
                    enabled=joint_rl_batch[env_idx],
                )
                if stored:
                    train_step += 1
                else:
                    skipped_patrol_transitions += 1
                for uid, value in reward.items():
                    episode_reward_batch[env_idx][uid] += value
                obs_batch[env_idx] = next_obs
                info_batch[env_idx] = infos

                if not any(done.values()):
                    continue

                current_episode = episode_num + 1
                current_cfg = reset_cfgs[env_idx]
                team_reward = sum(episode_reward_batch[env_idx].values())
                team_return_hist.append(team_reward)
                win_hist.append(1 if infos.get("win", False) else 0)
                capture_hist.append(float(infos.get("caught_blue", 0)))
                episode_policy_hist.append(int(current_cfg["policy_num"]))

                for uid, value in episode_reward_batch[env_idx].items():
                    writer.add_scalar(f"reward/{uid}", value, current_episode)
                writer.add_scalar("reward/team_total", team_reward, current_episode)
                writer.add_scalar("metric/caught_blue", float(infos.get("caught_blue", 0)), current_episode)
                writer.add_scalar("metric/win", 1.0 if infos.get("win", False) else 0.0, current_episode)

                if current_episode % 100 == 0:
                    avg_team_reward = float(np.mean(team_return_hist[-100:])) if team_return_hist else 0.0
                    win_rate = float(np.mean(win_hist[-100:])) if win_hist else 0.0
                    avg_caught = float(np.mean(capture_hist[-100:])) if capture_hist else 0.0
                    writer.add_scalar("metric/win_rate_100", win_rate, current_episode)
                    writer.add_scalar("metric/avg_caught_blue_100", avg_caught, current_episode)
                    print(
                        f"ep {current_episode}/{args.max_episodes} | "
                        f"team_reward(avg100)={avg_team_reward:.3f} | "
                        f"win_rate(avg100)={win_rate:.3f} | "
                        f"caught_blue(avg100)={avg_caught:.3f} | "
                        f"train_step={train_step} | "
                        f"skip_patrol={skipped_patrol_transitions} | "
                        f"opp_sched[{opponent_sampler_desc(current_episode)}]"
                    )

                episode_num += 1
                if episode_num >= args.max_episodes:
                    break

                next_cfg = opponent_sampler(episode_num)
                reset_result = vec_env.reset_at([env_idx], {env_idx: next_cfg})[env_idx]
                obs_batch[env_idx] = reset_result[0]
                info_batch[env_idx] = reset_result[1]
                reset_cfgs[env_idx] = next_cfg
                episode_reward_batch[env_idx] = {uid: 0.0 for uid in env_agents}

            debug_this_episode = (
                args.print_action_train_every_episode > 0
                and episode_num > 0
                and episode_num % args.print_action_train_every_episode == 0
                and episode_num != last_action_logged_episode
            )
            if debug_this_episode:
                print(f"[TrainActionSnapshot] ep_done={episode_num} step={step}")
                for env_idx in range(vec_env.num_envs):
                    decoded = {uid: _decode_action_for_log(v) for uid, v in env_action_batch[env_idx].items()}
                    print(f"[TrainActionRaw] env={env_idx} {_action_text_verbose(raw_action_batch[env_idx])}")
                    print(f"[TrainActionExec] env={env_idx} {_action_text_verbose(env_action_batch[env_idx])}")
                    print(f"[TrainActionDecoded] env={env_idx} {_action_text_verbose(decoded)}")
                last_action_logged_episode = episode_num

            if (
                train_step > args.start_steps
                and train_step % args.learn_steps_interval == 0
                and len(policy.buffers[policy.agent_x]) >= args.batch_size
            ):
                for _ in range(args.learn_interval):
                    policy.learn(args.batch_size, args.gamma, args.tau)

            if episode_num > 0 and episode_num % args.save_freq == 0 and episode_num != last_saved_episode:
                policy.save(model_dir)
                last_saved_episode = episode_num

            resource_msg = resource_monitor.maybe_log(step, episode_num, len(policy.buffers[policy.agent_x]), writer)
            if resource_msg is not None:
                print(
                    f"{resource_msg} | train_step={train_step} | "
                    f"skip_patrol={skipped_patrol_transitions} | mixed={mixed_control_transitions}"
                )
    finally:
        vec_env.close()
        resource_monitor.close()

    print(f"total_time: {time.time() - start_time:.2f}s")
    policy.save(model_dir)
    team_return_array = np.array(team_return_hist, dtype=np.float32)
    win_array = np.array(win_hist, dtype=np.float32)
    capture_array = np.array(capture_hist, dtype=np.float32)
    np.save(os.path.join(model_dir, f"{args.policy_name}_seed_{args.seed}.npy"), team_return_array)
    np.save(os.path.join(model_dir, f"{args.policy_name}_seed_{args.seed}_win.npy"), win_array)
    np.save(os.path.join(model_dir, f"{args.policy_name}_seed_{args.seed}_caught.npy"), capture_array)
