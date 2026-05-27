import argparse
import math
import os
import platform
import socket
import textwrap
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Wedge
from matplotlib.widgets import Button, Slider

from MADDPG_simple import (
    MADDPG,
    DEFAULT_MAX_TURN_RAD,
    env_action_to_policy_action_proxy,
    get_env,
    policy_action_to_env_action,
)

plt.rcParams["font.family"] = "SimHei"
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def load_visual_params(config_path):
    config_file = Path(config_path)
    if not config_file.exists():
        config_file = Path(__file__).parent / "config.toml"
    text = config_file.read_text(encoding="utf-8")
    try:
        import tomllib

        config = tomllib.loads(text)
    except Exception:
        import toml

        config = toml.loads(text)
    return {
        "map_width": float(config.get("map", {}).get("width", 120)),
        "map_height": float(config.get("map", {}).get("height", 100)),
        "capture_radius": float(config.get("pursuit", {}).get("capture_radius", 6.0)),
        "vehicle_radius": float(config.get("tank", {}).get("radius", 2.4)),
        "visibility_range": float(config.get("tank", {}).get("visibility_range", 60.0)),
        "visibility_fov_deg": float(config.get("tank", {}).get("visibility_fov_deg", 120.0)),
    }


def action_text_verbose(action_map):
    if not action_map:
        return "无"
    parts = []
    for uid in sorted(action_map):
        arr = np.asarray(action_map[uid], dtype=np.float32).reshape(-1)
        parts.append(f"{uid}:{[round(float(v), 4) for v in arr]}")
    return " | ".join(parts)


def decode_action(action):
    arr = np.asarray(action, dtype=np.float32).reshape(-1)
    if arr.shape[0] != 2:
        raise ValueError(f"Action must be 2D [linear_cmd, angular_cmd], got shape={arr.shape}")
    return float(arr[0]), float(arr[1])


def build_frame(env, episode_id, step_id, info, red_action, blue_action, reward):
    entities = []
    for tank in env.tanks:
        entities.append(
            {
                "uid": tank.uid,
                "team": tank.team,
                "x": float(tank.x),
                "y": float(tank.y),
                "heading": float(tank.heading),
                "speed": float(tank.speed),
                "alive": bool(tank.alive),
            }
        )
    return {
        "episode": int(episode_id),
        "step": int(step_id),
        "entities": entities,
        "red_action": {uid: np.asarray(value, dtype=np.float32).copy() for uid, value in red_action.items()},
        "blue_action": {uid: np.asarray(value, dtype=np.float32).copy() for uid, value in blue_action.items()},
        "reward": {uid: float(value) for uid, value in reward.items()},
        "info": dict(info),
        "communication_enabled": bool(info.get("communication_enabled", False)),
        "teammate_action_share_enabled": bool(info.get("teammate_action_share_enabled", False)),
        "visible_blue_map": dict(info.get("visible_blue_map", {})),
        "direct_visible_blue_map": dict(info.get("direct_visible_blue_map", {})),
        "team_visible_blue_ids": list(info.get("team_visible_blue_ids", [])),
        "team_memory_blue_ids": list(info.get("team_memory_blue_ids", [])),
        "shared_memory_targets": dict(info.get("shared_memory_targets", {})),
        "red_control_mode": dict(info.get("red_control_mode", {})),
        "red_teammate_action_map": dict(info.get("red_teammate_action_map", {})),
        "patrol_targets": dict(info.get("patrol_targets", {})),
    }


def run_rollout(args):
    model_dir = os.path.join("./results", args.env_name, args.folder)
    if not args.demo_only and not os.path.exists(model_dir):
        raise FileNotFoundError(f"模型目录不存在: {model_dir}")

    env, dim_info, _, is_continue = get_env(args.env_name, render_mode=False)
    maddpg = None
    if not args.demo_only:
        maddpg = MADDPG.load(dim_info, is_continue, model_dir, max_turn_rad=float(args.max_turn_rad))

    frames = []
    episode_rewards = {agent: np.zeros(args.episode_num) for agent in env.agents}
    win_list = []
    lose_list = []
    caught_blue_list = []

    for episode in range(args.episode_num):
        obs, info = env.reset(args.policy_number, args.policy_noise_a, args.policy_noise_b)
        obs = env.Normalization(obs)
        done = {agent_id: False for agent_id in env.agents}
        agent_reward = {agent_id: 0.0 for agent_id in env.agents}
        step_id = 0

        frames.append(build_frame(env, episode + 1, 0, info, {}, {}, {}))
        while not any(done.values()) and step_id < args.episode_length:
            step_id += 1
            if args.demo_only:
                if args.red_policy == "heuristic":
                    action_exec = env.heuristic_actions_for_team("red", args.red_noise_a, args.red_noise_b)
                else:
                    action_exec = env.sample()
                action_raw = {uid: np.asarray(value, dtype=np.float32).copy() for uid, value in action_exec.items()}
            else:
                action_policy = maddpg.select_action(obs)
                patrol_actions = None if args.disable_hybrid_red_control else env.patrol_actions_for_red(args.red_patrol_noise_a, args.red_patrol_noise_b)
                red_rl_mask = dict(info.get("red_rl_mask", {}))
                action_raw = {}
                action_exec = {}
                for agent_id in env.agents:
                    use_rl_control = red_rl_mask.get(agent_id, False) or args.disable_hybrid_red_control
                    if use_rl_control:
                        value = np.asarray(action_policy[agent_id], dtype=np.float32).copy()
                        env_action, _ = policy_action_to_env_action(
                            value,
                            mode_noise_std=float(args.noise_std),
                            angle_noise_std=float(args.noise_std),
                            max_turn_rad=float(args.max_turn_rad),
                        )
                        action_raw[agent_id] = value
                        action_exec[agent_id] = env_action
                    else:
                        patrol_action = np.asarray(patrol_actions[agent_id], dtype=np.float32).copy()
                        action_raw[agent_id] = env_action_to_policy_action_proxy(patrol_action)
                        action_exec[agent_id] = patrol_action

            if args.print_action_console and step_id % max(1, args.print_action_every) == 0:
                print(f"[ActionRaw] ep={episode + 1} step={step_id} {action_text_verbose(action_raw)}")
                print(f"[ActionExec] ep={episode + 1} step={step_id} {action_text_verbose(action_exec)}")

            next_obs, reward, terminations, truncations, info = env.step(action_exec)
            next_obs = env.Normalization(next_obs)
            done = {agent_id: terminations[agent_id] or truncations[agent_id] for agent_id in env.agents}
            blue_action = getattr(env, "last_blue_actions", {})
            frames.append(build_frame(env, episode + 1, step_id, info, action_exec, blue_action, reward))
            for agent_id, value in reward.items():
                agent_reward[agent_id] += float(value)
            obs = next_obs

        win_list.append(1 if info.get("win", False) else 0)
        lose_list.append(1 if info.get("lose", False) else 0)
        caught_blue_list.append(float(info.get("caught_blue", 0)))
        for agent_id in agent_reward:
            episode_rewards[agent_id][episode] = agent_reward[agent_id]
        print(
            f"episode {episode + 1}, "
            + " ".join(f"{agent_id}:{agent_reward[agent_id]:.2f};" for agent_id in agent_reward)
            + f" win_rate:{sum(win_list)/(episode+1):.3f};"
            + f" lose_rate:{sum(lose_list)/(episode+1):.3f};"
            + f" avg_caught:{sum(caught_blue_list)/(episode+1):.3f};"
        )

    summary = {
        "episode_rewards": episode_rewards,
        "win_rate": sum(win_list) / max(1, len(win_list)),
        "lose_rate": sum(lose_list) / max(1, len(lose_list)),
        "avg_caught_blue": sum(caught_blue_list) / max(1, len(caught_blue_list)),
    }
    return frames, summary


def _frame_report(frame, prev_frame):
    curr_entities = {entity["uid"]: entity for entity in frame["entities"]}
    prev_entities = {entity["uid"]: entity for entity in prev_frame["entities"]}
    red_lines = []
    blue_lines = []
    for uid, value in sorted(frame["red_action"].items()):
        linear_cmd, angular_cmd = decode_action(value)
        entity = curr_entities.get(uid, {})
        prev = prev_entities.get(uid, entity)
        disp = math.hypot(entity.get("x", 0.0) - prev.get("x", 0.0), entity.get("y", 0.0) - prev.get("y", 0.0))
        red_lines.append(f"{uid}: v_cmd={linear_cmd:.2f}, w_cmd={angular_cmd:.2f}, 位移={disp:.2f}")
    for uid, value in sorted(frame["blue_action"].items()):
        linear_cmd, angular_cmd = decode_action(value)
        entity = curr_entities.get(uid, {})
        prev = prev_entities.get(uid, entity)
        disp = math.hypot(entity.get("x", 0.0) - prev.get("x", 0.0), entity.get("y", 0.0) - prev.get("y", 0.0))
        blue_lines.append(f"{uid}: v_cmd={linear_cmd:.2f}, w_cmd={angular_cmd:.2f}, 位移={disp:.2f}")

    capture_events = frame["info"].get("capture_events", [])
    if capture_events:
        capture_text = " | ".join(f"{event['attacker']} 捕获 {event['target']}" for event in capture_events)
    else:
        capture_text = "本帧无捕获"

    shared_targets = frame.get("team_visible_blue_ids", [])
    memory_targets = frame.get("team_memory_blue_ids", [])
    shared_text = ",".join(shared_targets) if shared_targets else "无"
    memory_text = ",".join(memory_targets) if memory_targets else "无"
    subtitle = (
        f"追逃播报: {capture_text}。红方已捕获 {frame['info'].get('caught_blue', 0)} / 3。"
        f" 共享目标: {shared_text}。共享记忆: {memory_text}"
    )
    return red_lines or ["无"], blue_lines or ["无"], subtitle


def draw_player(frames, summary, args):
    if not frames:
        return

    fig = plt.figure(figsize=(12, 8))
    ax_map = fig.add_axes([0.05, 0.12, 0.62, 0.78])
    ax_panel = fig.add_axes([0.71, 0.12, 0.26, 0.78])
    ax_panel.axis("off")

    frame_info_text = ax_map.text(0.02, 0.98, "", transform=ax_map.transAxes, va="top", ha="left", fontsize=11)
    subtitle_ax = fig.add_axes([0.05, 0.91, 0.92, 0.06])
    subtitle_ax.axis("off")
    subtitle_text = subtitle_ax.text(0.5, 0.5, "", transform=subtitle_ax.transAxes, ha="center", va="center", fontsize=15)

    slider_ax = fig.add_axes([0.20, 0.03, 0.42, 0.04])
    prev_ax = fig.add_axes([0.05, 0.025, 0.10, 0.05])
    play_ax = fig.add_axes([0.64, 0.025, 0.10, 0.05])
    next_ax = fig.add_axes([0.76, 0.025, 0.10, 0.05])

    frame_slider = Slider(slider_ax, "帧", 0, len(frames) - 1, valinit=0, valstep=1)
    btn_prev = Button(prev_ax, "上一帧")
    btn_play = Button(play_ax, "播放")
    btn_next = Button(next_ax, "下一帧")

    state = {"playing": False, "cursor": 0}
    artists = {}
    capture_rings = []

    first_entities = frames[0]["entities"]
    first_visible_map = frames[0].get("visible_blue_map", {})
    first_memory_targets = frames[0].get("shared_memory_targets", {})
    for entity in first_entities:
        color = "tab:red" if entity["team"] == "Red" else "tab:blue"
        marker = Circle((entity["x"], entity["y"]), radius=args.vehicle_radius, color=color, alpha=0.85)
        ax_map.add_patch(marker)
        label = ax_map.text(entity["x"], entity["y"] + 3.0, entity["uid"], ha="center", fontsize=8, color=color)
        speed_text = ax_map.text(entity["x"], entity["y"] - 3.2, "v=0.00", ha="center", fontsize=8, color=color)
        artist_pack = {
            "marker": marker,
            "label": label,
            "speed": speed_text,
        }
        if entity["team"] == "Red":
            fov_patch = Wedge(
                (entity["x"], entity["y"]),
                args.visibility_range,
                math.degrees(entity["heading"]) - args.visibility_fov_deg * 0.5,
                math.degrees(entity["heading"]) + args.visibility_fov_deg * 0.5,
                color="tab:red",
                alpha=0.08,
            )
            ax_map.add_patch(fov_patch)
            ring = Circle((entity["x"], entity["y"]), radius=args.capture_radius, color="tab:red", fill=False, linestyle="--", alpha=0.18)
            ax_map.add_patch(ring)
            capture_rings.append((entity["uid"], ring))
            patrol_marker = ax_map.plot([], [], marker="x", color="darkorange", markersize=8, markeredgewidth=2.0)[0]
            artist_pack["fov"] = fov_patch
            artist_pack["patrol"] = patrol_marker
        else:
            visible_any = any(entity["uid"] in ids for ids in first_visible_map.values())
            marker.set_alpha(0.85 if visible_any else 0.25)
        artists[entity["uid"]] = artist_pack
    memory_markers = {}
    for blue_uid in sorted(first_memory_targets):
        memory_marker = ax_map.plot([], [], marker="x", color="goldenrod", markersize=9, markeredgewidth=2.0)[0]
        memory_label = ax_map.text(0.0, 0.0, "", fontsize=7, ha="center", color="darkgoldenrod")
        memory_markers[blue_uid] = {"marker": memory_marker, "label": memory_label}

    ax_map.set_xlim(0, args.map_width)
    ax_map.set_ylim(0, args.map_height)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_title("3v3 追逃逐帧回放")
    ax_map.grid(alpha=0.25)

    panel_text = ax_panel.text(0.02, 0.98, "", va="top", ha="left", fontsize=10.5)

    def update_frame(index):
        i = int(max(0, min(index, len(frames) - 1)))
        frame = frames[i]
        prev_frame = frames[max(0, i - 1)]
        entities = {entity["uid"]: entity for entity in frame["entities"]}
        visibility_map = frame.get("visible_blue_map", {})
        memory_targets = frame.get("shared_memory_targets", {})
        visible_blue_any = {
            blue_uid
            for visible_blue_ids in visibility_map.values()
            for blue_uid in visible_blue_ids
        }
        memory_only_ids = {blue_uid for blue_uid in memory_targets if blue_uid not in visible_blue_any}
        patrol_targets = frame.get("patrol_targets", {})
        for uid, entity in entities.items():
            artist = artists[uid]
            artist["marker"].center = (entity["x"], entity["y"])
            color = "tab:red" if entity["team"] == "Red" else "tab:blue"
            artist["marker"].set_color(color)
            if entity["team"] == "Red":
                artist["marker"].set_alpha(0.85 if entity["alive"] else 0.25)
                artist["fov"].set_center((entity["x"], entity["y"]))
                artist["fov"].set_theta1(math.degrees(entity["heading"]) - args.visibility_fov_deg * 0.5)
                artist["fov"].set_theta2(math.degrees(entity["heading"]) + args.visibility_fov_deg * 0.5)
                artist["fov"].set_alpha(0.08 if entity["alive"] else 0.03)
                patrol_target = patrol_targets.get(uid)
                if entity["alive"] and patrol_target and not visibility_map.get(uid):
                    artist["patrol"].set_data([patrol_target[0]], [patrol_target[1]])
                else:
                    artist["patrol"].set_data([], [])
            else:
                blue_alpha = 0.85 if uid in visible_blue_any else 0.25
                if not entity["alive"]:
                    blue_alpha = 0.18
                artist["marker"].set_alpha(blue_alpha)
            artist["label"].set_position((entity["x"], entity["y"] + 3.0))
            artist["speed"].set_position((entity["x"], entity["y"] - 3.2))
            artist["speed"].set_text(f"v={entity['speed']:.2f}")
            artist["speed"].set_alpha(1.0 if entity["alive"] else 0.25)

        for blue_uid, memory_artist in memory_markers.items():
            if blue_uid in memory_only_ids:
                mx, my, _, ttl = memory_targets.get(blue_uid, [0.0, 0.0, 0.0, 0.0])
                memory_artist["marker"].set_data([mx], [my])
                memory_artist["label"].set_position((mx, my - 2.8))
                memory_artist["label"].set_text(f"mem {blue_uid} ({ttl:.0f})")
            else:
                memory_artist["marker"].set_data([], [])
                memory_artist["label"].set_text("")

        for uid, ring in capture_rings:
            entity = entities[uid]
            ring.center = (entity["x"], entity["y"])
            ring.set_alpha(0.18 if entity["alive"] else 0.05)

        red_lines, blue_lines, subtitle = _frame_report(frame, prev_frame)
        summary_text = [
            f"回合: {frame['episode']}  步数: {frame['step']}",
            f"胜率: {summary['win_rate']:.3f}",
            f"负率: {summary['lose_rate']:.3f}",
            f"平均捕获数: {summary['avg_caught_blue']:.3f}",
            f"通信共享: {'开' if frame.get('communication_enabled', False) else '关'}",
            f"队友动作共享: {'开' if frame.get('teammate_action_share_enabled', False) else '关'}",
            "红方模式: " + " | ".join(
                f"{uid}:{frame.get('red_control_mode', {}).get(uid, 'unknown')}"
                for uid in sorted(frame.get("red_control_mode", {}))
            ) if frame.get("red_control_mode") else "红方模式: 无",
            "",
            "红方动作:",
        ]
        for line in red_lines[:4]:
            summary_text.extend(textwrap.wrap("  " + line, width=32))
        summary_text.append("")
        summary_text.append("蓝方动作:")
        for line in blue_lines[:4]:
            summary_text.extend(textwrap.wrap("  " + line, width=32))
        summary_text.append("")
        summary_text.append("队友动作观测:")
        teammate_action_map = frame.get("red_teammate_action_map", {})
        if teammate_action_map:
            for red_uid in sorted(teammate_action_map):
                mate_map = teammate_action_map.get(red_uid, {})
                mate_text = " | ".join(
                    f"{mate_uid}:{[round(float(v), 2) for v in mate_action]}"
                    for mate_uid, mate_action in sorted(mate_map.items())
                ) if mate_map else "无"
                summary_text.extend(textwrap.wrap(f"  {red_uid} <- {mate_text}", width=32))
        else:
            summary_text.append("  无")
        summary_text.append("")
        summary_text.append("即时奖励:")
        reward_text = " | ".join(f"{uid}:{value:.2f}" for uid, value in sorted(frame["reward"].items())) if frame["reward"] else "无"
        summary_text.extend(textwrap.wrap("  " + reward_text, width=32))
        summary_text.append("")
        summary_text.append(f"已捕获蓝方: {frame['info'].get('caught_blue', 0)}")
        summary_text.append(f"剩余蓝方: {frame['info'].get('remaining_blue', 0)}")
        summary_text.append("共享记忆: " + (",".join(frame.get("team_memory_blue_ids", [])) if frame.get("team_memory_blue_ids") else "无"))
        panel_text.set_text("\n".join(summary_text))

        frame_info_text.set_text(f"帧 {i}/{len(frames)-1}")
        subtitle_text.set_text(subtitle)
        fig.canvas.draw_idle()

    def on_slider(_):
        state["cursor"] = int(frame_slider.val)
        update_frame(state["cursor"])

    frame_slider.on_changed(on_slider)

    def play_pause(_):
        state["playing"] = not state["playing"]
        btn_play.label.set_text("暂停" if state["playing"] else "播放")

    def prev_frame(_):
        state["playing"] = False
        btn_play.label.set_text("播放")
        frame_slider.set_val(max(0, int(frame_slider.val) - 1))

    def next_frame(_):
        state["playing"] = False
        btn_play.label.set_text("播放")
        frame_slider.set_val(min(len(frames) - 1, int(frame_slider.val) + 1))

    btn_play.on_clicked(play_pause)
    btn_prev.on_clicked(prev_frame)
    btn_next.on_clicked(next_frame)

    timer = fig.canvas.new_timer(interval=max(10, int(1000 / max(1, args.fps))))

    def timer_step():
        if not state["playing"]:
            return
        if state["cursor"] >= len(frames) - 1:
            state["playing"] = False
            btn_play.label.set_text("播放")
            return
        state["cursor"] += 1
        frame_slider.set_val(state["cursor"])

    timer.add_callback(timer_step)
    timer.start()

    update_frame(0)
    if not args.no_show:
        plt.show()
    else:
        plt.close(fig)


def benchmark_inference(args):
    if args.demo_only:
        raise ValueError("`--benchmark-inference` 需要加载模型，不能与 `--demo-only` 同时使用。")
    model_dir = os.path.join("./results", args.env_name, args.folder)
    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"模型目录不存在: {model_dir}")

    env, dim_info, _, is_continue = get_env(args.env_name, render_mode=False)
    maddpg = MADDPG.load(dim_info, is_continue, model_dir, max_turn_rad=float(args.max_turn_rad))

    obs, info = env.reset(args.policy_number, args.policy_noise_a, args.policy_noise_b)
    obs = env.Normalization(obs)
    warmup_steps = max(0, int(args.benchmark_warmup))
    for _ in range(warmup_steps):
        _ = maddpg.select_action(obs)

    measured_steps = max(1, int(args.benchmark_steps))
    costs_ms = []
    for _ in range(measured_steps):
        t0 = time.perf_counter()
        action_nor = maddpg.select_action(obs)
        t1 = time.perf_counter()
        costs_ms.append((t1 - t0) * 1000.0)
        action = {}
        patrol_actions = None if args.disable_hybrid_red_control else env.patrol_actions_for_red(args.red_patrol_noise_a, args.red_patrol_noise_b)
        red_rl_mask = dict(info.get("red_rl_mask", {}))
        for uid, value in action_nor.items():
            use_rl_control = red_rl_mask.get(uid, False) or args.disable_hybrid_red_control
            if use_rl_control:
                action[uid] = policy_action_to_env_action(value)[0]
            else:
                action[uid] = np.asarray(patrol_actions[uid], dtype=np.float32).copy()
        next_obs, _, terminations, truncations, info = env.step(action)
        obs = env.Normalization(next_obs)
        if any(terminations.values()) or any(truncations.values()):
            obs, info = env.reset(args.policy_number, args.policy_noise_a, args.policy_noise_b)
            obs = env.Normalization(obs)

    arr = np.array(costs_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    hz = 1000.0 / mean_ms if mean_ms > 1e-12 else float("inf")
    print("\n==== 推理速度统计（select_action） ====")
    print(f"测试平台: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"主机名: {socket.gethostname()} | Python: {platform.python_version()}")
    print(f"模型目录: {model_dir}")
    print(f"平均耗时: {mean_ms:.4f} ms/step")
    print(f"P95: {float(np.percentile(arr, 95)):.4f} ms | 吞吐: {hz:.2f} step/s")
    print("====================================\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_name", type=str, default="toy_env", choices=["toy_env"])
    parser.add_argument("--folder", type=str, default="MADDPG_simple_1")
    parser.add_argument("--episode-num", type=int, default=1)
    parser.add_argument("--episode-length", type=int, default=160)
    parser.add_argument("--noise_std", type=float, default=0.0)
    parser.add_argument("--max_turn_rad", type=float, default=DEFAULT_MAX_TURN_RAD)
    parser.add_argument("--policy_number", type=int, default=1)
    parser.add_argument("--policy_noise_a", type=float, default=0.05)
    parser.add_argument("--policy_noise_b", type=float, default=0.15)
    parser.add_argument("--demo-only", action="store_true", help="纯演示模式，不加载强化学习模型")
    parser.add_argument("--red-policy", type=str, default="heuristic", choices=["heuristic", "random"], help="纯演示模式下红方策略")
    parser.add_argument("--red-noise-a", type=float, default=0.02, help="纯演示模式下红方线速度噪声")
    parser.add_argument("--red-noise-b", type=float, default=0.05, help="纯演示模式下红方角速度噪声")
    parser.add_argument("--disable-hybrid-red-control", action="store_true")
    parser.add_argument("--red-patrol-noise-a", type=float, default=0.02)
    parser.add_argument("--red-patrol-noise-b", type=float, default=0.05)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--config-path", type=str, default=str(Path(__file__).parent / "config.toml"))
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--benchmark-inference", action="store_true")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--benchmark-steps", type=int, default=500)
    parser.add_argument("--benchmark-warmup", type=int, default=50)
    parser.add_argument("--print-action-console", action="store_true")
    parser.add_argument("--print-action-every", type=int, default=1)
    args = parser.parse_args()

    visual_params = load_visual_params(args.config_path)
    args.map_width = visual_params["map_width"]
    args.map_height = visual_params["map_height"]
    args.capture_radius = visual_params["capture_radius"]
    args.vehicle_radius = visual_params["vehicle_radius"]
    args.visibility_range = visual_params["visibility_range"]
    args.visibility_fov_deg = visual_params["visibility_fov_deg"]

    if args.benchmark_inference:
        benchmark_inference(args)
        if args.benchmark_only:
            return

    frames, summary = run_rollout(args)
    draw_player(frames, summary, args)


if __name__ == "__main__":
    main()
    
