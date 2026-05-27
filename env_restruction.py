"""3v3 追逃环境，红方追击、蓝方逃逸，动作语义为连续线速度和角速度。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import toml
from gymnasium import spaces
from matplotlib.patches import Wedge

from mytyping import Action, Info, Observation, Reward, TeamName

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

__all__ = ["ToyEnv", "config", "Tank"]


class ConfigDict(dict):
    """最小可用的属性访问字典，避免运行时依赖 addict。"""

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def __setattr__(self, key, value):
        self[key] = value


def _to_config_dict(value):
    if isinstance(value, dict):
        return ConfigDict({k: _to_config_dict(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_config_dict(v) for v in value]
    return value


config = _to_config_dict(toml.load(Path(__file__).parent / "config.toml"))


def _clip(value: float, lower: float, upper: float) -> float:
    return float(min(max(value, lower), upper))


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(float(angle)), math.cos(float(angle)))


def _wrap_angle_2pi(angle: float) -> float:
    return float(angle) % (2.0 * math.pi)


def _safe_norm(x: float, y: float) -> float:
    return math.sqrt(x * x + y * y)


def _normalize_signed(value: float, scale: float) -> float:
    return _clip(value / max(scale, 1e-6), -1.0, 1.0)


@dataclass
class CaptureEvent:
    attacker: str
    target: str
    distance: float


class Tank:
    """追逃任务中的车辆实体。"""

    id_counter: dict[str, int] = {"Red": 0, "Blue": 0}
    PHYSICS_LENGTH = 6.0
    PHYSICS_WIDTH = 3.3 + 2 * (0.68 + 0.12)

    def __init__(self, x: float, y: float, team: TeamName) -> None:
        assert team in TeamName.__args__
        self.team = team
        self.uid = f"{team}-tank-{Tank.id_counter[team]}"
        Tank.id_counter[team] += 1

        self.x = float(x)
        self.y = float(y)
        self.heading = 0.0 if team == "Red" else math.pi
        self.body_angle = self.heading

        self.radius = float(config.tank.radius)
        self.max_linear_speed = float(config.tank.max_linear_speed)
        self.max_angular_speed = float(config.tank.max_angular_speed)

        self.speed = 0.0
        self.angular_velocity = 0.0
        self.last_linear_cmd = 0.0
        self.last_angular_cmd = 0.0
        self.boundary_hit = False
        self.hp = 1.0

    @property
    def alive(self) -> bool:
        return self.hp > 1e-6

    @property
    def collision_radius(self) -> float:
        return self.radius

    def apply_action(self, linear_cmd: float, angular_cmd: float, dt: float, map_width: float, map_height: float) -> None:
        if not self.alive:
            self.speed = 0.0
            self.angular_velocity = 0.0
            self.last_linear_cmd = 0.0
            self.last_angular_cmd = 0.0
            self.boundary_hit = False
            return

        linear_cmd = _clip(linear_cmd, -1.0, 1.0)
        angular_cmd = _clip(angular_cmd, -1.0, 1.0)
        self.last_linear_cmd = linear_cmd
        self.last_angular_cmd = angular_cmd
        self.speed = linear_cmd * self.max_linear_speed
        self.angular_velocity = angular_cmd * self.max_angular_speed

        self.heading = _wrap_angle_2pi(self.heading + self.angular_velocity * dt)
        self.body_angle = self.heading

        old_x = self.x
        old_y = self.y
        new_x = self.x + self.speed * math.cos(self.heading) * dt
        new_y = self.y + self.speed * math.sin(self.heading) * dt
        self.x = _clip(new_x, self.radius, map_width - self.radius)
        self.y = _clip(new_y, self.radius, map_height - self.radius)
        self.boundary_hit = abs(self.x - new_x) > 1e-6 or abs(self.y - new_y) > 1e-6
        if self.boundary_hit and abs(self.x - old_x) < 1e-6 and abs(self.y - old_y) < 1e-6:
            self.speed = 0.0

    def deactivate(self) -> None:
        self.hp = 0.0
        self.speed = 0.0
        self.angular_velocity = 0.0


class Team:
    def __init__(self, name: TeamName) -> None:
        assert name in TeamName.__args__
        self.name = name
        radius = float(config.tank.radius)
        tank_num = int(config.team.get(f"n_{name.lower()}_tank"))
        spawn_x = float(config.map.width * 0.18) if name == "Red" else float(config.map.width * 0.82)
        spawn_y = self._evenly_spaced_y(tank_num, radius)
        self.tanks = [Tank(spawn_x, spawn_y[i], name) for i in range(tank_num)]
        self.soldiers: list = []

    @staticmethod
    def _evenly_spaced_y(count: int, radius: float) -> list[float]:
        if count <= 0:
            return []
        bottom = radius + 8.0
        top = float(config.map.height) - radius - 8.0
        if count == 1:
            return [(bottom + top) * 0.5]
        step = (top - bottom) / max(count - 1, 1)
        return [bottom + i * step for i in range(count)]

    @property
    def alives(self) -> list[bool]:
        return [tank.alive for tank in self.tanks]


class ToyEnv:
    """红方 3 台车学习追击，蓝方 3 台车使用启发式逃跑，红方可队内共享发现结果。"""

    def __init__(self, render_mode: bool = False) -> None:
        self.render_mode = render_mode
        self.dt = float(config.sim.dt)
        self.map_width = float(config.map.width)
        self.map_height = float(config.map.height)
        self.share_detection = bool(getattr(config.communication, "share_detection", True))
        self.share_teammate_actions = bool(getattr(config.communication, "share_teammate_actions", True))
        self.shared_memory_steps = int(getattr(config.communication, "shared_memory_steps", 10))
        self.memory_for_control = bool(getattr(config.communication, "memory_for_control", True))
        self.visibility_range = float(config.tank.visibility_range)
        self.visibility_fov_deg = float(config.tank.visibility_fov_deg)
        self.visibility_half_rad = math.radians(self.visibility_fov_deg) * 0.5
        self.capture_radius = float(config.pursuit.capture_radius)
        self.capture_progress_radius = float(config.pursuit.capture_progress_radius)
        self.desired_teammate_spacing = float(config.pursuit.desired_teammate_spacing)
        self.patrol_reach_radius = float(config.patrol.reach_radius)
        self.patrol_linear_cmd = float(config.patrol.linear_cmd)
        self.step_penalty = float(config.reward.step_penalty)
        self.approach_scale = float(config.reward.approach_scale)
        self.teammate_spacing_scale = float(config.reward.teammate_spacing_scale)
        self.boundary_penalty = float(config.reward.boundary_penalty)
        self.capture_bonus = float(config.reward.capture_bonus)
        self.team_capture_bonus = float(config.reward.team_capture_bonus)
        self.win_bonus = float(config.reward.win_bonus)
        self.lose_penalty = float(config.reward.lose_penalty)
        self.episode_length = int(config.max_steps)

        self.red_team = Team("Red")
        self.blue_team = Team("Blue")
        self.agents = [tank.uid for tank in self.red_team.tanks]
        self.agents_e = [tank.uid for tank in self.blue_team.tanks]
        self.patrol_points = self._build_patrol_points()
        self.red_patrol_indices: dict[str, int] = {}
        self.red_visible_blue_ids: dict[str, list[str]] = {}
        self.shared_target_memory: dict[str, dict[str, float]] = {}
        self._reset_red_patrol_state()
        self._update_shared_target_memory(decay=False)

        self.step_ = 0
        self.episode_count = 0
        self.policy = int(config.evader.default_policy)
        self.noise_a = 0.0
        self.noise_b = 0.0

        self.last_red_actions: dict[str, list[float]] = {}
        self.last_blue_actions: dict[str, list[float]] = {}
        self.capture_events: list[dict[str, float | str]] = []
        self.prev_nearest_blue_dist: dict[str, float] = {}
        self._obs_dim = len(next(iter(self.get_obs().values())))

        self.fig = None
        self.ax = None
        if self.render_mode:
            self.init_render()

    @property
    def num_agents(self) -> int:
        return len(self.agents)

    @property
    def tanks(self) -> list[Tank]:
        return self.red_team.tanks + self.blue_team.tanks

    @property
    def red_tanks(self) -> list[Tank]:
        return self.red_team.tanks

    @property
    def blue_tanks(self) -> list[Tank]:
        return self.blue_team.tanks

    @property
    def soldiers(self) -> list:
        return []

    @property
    def red_soldiers(self) -> list:
        return []

    @property
    def blue_soldiers(self) -> list:
        return []

    def sample(self) -> dict[str, Action]:
        return {
            uid: np.random.uniform(-1.0, 1.0, size=2).astype(np.float32)
            for uid in self.agents
        }

    @staticmethod
    def _action_value(a) -> list[float]:
        arr = np.asarray(a, dtype=np.float32).reshape(-1)
        return [float(v) for v in arr]

    def _decode_action(self, action) -> np.ndarray:
        arr = np.asarray(action, dtype=np.float32).reshape(-1)
        if arr.shape[0] != 2:
            raise ValueError(f"Action must be 2D [linear_cmd, angular_cmd], got shape={arr.shape}")
        return np.clip(arr, -1.0, 1.0)

    def _distance(self, a: Tank, b: Tank) -> float:
        return math.hypot(a.x - b.x, a.y - b.y)

    def _nearest_enemy(self, vehicle: Tank, enemies: list[Tank]) -> tuple[Tank | None, float]:
        best_enemy = None
        best_dist = float("inf")
        for enemy in enemies:
            if not enemy.alive:
                continue
            dist = self._distance(vehicle, enemy)
            if dist < best_dist:
                best_enemy = enemy
                best_dist = dist
        return best_enemy, best_dist

    def _team_centroid(self, vehicles: list[Tank]) -> tuple[float, float] | None:
        alive = [v for v in vehicles if v.alive]
        if not alive:
            return None
        return (
            float(np.mean([v.x for v in alive])),
            float(np.mean([v.y for v in alive])),
        )

    def _is_visible(self, observer: Tank, target: Tank) -> bool:
        if not observer.alive or not target.alive:
            return False
        dx = target.x - observer.x
        dy = target.y - observer.y
        distance = math.hypot(dx, dy)
        if distance > self.visibility_range:
            return False
        target_heading = math.atan2(dy, dx)
        return abs(_wrap_angle(target_heading - observer.heading)) <= self.visibility_half_rad

    def _visible_enemies(self, vehicle: Tank, enemies: list[Tank]) -> list[Tank]:
        return [enemy for enemy in enemies if self._is_visible(vehicle, enemy)]

    def _nearest_visible_enemy(self, vehicle: Tank, enemies: list[Tank]) -> tuple[Tank | None, float]:
        visible = self._visible_enemies(vehicle, enemies)
        if not visible:
            return None, float("inf")
        return self._nearest_enemy(vehicle, visible)

    def _get_direct_red_visibility_map(self) -> dict[str, list[str]]:
        return {
            red.uid: [blue.uid for blue in self.blue_tanks if self._is_visible(red, blue)]
            for red in self.red_tanks
        }

    def _update_shared_target_memory(self, decay: bool) -> dict[str, list[str]]:
        direct_map = self._get_direct_red_visibility_map()
        alive_blue_ids = {blue.uid for blue in self.blue_tanks if blue.alive}

        if decay:
            for blue_uid in list(self.shared_target_memory.keys()):
                if blue_uid not in alive_blue_ids:
                    self.shared_target_memory.pop(blue_uid, None)
                    continue
                self.shared_target_memory[blue_uid]["ttl"] = float(self.shared_target_memory[blue_uid].get("ttl", 0.0) - 1.0)
                if self.shared_target_memory[blue_uid]["ttl"] <= 0.0:
                    self.shared_target_memory.pop(blue_uid, None)

        observed_ids = {blue_uid for blue_ids in direct_map.values() for blue_uid in blue_ids}
        for blue in self.blue_tanks:
            if blue.uid in observed_ids and blue.alive:
                self.shared_target_memory[blue.uid] = {
                    "x": float(blue.x),
                    "y": float(blue.y),
                    "heading": float(blue.heading),
                    "ttl": float(self.shared_memory_steps),
                }
        return direct_map

    def _active_shared_target_memory(self) -> dict[str, dict[str, float]]:
        alive_blue_ids = {blue.uid for blue in self.blue_tanks if blue.alive}
        return {
            blue_uid: dict(memory)
            for blue_uid, memory in self.shared_target_memory.items()
            if blue_uid in alive_blue_ids and float(memory.get("ttl", 0.0)) > 0.0
        }

    def _get_shared_red_visibility_map(self, direct_map: dict[str, list[str]] | None = None) -> dict[str, list[str]]:
        if direct_map is None:
            direct_map = self._get_direct_red_visibility_map()
        shared_visible_ids = sorted(
            {
                blue_uid
                for blue_ids in direct_map.values()
                for blue_uid in blue_ids
            }
        )
        visibility_map = {red.uid: list(shared_visible_ids) for red in self.red_tanks}
        self.red_visible_blue_ids = visibility_map
        return visibility_map

    def _build_patrol_points(self) -> list[tuple[float, float]]:
        x_fracs = [float(v) for v in getattr(config.patrol, "x_fractions", [0.3, 0.5, 0.7])]
        y_fracs = [float(v) for v in getattr(config.patrol, "y_fractions", [0.2, 0.5, 0.8])]
        points: list[tuple[float, float]] = []
        for row_idx, y_frac in enumerate(y_fracs):
            x_iter = x_fracs if row_idx % 2 == 0 else list(reversed(x_fracs))
            for x_frac in x_iter:
                x = _clip(x_frac * self.map_width, 0.0, self.map_width)
                y = _clip(y_frac * self.map_height, 0.0, self.map_height)
                points.append((x, y))
        if not points:
            points.append((self.map_width * 0.5, self.map_height * 0.5))
        return points

    def _reset_red_patrol_state(self) -> None:
        total_points = max(len(self.patrol_points), 1)
        stride = max(total_points // max(len(self.red_tanks), 1), 1)
        self.red_patrol_indices = {}
        for idx, tank in enumerate(self.red_tanks):
            self.red_patrol_indices[tank.uid] = (idx * stride) % total_points
        self.red_visible_blue_ids = {tank.uid: [] for tank in self.red_tanks}

    def _patrol_target_for(self, vehicle: Tank, advance: bool = True) -> tuple[float, float]:
        if not self.patrol_points:
            return (self.map_width * 0.5, self.map_height * 0.5)
        total_points = len(self.patrol_points)
        current_idx = self.red_patrol_indices.get(vehicle.uid, 0) % total_points
        target = self.patrol_points[current_idx]
        if advance and total_points > 1:
            dist = math.hypot(vehicle.x - target[0], vehicle.y - target[1])
            if dist <= self.patrol_reach_radius:
                current_idx = (current_idx + 1) % total_points
                self.red_patrol_indices[vehicle.uid] = current_idx
                target = self.patrol_points[current_idx]
            else:
                self.red_patrol_indices[vehicle.uid] = current_idx
        return target

    def _patrol_action(self, vehicle: Tank, noise_a: float, noise_b: float) -> np.ndarray:
        target_x, target_y = self._patrol_target_for(vehicle, advance=True)
        target_heading = math.atan2(target_y - vehicle.y, target_x - vehicle.x) + np.random.normal(0.0, noise_b)
        distance = math.hypot(target_x - vehicle.x, target_y - vehicle.y)
        linear_cmd = self.patrol_linear_cmd if distance > self.patrol_reach_radius else 0.35
        angle_error = abs(_wrap_angle(target_heading - vehicle.heading))
        if angle_error > math.pi / 3.0:
            linear_cmd = min(linear_cmd, 0.35)
        linear_cmd += float(np.random.normal(0.0, noise_a))
        return self._target_heading_action(vehicle, target_heading, linear_cmd)

    def _get_red_visibility_map(self) -> dict[str, list[str]]:
        direct_map = self._get_direct_red_visibility_map()
        if self.share_detection:
            return self._get_shared_red_visibility_map(direct_map)
        self.red_visible_blue_ids = direct_map
        return direct_map

    def _get_red_perception_context(self) -> dict[str, object]:
        direct_map = self._get_direct_red_visibility_map()
        visible_map = self._get_shared_red_visibility_map(direct_map) if self.share_detection else direct_map
        shared_memory = self._active_shared_target_memory()

        memory_map: dict[str, list[str]] = {}
        tracked_map: dict[str, list[str]] = {}
        red_rl_mask: dict[str, bool] = {}
        red_control_mode: dict[str, str] = {}
        for red in self.red_tanks:
            visible_ids = set(visible_map.get(red.uid, []))
            memory_ids = [blue_uid for blue_uid in shared_memory if blue_uid not in visible_ids]
            tracked_ids = sorted(visible_ids.union(memory_ids)) if self.memory_for_control else sorted(visible_ids)
            memory_map[red.uid] = memory_ids
            tracked_map[red.uid] = tracked_ids
            red_rl_mask[red.uid] = len(tracked_ids) > 0
            if visible_ids:
                red_control_mode[red.uid] = "rl_visible"
            elif self.memory_for_control and memory_ids:
                red_control_mode[red.uid] = "rl_memory"
            else:
                red_control_mode[red.uid] = "patrol"

        return {
            "direct_map": direct_map,
            "visible_map": visible_map,
            "memory_map": memory_map,
            "tracked_map": tracked_map,
            "shared_memory": shared_memory,
            "red_rl_mask": red_rl_mask,
            "red_control_mode": red_control_mode,
        }

    def _target_heading_action(self, vehicle: Tank, target_heading: float, linear_cmd: float) -> np.ndarray:
        angle_error = _wrap_angle(target_heading - vehicle.heading)
        angular_cmd = _clip(angle_error / max(vehicle.max_angular_speed * self.dt, 1e-6), -1.0, 1.0)
        return np.array([_clip(linear_cmd, -1.0, 1.0), angular_cmd], dtype=np.float32)

    def _heuristic_pursuit_action(self, vehicle: Tank, noise_a: float, noise_b: float) -> np.ndarray:
        context = self._get_red_perception_context()
        shared_visible_ids = set(context["visible_map"].get(vehicle.uid, []))
        visible_enemies = [blue for blue in self.blue_tanks if blue.uid in shared_visible_ids and blue.alive]
        enemy, distance = self._nearest_enemy(vehicle, visible_enemies)
        if enemy is None:
            shared_memory = context["shared_memory"]
            remembered_targets: list[tuple[float, dict[str, float]]] = []
            for blue_uid in context["memory_map"].get(vehicle.uid, []):
                memory = shared_memory.get(blue_uid)
                if memory is None:
                    continue
                remembered_targets.append(
                    (
                        math.hypot(float(memory["x"]) - vehicle.x, float(memory["y"]) - vehicle.y),
                        memory,
                    )
                )
            if remembered_targets:
                _, target_memory = min(remembered_targets, key=lambda item: item[0])
                target_heading = math.atan2(
                    float(target_memory["y"]) - vehicle.y,
                    float(target_memory["x"]) - vehicle.x,
                ) + np.random.normal(0.0, noise_b)
                linear_cmd = 0.85 + float(np.random.normal(0.0, noise_a))
                return self._target_heading_action(vehicle, target_heading, _clip(linear_cmd, -1.0, 1.0))
            return self._patrol_action(vehicle, noise_a, noise_b)
        target_heading = math.atan2(enemy.y - vehicle.y, enemy.x - vehicle.x) + np.random.normal(0.0, noise_b)
        linear_cmd = 1.0 if distance > self.capture_radius else 0.35
        linear_cmd += float(np.random.normal(0.0, noise_a))
        return self._target_heading_action(vehicle, target_heading, _clip(linear_cmd, -1.0, 1.0))

    def _boundary_avoid_vector(self, vehicle: Tank) -> np.ndarray:
        margin = float(config.evader.boundary_margin)
        force_x = 0.0
        force_y = 0.0
        if vehicle.x < margin:
            force_x += (margin - vehicle.x) / max(margin, 1e-6)
        if vehicle.x > self.map_width - margin:
            force_x -= (vehicle.x - (self.map_width - margin)) / max(margin, 1e-6)
        if vehicle.y < margin:
            force_y += (margin - vehicle.y) / max(margin, 1e-6)
        if vehicle.y > self.map_height - margin:
            force_y -= (vehicle.y - (self.map_height - margin)) / max(margin, 1e-6)
        return np.array([force_x, force_y], dtype=np.float32)

    def _boundary_escape_field(self, vehicle: Tank, threat: Tank | None) -> tuple[np.ndarray, np.ndarray, float]:
        margin = float(config.evader.boundary_margin)
        tangent = np.zeros(2, dtype=np.float32)
        inward = self._boundary_avoid_vector(vehicle)

        left_pressure = max(0.0, (margin - vehicle.x) / max(margin, 1e-6))
        right_pressure = max(0.0, (vehicle.x - (self.map_width - margin)) / max(margin, 1e-6))
        bottom_pressure = max(0.0, (margin - vehicle.y) / max(margin, 1e-6))
        top_pressure = max(0.0, (vehicle.y - (self.map_height - margin)) / max(margin, 1e-6))
        wall_pressure = max(left_pressure, right_pressure, bottom_pressure, top_pressure)

        if threat is None or wall_pressure <= 1e-6:
            return inward, tangent, wall_pressure

        if left_pressure > 0.0 or right_pressure > 0.0:
            tangent[1] += 1.0 if vehicle.y <= threat.y else -1.0
        if bottom_pressure > 0.0 or top_pressure > 0.0:
            tangent[0] += 1.0 if vehicle.x <= threat.x else -1.0

        tangent_norm = np.linalg.norm(tangent)
        if tangent_norm > 1e-6:
            tangent = tangent / tangent_norm
        return inward, tangent, wall_pressure

    def _largest_escape_gap_direction(self, vehicle: Tank, threats: list[Tank]) -> np.ndarray:
        alive_threats = [threat for threat in threats if threat.alive]
        if not alive_threats:
            return np.array([math.cos(vehicle.heading), math.sin(vehicle.heading)], dtype=np.float32)
        if len(alive_threats) == 1:
            dx = vehicle.x - alive_threats[0].x
            dy = vehicle.y - alive_threats[0].y
            norm = math.hypot(dx, dy)
            if norm < 1e-6:
                return np.array([math.cos(vehicle.heading), math.sin(vehicle.heading)], dtype=np.float32)
            return np.array([dx / norm, dy / norm], dtype=np.float32)

        angles = sorted(math.atan2(threat.y - vehicle.y, threat.x - vehicle.x) for threat in alive_threats)
        best_gap = -1.0
        best_mid = vehicle.heading
        for idx, angle in enumerate(angles):
            next_angle = angles[(idx + 1) % len(angles)]
            if idx == len(angles) - 1:
                next_angle += 2.0 * math.pi
            gap = next_angle - angle
            if gap > best_gap:
                best_gap = gap
                best_mid = angle + 0.5 * gap
        return np.array([math.cos(best_mid), math.sin(best_mid)], dtype=np.float32)

    def _open_field_vector(self, vehicle: Tank, threats: list[Tank]) -> np.ndarray:
        alive_threats = [threat for threat in threats if threat.alive]
        if not alive_threats:
            return np.array([math.cos(vehicle.heading), math.sin(vehicle.heading)], dtype=np.float32)

        x_fracs = (0.1, 0.25, 0.5, 0.75, 0.9)
        y_fracs = (0.1, 0.25, 0.5, 0.75, 0.9)
        best_score = -float("inf")
        best_point = np.array([vehicle.x, vehicle.y], dtype=np.float32)

        for x_frac in x_fracs:
            for y_frac in y_fracs:
                px = x_frac * self.map_width
                py = y_frac * self.map_height
                nearest_red = min(math.hypot(px - threat.x, py - threat.y) for threat in alive_threats)
                boundary_clearance = min(px, self.map_width - px, py, self.map_height - py)
                move_cost = 0.15 * math.hypot(px - vehicle.x, py - vehicle.y)
                score = nearest_red + 0.25 * boundary_clearance - move_cost
                if score > best_score:
                    best_score = score
                    best_point = np.array([px, py], dtype=np.float32)

        direction = best_point - np.array([vehicle.x, vehicle.y], dtype=np.float32)
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            return np.array([math.cos(vehicle.heading), math.sin(vehicle.heading)], dtype=np.float32)
        return direction / norm

    def _multi_threat_escape_vector(self, vehicle: Tank, threats: list[Tank]) -> np.ndarray:
        total = np.zeros(2, dtype=np.float32)
        for threat in threats:
            if not threat.alive:
                continue
            dx = vehicle.x - threat.x
            dy = vehicle.y - threat.y
            dist = math.hypot(dx, dy)
            if dist < 1e-6:
                continue
            weight = 1.0 / max(dist, 1.0)
            total += weight * np.array([dx / dist, dy / dist], dtype=np.float32)
        norm = float(np.linalg.norm(total))
        if norm < 1e-6:
            return np.array([math.cos(vehicle.heading), math.sin(vehicle.heading)], dtype=np.float32)
        return total / norm

    def _corner_escape_vector(self, vehicle: Tank, threats: list[Tank]) -> tuple[np.ndarray, float]:
        margin = float(getattr(config.evader, "corner_margin", config.evader.boundary_margin * 1.2))
        left_pressure = max(0.0, (margin - vehicle.x) / max(margin, 1e-6))
        right_pressure = max(0.0, (vehicle.x - (self.map_width - margin)) / max(margin, 1e-6))
        bottom_pressure = max(0.0, (margin - vehicle.y) / max(margin, 1e-6))
        top_pressure = max(0.0, (vehicle.y - (self.map_height - margin)) / max(margin, 1e-6))

        corner_pressure = 0.0
        corner_name = None
        if left_pressure > 0.0 and bottom_pressure > 0.0:
            corner_pressure = min(left_pressure, bottom_pressure)
            corner_name = "lb"
        elif left_pressure > 0.0 and top_pressure > 0.0:
            corner_pressure = min(left_pressure, top_pressure)
            corner_name = "lt"
        elif right_pressure > 0.0 and bottom_pressure > 0.0:
            corner_pressure = min(right_pressure, bottom_pressure)
            corner_name = "rb"
        elif right_pressure > 0.0 and top_pressure > 0.0:
            corner_pressure = min(right_pressure, top_pressure)
            corner_name = "rt"

        if corner_name is None or corner_pressure <= 1e-6:
            return np.zeros(2, dtype=np.float32), 0.0

        if corner_name == "lb":
            candidates = (
                np.array([1.0, 1.0], dtype=np.float32),
                np.array([1.0, 0.25], dtype=np.float32),
                np.array([0.25, 1.0], dtype=np.float32),
            )
        elif corner_name == "lt":
            candidates = (
                np.array([1.0, -1.0], dtype=np.float32),
                np.array([1.0, -0.25], dtype=np.float32),
                np.array([0.25, -1.0], dtype=np.float32),
            )
        elif corner_name == "rb":
            candidates = (
                np.array([-1.0, 1.0], dtype=np.float32),
                np.array([-1.0, 0.25], dtype=np.float32),
                np.array([-0.25, 1.0], dtype=np.float32),
            )
        else:
            candidates = (
                np.array([-1.0, -1.0], dtype=np.float32),
                np.array([-1.0, -0.25], dtype=np.float32),
                np.array([-0.25, -1.0], dtype=np.float32),
            )

        alive_threats = [threat for threat in threats if threat.alive]
        lookahead = float(getattr(config.evader, "corner_escape_lookahead", 18.0))
        best_score = -float("inf")
        best_vec = np.zeros(2, dtype=np.float32)
        for candidate in candidates:
            candidate = candidate / max(float(np.linalg.norm(candidate)), 1e-6)
            probe_x = vehicle.x + lookahead * float(candidate[0])
            probe_y = vehicle.y + lookahead * float(candidate[1])
            nearest_red = min(
                math.hypot(probe_x - threat.x, probe_y - threat.y) for threat in alive_threats
            ) if alive_threats else 0.0
            boundary_clearance = min(probe_x, self.map_width - probe_x, probe_y, self.map_height - probe_y)
            heading_align = float(np.dot(candidate, np.array([math.cos(vehicle.heading), math.sin(vehicle.heading)], dtype=np.float32)))
            score = nearest_red + 0.25 * boundary_clearance + 0.2 * heading_align
            if score > best_score:
                best_score = score
                best_vec = candidate
        return best_vec, corner_pressure

    def _edge_break_vector(self, vehicle: Tank) -> tuple[np.ndarray, float]:
        margin = float(getattr(config.evader, "boundary_margin", 10.0))
        left_pressure = max(0.0, (margin - vehicle.x) / max(margin, 1e-6))
        right_pressure = max(0.0, (vehicle.x - (self.map_width - margin)) / max(margin, 1e-6))
        bottom_pressure = max(0.0, (margin - vehicle.y) / max(margin, 1e-6))
        top_pressure = max(0.0, (vehicle.y - (self.map_height - margin)) / max(margin, 1e-6))
        edge_pressure = max(left_pressure, right_pressure, bottom_pressure, top_pressure)
        if edge_pressure <= 1e-6:
            return np.zeros(2, dtype=np.float32), 0.0

        target = np.array([self.map_width * 0.5, self.map_height * 0.5], dtype=np.float32)
        direction = target - np.array([vehicle.x, vehicle.y], dtype=np.float32)
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            return np.zeros(2, dtype=np.float32), edge_pressure
        return direction / norm, edge_pressure

    def _separation_vector(self, vehicle: Tank, teammates: list[Tank]) -> np.ndarray:
        separation_distance = float(config.evader.separation_distance)
        separation_weight = float(config.evader.separation_weight)
        out = np.zeros(2, dtype=np.float32)
        for mate in teammates:
            if mate.uid == vehicle.uid or not mate.alive:
                continue
            dx = vehicle.x - mate.x
            dy = vehicle.y - mate.y
            dist = _safe_norm(dx, dy)
            if dist < 1e-6 or dist >= separation_distance:
                continue
            gain = (separation_distance - dist) / separation_distance
            out += separation_weight * gain * np.array([dx / dist, dy / dist], dtype=np.float32)
        return out

    def _evader_policy_action(self, vehicle: Tank, policy_num: int, noise_a: float, noise_b: float) -> np.ndarray:
        if not vehicle.alive:
            return np.zeros(2, dtype=np.float32)

        if policy_num == 3:
            policy_num = int(np.random.choice([0, 1, 2, 4]))

        threat, min_dist = self._nearest_enemy(vehicle, self.red_tanks)
        if threat is None:
            return np.zeros(2, dtype=np.float32)

        gap_vec = None
        open_vec = None
        multi_away_vec = None
        if policy_num == 0:
            linear_cmd = 0.8 + float(np.random.normal(0.0, noise_a))
            angular_cmd = float(np.random.normal(0.0, max(noise_b, 0.15)))
            return np.array([_clip(linear_cmd, -1.0, 1.0), _clip(angular_cmd, -1.0, 1.0)], dtype=np.float32)

        if policy_num == 2:
            centroid = self._team_centroid(self.red_tanks)
            if centroid is None:
                return np.zeros(2, dtype=np.float32)
            flee_vec = np.array([vehicle.x - centroid[0], vehicle.y - centroid[1]], dtype=np.float32)
        elif policy_num == 4:
            gap_vec = self._largest_escape_gap_direction(vehicle, self.red_tanks)
            open_vec = self._open_field_vector(vehicle, self.red_tanks)
            multi_away_vec = self._multi_threat_escape_vector(vehicle, self.red_tanks)
            flee_vec = (
                float(getattr(config.evader, "policy4_gap_weight", 1.9)) * gap_vec
                + float(getattr(config.evader, "policy4_open_weight", 1.35)) * open_vec
                + float(getattr(config.evader, "policy4_multi_weight", 0.75)) * multi_away_vec
            )
        else:
            flee_vec = np.array([vehicle.x - threat.x, vehicle.y - threat.y], dtype=np.float32)

        flee_norm = np.linalg.norm(flee_vec)
        if flee_norm < 1e-6:
            flee_vec = np.array([math.cos(vehicle.heading), math.sin(vehicle.heading)], dtype=np.float32)
        else:
            flee_vec = flee_vec / flee_norm

        boundary_vec = self._boundary_avoid_vector(vehicle)
        sep_vec = self._separation_vector(vehicle, self.blue_tanks)
        wall_inward_vec, wall_tangent_vec, wall_pressure = self._boundary_escape_field(vehicle, threat)
        corner_vec, corner_pressure = self._corner_escape_vector(vehicle, self.red_tanks)
        edge_break_vec, edge_pressure = self._edge_break_vector(vehicle)
        steering = flee_vec + 0.9 * boundary_vec + sep_vec
        if policy_num == 1 and wall_pressure > 1e-6:
            steering = (
                flee_vec
                + float(getattr(config.evader, "wall_inward_weight", 1.6)) * wall_inward_vec
                + float(getattr(config.evader, "wall_follow_weight", 1.4)) * wall_tangent_vec
                + 0.8 * sep_vec
            )
        elif policy_num == 4:
            gap_vec = gap_vec if gap_vec is not None else flee_vec
            open_vec = open_vec if open_vec is not None else flee_vec
            multi_away_vec = multi_away_vec if multi_away_vec is not None else flee_vec
            steering = (
                1.45 * gap_vec
                + 1.1 * open_vec
                + 0.75 * multi_away_vec
                + 0.45 * boundary_vec
                + 0.55 * sep_vec
                + float(getattr(config.evader, "policy4_edge_break_weight", 1.2)) * edge_break_vec * max(edge_pressure, wall_pressure)
                + 0.7 * wall_inward_vec
                + float(getattr(config.evader, "policy4_wall_follow_weight", 0.25)) * wall_tangent_vec
            )
            if corner_pressure > 1e-6:
                steering = (
                    0.85 * gap_vec
                    + 0.65 * open_vec
                    + 0.55 * multi_away_vec
                    + 0.55 * boundary_vec
                    + 0.5 * sep_vec
                    + float(getattr(config.evader, "corner_escape_weight", 2.2)) * corner_vec
                    + 1.3 * wall_inward_vec
                    + 0.7 * edge_break_vec
                )
        steering_norm = np.linalg.norm(steering)
        if steering_norm < 1e-6:
            steering = flee_vec
        else:
            steering = steering / steering_norm

        target_heading = math.atan2(float(steering[1]), float(steering[0]))
        target_heading += np.random.normal(0.0, noise_b)
        angle_error = _wrap_angle(target_heading - vehicle.heading)
        angular_cmd = _clip(angle_error / max(vehicle.max_angular_speed * self.dt, 1e-6), -1.0, 1.0)
        if policy_num == 1:
            zigzag_gain = max(0.0, 1.0 - 1.6 * wall_pressure)
            angular_cmd += zigzag_gain * _clip(
                math.sin(self.step_ * float(config.evader.zigzag_angular_speed) + int(vehicle.uid[-1])),
                -0.5,
                0.5,
            )
        elif policy_num == 4:
            jitter_gain = max(0.0, 1.0 - 1.3 * corner_pressure)
            angular_cmd += 0.2 * _clip(
                jitter_gain * math.sin(0.7 * self.step_ + int(vehicle.uid[-1])),
                -0.35,
                0.35,
            )
        linear_cmd = float(config.evader.flee_speed_scale)
        if min_dist < self.capture_radius * 1.8:
            linear_cmd = 1.0
        elif min_dist > self.capture_progress_radius:
            linear_cmd = 0.6
        if policy_num == 1 and wall_pressure > 0.0:
            linear_cmd = max(linear_cmd, 0.85 + 0.15 * wall_pressure)
        elif policy_num == 4:
            linear_cmd = max(linear_cmd, 0.95 if min_dist < self.capture_progress_radius else 0.82)
            if edge_pressure > 0.0:
                linear_cmd = max(linear_cmd, 0.92 + 0.08 * edge_pressure)
            if corner_pressure > 0.0:
                linear_cmd = max(linear_cmd, 0.95 + 0.05 * corner_pressure)
        linear_cmd += float(np.random.normal(0.0, noise_a))
        return np.array([_clip(linear_cmd, -1.0, 1.0), _clip(angular_cmd, -1.0, 1.0)], dtype=np.float32)

    def heuristic_actions_for_team(self, team: str, noise_a_: float, noise_b_: float) -> dict[str, np.ndarray]:
        actions: dict[str, np.ndarray] = {}
        team_l = str(team).strip().lower()
        if team_l == "red":
            for tank in self.red_tanks:
                actions[tank.uid] = self._heuristic_pursuit_action(tank, noise_a_, noise_b_)
        elif team_l == "blue":
            for tank in self.blue_tanks:
                actions[tank.uid] = self._evader_policy_action(tank, self.policy, noise_a_, noise_b_)
        else:
            raise ValueError(f"Unknown team for heuristic policy: {team}")
        return actions

    def patrol_actions_for_red(self, noise_a_: float, noise_b_: float) -> dict[str, np.ndarray]:
        actions: dict[str, np.ndarray] = {}
        for tank in self.red_tanks:
            actions[tank.uid] = self._patrol_action(tank, noise_a_, noise_b_)
        return actions

    def red_rl_mask(self) -> dict[str, bool]:
        visibility_map = self._get_red_visibility_map()
        return {uid: len(visible_ids) > 0 for uid, visible_ids in visibility_map.items()}

    def blue_policy(self, num: int, noise_a_: float, noise_b_: float) -> dict[str, np.ndarray]:
        actions: dict[str, np.ndarray] = {}
        for tank in self.blue_tanks:
            actions[tank.uid] = self._evader_policy_action(tank, int(num), noise_a_, noise_b_)
        self.last_blue_actions = {uid: self._action_value(action) for uid, action in actions.items()}
        return actions

    def assign_actions(self, actions: dict[str, Action]) -> None:
        all_units = {tank.uid: tank for tank in self.tanks}
        for uid, action in actions.items():
            unit = all_units.get(uid)
            if unit is None:
                continue
            linear_cmd, angular_cmd = self._decode_action(action)
            unit.apply_action(
                float(linear_cmd),
                float(angular_cmd),
                self.dt,
                self.map_width,
                self.map_height,
            )

    def _resolve_captures(self) -> list[CaptureEvent]:
        events: list[CaptureEvent] = []
        for blue in self.blue_tanks:
            if not blue.alive:
                continue
            best_red = None
            best_dist = float("inf")
            for red in self.red_tanks:
                if not red.alive:
                    continue
                dist = self._distance(red, blue)
                if dist < best_dist:
                    best_dist = dist
                    best_red = red
            if best_red is not None and best_dist <= self.capture_radius:
                blue.deactivate()
                events.append(CaptureEvent(best_red.uid, blue.uid, best_dist))
        return events

    def _current_reward(self, capture_events: list[CaptureEvent], terminated: bool, truncated: bool) -> Reward:
        reward = {tank.uid: -self.step_penalty for tank in self.red_tanks}

        for red in self.red_tanks:
            if not red.alive:
                continue

            if red.boundary_hit:
                reward[red.uid] -= self.boundary_penalty

            _, current_dist = self._nearest_enemy(red, self.blue_tanks)
            previous_dist = self.prev_nearest_blue_dist.get(red.uid, current_dist)
            if math.isfinite(current_dist) and math.isfinite(previous_dist):
                progress = _clip((previous_dist - current_dist) / max(self.capture_progress_radius, 1e-6), -1.0, 1.0)
                reward[red.uid] += self.approach_scale * progress

            mate_dists = [
                self._distance(red, mate)
                for mate in self.red_tanks
                if mate.uid != red.uid and mate.alive
            ]
            if mate_dists:
                min_mate_dist = min(mate_dists)
                if min_mate_dist < self.desired_teammate_spacing:
                    ratio = (self.desired_teammate_spacing - min_mate_dist) / max(self.desired_teammate_spacing, 1e-6)
                    reward[red.uid] -= self.teammate_spacing_scale * ratio

        captured_targets = {event.target for event in capture_events}
        for event in capture_events:
            reward[event.attacker] += self.capture_bonus
        if captured_targets:
            for uid in reward:
                reward[uid] += self.team_capture_bonus * len(captured_targets)

        if terminated:
            for uid in reward:
                reward[uid] += self.win_bonus
        elif truncated:
            remaining_blue = sum(1 for tank in self.blue_tanks if tank.alive)
            remain_ratio = remaining_blue / max(len(self.blue_tanks), 1)
            for uid in reward:
                reward[uid] -= self.lose_penalty * remain_ratio

        return reward

    def get_obs(self) -> Observation:
        max_map_dim = max(self.map_width, self.map_height)
        obs: Observation = {}
        blue_sorted = sorted(self.blue_tanks, key=lambda tank: tank.uid)
        red_sorted = sorted(self.red_tanks, key=lambda tank: tank.uid)
        context = self._get_red_perception_context()
        visibility_map = context["visible_map"]
        memory_map = context["memory_map"]
        shared_memory = context["shared_memory"]

        for red in red_sorted:
            patrol_target = self._patrol_target_for(red, advance=False)
            visible_set = set(visibility_map.get(red.uid, []))
            memory_set = set(memory_map.get(red.uid, []))
            if visible_set or (self.memory_for_control and memory_set):
                patrol_dx = 0.0
                patrol_dy = 0.0
            else:
                patrol_dx = _normalize_signed(patrol_target[0] - red.x, max_map_dim)
                patrol_dy = _normalize_signed(patrol_target[1] - red.y, max_map_dim)
            features = [
                _normalize_signed(red.x - self.map_width * 0.5, self.map_width * 0.5),
                _normalize_signed(red.y - self.map_height * 0.5, self.map_height * 0.5),
                math.cos(red.heading),
                math.sin(red.heading),
                _normalize_signed(red.speed, red.max_linear_speed),
                _normalize_signed(red.angular_velocity, red.max_angular_speed),
                _normalize_signed(red.x - red.radius, self.map_width),
                _normalize_signed((self.map_width - red.radius) - red.x, self.map_width),
                _normalize_signed(red.y - red.radius, self.map_height),
                _normalize_signed((self.map_height - red.radius) - red.y, self.map_height),
                patrol_dx,
                patrol_dy,
                _clip(len(visible_set) / max(len(self.blue_tanks), 1), 0.0, 1.0),
            ]

            for mate in red_sorted:
                if mate.uid == red.uid:
                    continue
                dx = mate.x - red.x
                dy = mate.y - red.y
                dist = math.hypot(dx, dy)
                mate_linear_cmd = float(mate.last_linear_cmd) if self.share_teammate_actions and mate.alive else 0.0
                mate_angular_cmd = float(mate.last_angular_cmd) if self.share_teammate_actions and mate.alive else 0.0
                features.extend(
                    [
                        _normalize_signed(dx, max_map_dim),
                        _normalize_signed(dy, max_map_dim),
                        _clip(dist / max_map_dim, 0.0, 1.0),
                        1.0 if mate.alive else 0.0,
                        mate_linear_cmd,
                        mate_angular_cmd,
                    ]
                )

            for blue in blue_sorted:
                visible = blue.uid in visible_set and blue.alive
                if visible:
                    dx = blue.x - red.x
                    dy = blue.y - red.y
                    dist = math.hypot(dx, dy)
                    features.extend(
                        [
                            _normalize_signed(dx, max_map_dim),
                            _normalize_signed(dy, max_map_dim),
                            _clip(dist / max_map_dim, 0.0, 1.0),
                            math.cos(blue.heading),
                            math.sin(blue.heading),
                            1.0,
                        ]
                    )
                elif blue.uid in memory_set and blue.alive:
                    memory = shared_memory.get(blue.uid, {})
                    dx = float(memory.get("x", red.x)) - red.x
                    dy = float(memory.get("y", red.y)) - red.y
                    dist = math.hypot(dx, dy)
                    features.extend(
                        [
                            _normalize_signed(dx, max_map_dim),
                            _normalize_signed(dy, max_map_dim),
                            _clip(dist / max_map_dim, 0.0, 1.0),
                            math.cos(float(memory.get("heading", 0.0))),
                            math.sin(float(memory.get("heading", 0.0))),
                            0.5,
                        ]
                    )
                else:
                    visibility_flag = -1.0 if not blue.alive else 0.0
                    features.extend([0.0, 0.0, 0.0, 0.0, 0.0, visibility_flag])

            obs[red.uid] = np.asarray(features, dtype=np.float32)
        return obs

    @property
    def terminated(self) -> dict[str, bool]:
        terminated = all(not blue.alive for blue in self.blue_tanks)
        return {uid: terminated for uid in self.agents}

    @property
    def truncated(self) -> dict[str, bool]:
        truncated = self.step_ >= self.episode_length
        return {uid: truncated for uid in self.agents}

    def get_info(self) -> Info:
        win = all(not blue.alive for blue in self.blue_tanks)
        lose = self.step_ >= self.episode_length and not win
        context = self._get_red_perception_context()
        direct_visibility_map = context["direct_map"]
        visibility_map = context["visible_map"]
        memory_map = context["memory_map"]
        tracked_map = context["tracked_map"]
        shared_memory = context["shared_memory"]
        red_rl_mask = context["red_rl_mask"]
        red_control_mode = context["red_control_mode"]
        team_visible_blue_ids = sorted({blue_uid for ids in visibility_map.values() for blue_uid in ids})
        team_memory_blue_ids = sorted({blue_uid for ids in memory_map.values() for blue_uid in ids})
        info: Info = {
            "win1": win,
            "win2": False,
            "lose1": False,
            "lose2": lose,
            "win": win,
            "lose": lose,
            "caught_blue": sum(1 for blue in self.blue_tanks if not blue.alive),
            "remaining_blue": sum(1 for blue in self.blue_tanks if blue.alive),
            "capture_events": list(self.capture_events),
            "events": list(self.capture_events),
            "shots": [],
            "communication_enabled": self.share_detection,
            "teammate_action_share_enabled": self.share_teammate_actions,
            "direct_visible_blue_map": direct_visibility_map,
            "visible_blue_map": visibility_map,
            "visible_blue_count": {uid: len(ids) for uid, ids in visibility_map.items()},
            "team_visible_blue_ids": team_visible_blue_ids,
            "shared_memory_blue_map": memory_map,
            "tracked_blue_map": tracked_map,
            "team_memory_blue_ids": team_memory_blue_ids,
            "shared_memory_targets": {
                blue_uid: [
                    float(memory.get("x", 0.0)),
                    float(memory.get("y", 0.0)),
                    float(memory.get("heading", 0.0)),
                    float(memory.get("ttl", 0.0)),
                ]
                for blue_uid, memory in shared_memory.items()
            },
            "red_rl_mask": red_rl_mask,
            "red_control_mode": red_control_mode,
            "red_teammate_action_map": {
                red.uid: {
                    mate.uid: [float(mate.last_linear_cmd), float(mate.last_angular_cmd)]
                    for mate in self.red_tanks
                    if mate.uid != red.uid
                }
                for red in self.red_tanks
            },
            "patrol_targets": {
                red.uid: [float(v) for v in self._patrol_target_for(red, advance=False)]
                for red in self.red_tanks
            },
        }

        for tank in self.tanks:
            info[tank.uid] = float(tank.hp)
            info[tank.uid + "_xy"] = [float(tank.x), float(tank.y)]
            info[tank.uid + "_heading"] = float(tank.heading)
            info[tank.uid + "_speed"] = float(tank.speed)
        return info

    def step(self, actions: dict[str, Action]) -> tuple[Observation, Reward, dict[str, bool], dict[str, bool], Info]:
        self.step_ += 1
        self.capture_events = []
        self.last_red_actions = {uid: self._action_value(action) for uid, action in actions.items()}
        self.prev_nearest_blue_dist = {
            red.uid: self._nearest_enemy(red, self.blue_tanks)[1]
            for red in self.red_tanks
        }

        for tank in self.tanks:
            tank.boundary_hit = False

        blue_actions = self.blue_policy(self.policy, self.noise_a, self.noise_b)
        self.assign_actions(blue_actions)
        self.assign_actions(actions)

        captures = self._resolve_captures()
        self.capture_events = [
            {
                "attacker": event.attacker,
                "target": event.target,
                "distance": float(event.distance),
            }
            for event in captures
        ]
        self._update_shared_target_memory(decay=True)

        terminated = self.terminated
        truncated = self.truncated
        reward = self._current_reward(captures, any(terminated.values()), any(truncated.values()))
        obs = self.get_obs()
        info = self.get_info()

        if self.render_mode:
            self.render()
        return obs, reward, terminated, truncated, info

    def reset(self, policy_num: int = 1, noise_a: float = 0.0, noise_b: float = 0.0) -> tuple[Observation, Info]:
        for team_name in Tank.id_counter:
            Tank.id_counter[team_name] = 0
        self.red_team = Team("Red")
        self.blue_team = Team("Blue")
        self.agents = [tank.uid for tank in self.red_team.tanks]
        self.agents_e = [tank.uid for tank in self.blue_team.tanks]
        self._reset_red_patrol_state()
        self.red_visible_blue_ids = {}
        self.shared_target_memory = {}

        self.step_ = 0
        self.episode_count += 1
        self.policy = int(policy_num)
        self.noise_a = float(noise_a)
        self.noise_b = float(noise_b)
        self.last_red_actions = {}
        self.last_blue_actions = {}
        self.capture_events = []
        self.prev_nearest_blue_dist = {}
        self._update_shared_target_memory(decay=False)
        self._obs_dim = len(next(iter(self.get_obs().values())))

        obs = self.get_obs()
        info = self.get_info()
        if self.render_mode:
            self.render()
        return obs, info

    def action_space(self, agent_id) -> spaces.Space:
        return spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def observation_space(self, agent_id) -> spaces.Space:
        return spaces.Box(low=-1.0, high=1.0, shape=(self._obs_dim,), dtype=np.float32)

    def Normalization(self, obs):
        return {uid: np.asarray(value, dtype=np.float32).copy() for uid, value in obs.items()}

    def init_render(self):
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(7.5, 5.5))
        self.fig.canvas.manager.set_window_title("3v3追逃环境")

    def render(self):
        if self.ax is None:
            return
        self.ax.clear()
        self.ax.set_xlim(0, self.map_width)
        self.ax.set_ylim(0, self.map_height)
        self.ax.set_aspect("equal")
        self.ax.grid(True, alpha=0.2)
        self.ax.set_title(f"3v3追逃 | step {self.step_}/{self.episode_length}")
        context = self._get_red_perception_context()
        visibility_map = context["visible_map"]
        memory_targets = context["shared_memory"]
        visible_blue_any = {
            blue_uid
            for visible_blue_ids in visibility_map.values()
            for blue_uid in visible_blue_ids
        }
        memory_only_ids = {blue_uid for blue_uid in memory_targets if blue_uid not in visible_blue_any}

        for tank in self.red_tanks:
            color = "tab:red" if tank.alive else "mistyrose"
            fov_start = math.degrees(tank.heading - self.visibility_half_rad)
            fov_end = math.degrees(tank.heading + self.visibility_half_rad)
            self.ax.add_patch(
                Wedge(
                    (tank.x, tank.y),
                    self.visibility_range,
                    fov_start,
                    fov_end,
                    color="tab:red",
                    alpha=0.08 if tank.alive else 0.03,
                )
            )
            self.ax.add_patch(plt.Circle((tank.x, tank.y), tank.radius, color=color, alpha=0.8, fill=True))
            self.ax.add_patch(plt.Circle((tank.x, tank.y), self.capture_radius, color="tab:red", alpha=0.12, fill=False))
            self.ax.text(tank.x, tank.y + 2.5, tank.uid, fontsize=8, ha="center")
            if tank.alive and not visibility_map.get(tank.uid):
                patrol_target = self._patrol_target_for(tank, advance=False)
                self.ax.plot(patrol_target[0], patrol_target[1], marker="x", color="darkorange", markersize=8, markeredgewidth=2.0)

        for tank in self.blue_tanks:
            is_visible = tank.uid in visible_blue_any
            color = "tab:blue" if tank.alive else "lightsteelblue"
            alpha = 0.8 if is_visible else 0.25
            if not tank.alive:
                alpha = 0.18
            self.ax.add_patch(plt.Circle((tank.x, tank.y), tank.radius, color=color, alpha=alpha, fill=True))
            self.ax.text(tank.x, tank.y + 2.5, tank.uid, fontsize=8, ha="center")

        for blue_uid in sorted(memory_only_ids):
            memory = memory_targets.get(blue_uid, {})
            mx = float(memory.get("x", 0.0))
            my = float(memory.get("y", 0.0))
            ttl = float(memory.get("ttl", 0.0))
            self.ax.plot(mx, my, marker="x", color="goldenrod", markersize=9, markeredgewidth=2.0)
            self.ax.text(mx, my - 2.8, f"mem {blue_uid} ({ttl:.0f})", fontsize=7, ha="center", color="darkgoldenrod")

        if self.capture_events:
            event_text = " | ".join(
                f"{event['attacker']} 捕获 {event['target']}" for event in self.capture_events
            )
            self.ax.text(2.0, self.map_height - 4.0, event_text, fontsize=10, color="darkred")

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
    
