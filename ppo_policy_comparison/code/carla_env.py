
import bisect
import math
from collections import Counter, deque

import carla
import gymnasium as gym
import networkx as nx
import numpy as np
from gymnasium import spaces

from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.local_planner import RoadOption
from hero import find_hero


ROUTE_SPACING = 2.0
START_CLEARANCE = 10.0
LOOKAHEAD = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0)
LOOKAHEAD_STEP = 2.5
MAX_LANES = 6
GOAL_SPACING = 10.0
JUNCTION_ATTEMPT_M = 10.0
LIGHT_TYPE, STOP_TYPE = "1000001", "206"
CONTROL_VIEW_M = 50.0
LIGHT_WAIT_M = 30.0
STOP_ZONE_M = 6.0
STOP_SPEED_KMH = 1.0
STOP_WAIT_STEPS = 30
GO_KMH = 10.0
GO_WINDOW_STEPS = 50
GO_SLOW_KMH = 5.0
YAW_RATE_MAX = 120.0
ACCEL_MAX = 10.0
APPROACH_DECEL_MPS2 = 2.5
APPROACH_PENALTY = 0.3
CREEP_THROTTLE = 0.25
RED_GRACE_S = 1.0
CONTROL_KINDS = ("red", "yellow", "green", "stop")
TM_PORT = 8000
FRONT_RANGE_M = 40.0
PATH_HALF_WIDTH_M = 2.0
QUEUE_GAP_M = 12.0
START_FREE_M = 8.0
START_REAR_FREE_M = 30.0
SIDE_RANGE_M = 25.0
CLEARANCE_MAX_M = 3.0
CLEARANCE_AHEAD_M = 3.0
CLEARANCE_BEHIND_M = 1.0
SETTLE_TICKS = 5
TARGET_SPEED_COEF = 1.25
TARGET_SLOW_M = 25.0
TARGET_STOP_M = 2.0
TARGET_DECEL = 3.0
FRONT_SLOW_M = 15.0
FRONT_STOP_M = 5.0
LANE_PENALTY = 0.1
OFF_LANE_COST = 0.8
TTC_HORIZON_S = 4.0
TTC_MAX_PENALTY = 1.0
CLOSE_GAP_M = 5.0
CLOSE_GAP_PENALTY = 0.4
STEER_RATE_PENALTY = 0.10
JERK_PENALTY = 0.02
STAND_FAR_M = 10.0
STAND_FAR_SPAN_M = 20.0
STAND_FAR_MAX = 0.6
IMPULSE_REF = 1500.0
TERM_COLLISION_HARD = 50.0
TERM_COLLISION_SOFT = 20.0
TERM_OFF_ROAD = 30.0
TERM_WRONG_ROAD = 25.0
TERM_STUCK = 15.0
GOAL_BASE = 40.0
GOAL_PER_M = 0.1
GOAL_CAP = 100.0
MIN_SPEED_KMH = 10.0
LOW_SPEED_PENALTY = 0.4
LANE_GAP_M = 0.06
MARKING_TYPES = {
    "NONE": 0, "Other": 1, "Broken": 2, "Solid": 3,
    "SolidSolid": 4, "SolidBroken": 5, "BrokenSolid": 6,
    "BrokenBroken": 7, "BottsDots": 8, "Grass": 9, "Curb": 10,
}
VIRTUAL_MARKING = 11
TURN_OPTIONS = (RoadOption.LEFT, RoadOption.RIGHT, RoadOption.STRAIGHT)


# gym environment: drive the hero car along a random route in town10
class CarlaEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        max_steps=3000,
        route_length=600.0,
        min_route_length=120.0,
        max_route_attempts=100,
        fixed_delta_seconds=0.1,
        stuck_timeout_steps=100,
        traffic_vehicles=0,
        pedestrians=0,
        no_rendering=False,
        traffic_rules=True,
        light_red_max_s=20.0,
        stop_signs=True,
        obs_crossability=False,
        obs_accel=False,
        step_penalty=True,
        approach_penalty=True,
        crawl_penalty=True,
        solidsolid_touch_penalty=True,
        creep_throttle=CREEP_THROTTLE,
        progress_reward=1.5,
        lane_heading_penalty=True,
        control_from_route=False,
        follow_route_lanes=False,
        maneuver_to_entry=False,
        obs_in_junction=False,
        stop_bonus=0.0,
        stop_bonus_red_m=15.0,
        light_wait_m=LIGHT_WAIT_M,
        target_speed_reward=False,
        stop_zone_m=STOP_ZONE_M,
        stop_free_m=STOP_ZONE_M + 4.0,
        stop_target_slow_m=TARGET_SLOW_M,
        stop_stand_penalty=False,
        light_target_slow_m=TARGET_SLOW_M,
        light_stand_penalty=False,
        light_stand_m=10.0,
        target_stop_m=TARGET_STOP_M,
        near_stop_bonus=0.0,
        near_stop_m=4.0,
        target_brake_profile=False,
        standstill_penalty=True,
        stop_target_linear=False,
        stop_sign_kmh=STOP_SPEED_KMH,
        go_ramp=0.0,
        rule_violation_penalty=40.0,  # running a red or a stop sign, was 25
        stop_wait_steps=STOP_WAIT_STEPS,
        go_ramp_start_kmh=0.0,
        release_on_green=False,
        go_bonus=0.0,
        overspeed_double=False,
    ):
        super().__init__()
        self.obs_crossability = bool(obs_crossability)
        self.obs_accel = bool(obs_accel)
        self.step_penalty = bool(step_penalty)
        self.approach_penalty = bool(approach_penalty)
        self.crawl_penalty = bool(crawl_penalty)
        self.solidsolid_touch_penalty = bool(solidsolid_touch_penalty)
        self.creep_throttle = float(creep_throttle)
        self.progress_reward = float(progress_reward)
        self.lane_heading_penalty = bool(lane_heading_penalty)
        self.control_from_route = bool(control_from_route)
        self.follow_route_lanes = bool(follow_route_lanes)
        self.maneuver_to_entry = bool(maneuver_to_entry)
        self.obs_in_junction = bool(obs_in_junction)
        self.stop_bonus = float(stop_bonus)
        self.stop_bonus_red_m = float(stop_bonus_red_m)
        self.target_speed_reward = bool(target_speed_reward)
        self.stop_zone_m = float(stop_zone_m)
        self.stop_free_m = float(stop_free_m)
        self.stop_target_slow_m = float(stop_target_slow_m)
        self.stop_stand_penalty = bool(stop_stand_penalty)
        self.light_target_slow_m = float(light_target_slow_m)
        self.light_stand_penalty = bool(light_stand_penalty)
        self.light_stand_m = float(light_stand_m)
        self.target_brake_profile = bool(target_brake_profile)
        self.target_stop_m = float(target_stop_m)
        self.near_stop_bonus = float(near_stop_bonus)
        self.near_stop_m = float(near_stop_m)
        self.standstill_penalty = bool(standstill_penalty)
        self.overspeed_double = bool(overspeed_double)
        self.stop_target_linear = bool(stop_target_linear)
        self.stop_sign_kmh = float(stop_sign_kmh)
        self.go_ramp = float(go_ramp)
        self.rule_violation_penalty = float(rule_violation_penalty)
        self.go_bonus = float(go_bonus)
        self.go_ramp_start_kmh = float(go_ramp_start_kmh)
        self.stop_wait_steps = int(stop_wait_steps)
        self.release_on_green = bool(release_on_green)
        self.light_wait_m = float(light_wait_m)
        if not 0.0 <= self.creep_throttle < 1.0:
            raise ValueError("Need 0 <= creep_throttle < 1")
        self.client = carla.Client("127.0.0.1", 2000)
        self.client.set_timeout(20.0)
        self.world = self.client.get_world()
        self.original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = float(fixed_delta_seconds)
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = max(1, math.ceil(fixed_delta_seconds / 0.01))
        settings.no_rendering_mode = bool(no_rendering)
        self.world.apply_settings(settings)
        self.dt = float(fixed_delta_seconds)
        self.step_scale = self.dt / 0.1

        self.vehicle = find_hero(self.world)
        if self.vehicle is None:
            raise RuntimeError("Vehicle not found")
        bb = self.vehicle.bounding_box
        self._front_len = float(bb.location.x + bb.extent.x)
        self._rear_len = float(bb.extent.x - bb.location.x)
        self._half_width = float(bb.extent.y)

        self.map = self.world.get_map()
        self.spawn_points = self.map.get_spawn_points()
        if not self.spawn_points:
            raise RuntimeError("Map has no spawn points")
        self.goal_candidates = [
            wp for wp in self.map.generate_waypoints(GOAL_SPACING)
            if wp.lane_type == carla.LaneType.Driving
            and wp.lane_id != 0 and not wp.is_junction
        ]
        if not self.goal_candidates:
            raise RuntimeError("Map has no driving-lane goal candidates")

        self.max_steps = int(max_steps)
        self.max_route_length = float(route_length)
        self.min_route_length = float(min_route_length)
        self.max_route_attempts = int(max_route_attempts)
        self.stuck_timeout_steps = int(stuck_timeout_steps)
        if not 0 < self.min_route_length < self.max_route_length:
            raise ValueError("Need 0 < min_route_length < route_length")

        self.planner = GlobalRoutePlanner(self.map, ROUTE_SPACING)
        self.route = []
        self.route_xy = np.empty((0, 2), dtype=np.float64)
        self.route_s_values = np.array([], dtype=np.float64)
        self.route_keys = []
        self.route_segments = []
        self.turn_events = []
        self.route_total = 0.0
        self.route_s = 0.0
        self.route_idx = 0
        self.route_segment_idx = 0
        self.goal_location = None
        self.start_transform = None
        self.steps = 0
        self.stuck_steps = 0
        self.prev_steer = 0.0
        self._maneuver_idx = 0
        self._episode_parts = {}
        self._light_cache = {}
        self._jpath = None
        self._front = None
        self._occupied = []
        self._occupied_cars = []
        self._control = None
        self._latched_control = None
        self._stopped_sign = None
        self._ramp_v = None
        self._prev_red_like = False
        self._go_timer = None
        self._stop_wait = 0
        self._judged_control = None
        self._diag = Counter()
        self._red_info = None
        self.prev_lane_wp = None
        self.collided = False
        self._collision_impulse = 0.0
        self._prev_accel = 0.0
        self.episode_start_frame = 0
        self._lane_events = deque()
        self._sensors = []

        low = ([0.0, 0.0, -1.0, -YAW_RATE_MAX] + [0.0] * 3 + [0.0] + [0.0, 0.0]
               + [0.0] * 4 + [0.0, 0.0] + [0.0, 0.0, -30.0]
               + [-3.0, -90.0] + [0.0, -SIDE_RANGE_M, -30.0] * 3
               + [-1.0, -1.0])
        high = ([200.0, 200.0, 1.0, YAW_RATE_MAX] + [1.0] * 3 + [100.0] + [float(MAX_LANES)] * 2
                + [1.0] * 4 + [100.0, 1.0] + [1.0, FRONT_RANGE_M, 30.0]
                + [3.0, 90.0] + [1.0, SIDE_RANGE_M, 30.0] * 3
                + [CLEARANCE_MAX_M, CLEARANCE_MAX_M])
        if self.obs_accel:
            low.insert(4, -ACCEL_MAX)
            high.insert(4, ACCEL_MAX)
        if self.obs_in_junction:
            at = 16 + (1 if self.obs_accel else 0)
            low.insert(at, 0.0)
            high.insert(at, 1.0)
        code_low = [0.0, 0.0] if self.obs_crossability else [0.0]
        code_high = [1.0, 1.0] if self.obs_crossability else [float(VIRTUAL_MARKING)]
        for distance in LOOKAHEAD:
            for _side in ("left", "right"):
                if distance == 0.0:
                    low.extend([-60.0] + code_low)
                    high.extend([60.0] + code_high)
                else:
                    low.extend([-60.0, -60.0] + code_low)
                    high.extend([60.0, 60.0] + code_high)
        self.observation_space = spaces.Box(
            low=np.asarray(low, dtype=np.float32),
            high=np.asarray(high, dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        for sensor in self.world.get_actors():
            if sensor.type_id not in (
                "sensor.other.collision", "sensor.other.lane_invasion"
            ):
                continue
            if sensor.parent is not None and sensor.parent.id == self.vehicle.id:
                sensor.destroy()

        blueprints = self.world.get_blueprint_library()
        collision = self.world.spawn_actor(
            blueprints.find("sensor.other.collision"),
            carla.Transform(), attach_to=self.vehicle,
        )
        collision.listen(self._on_collision)
        self._sensors.append(collision)

        invasion = self.world.spawn_actor(
            blueprints.find("sensor.other.lane_invasion"),
            carla.Transform(), attach_to=self.vehicle,
        )
        invasion.listen(self._on_lane_invasion)
        self._sensors.append(invasion)

        self.traffic_rules = bool(traffic_rules)
        self.stop_signs = bool(stop_signs)
        if light_red_max_s is not None:
            self._shorten_light_cycles(float(light_red_max_s))
        self._lights = list(self.world.get_actors().filter("traffic.traffic_light"))
        self._sim_ticks = 0
        self._red_since = {}
        self._light_was_red = {l.id: l.get_state() == carla.TrafficLightState.Red
                               for l in self._lights}
        self._light_state = {l.id: l.get_state() for l in self._lights}
        self._light_changed = {}
        self.traffic_vehicles = int(traffic_vehicles)
        self.pedestrians = int(pedestrians)
        self._npcs, self._walkers, self._walker_ctrls = [], [], []
        self._parked = self._parked_vehicles()
        self._obstacle_grid, self._obstacle_outlines = self._roadside_obstacles()
        self._remove_old_traffic()
        self.tm = None
        if self.traffic_vehicles or self.pedestrians:
            self.tm = self.client.get_trafficmanager(TM_PORT)
            self.tm.set_synchronous_mode(True)
            self.tm.set_hybrid_physics_mode(True)
            self.tm.set_hybrid_physics_radius(70.0)
            self.tm.set_global_distance_to_leading_vehicle(20.0)
            self.world.set_pedestrians_cross_factor(0.1)
        self._spawn_traffic()

    @staticmethod
    def _key(wp):
        return (int(wp.road_id), 1 if wp.lane_id > 0 else -1)

    @staticmethod
    def _distance2d(p, q):
        return math.hypot(p.x - q.x, p.y - q.y)

    @staticmethod
    def _marking_code(mark):
        if mark is None:
            return 0
        name = str(mark.type).split(".")[-1]
        return MARKING_TYPES.get(name, 1)

    def _on_collision(self, event):
        if event.frame >= self.episode_start_frame:
            self.collided = True
            imp = event.normal_impulse
            mag = math.sqrt(imp.x ** 2 + imp.y ** 2 + imp.z ** 2)
            self._collision_impulse = max(
                getattr(self, "_collision_impulse", 0.0), mag)

    def _on_lane_invasion(self, event):
        if event.frame >= self.episode_start_frame:
            types = tuple(str(mark.type).split(".")[-1]
                          for mark in event.crossed_lane_markings)
            self._lane_events.append((event.frame, types))

    # picks a random start and goal and plans the route between them
    def _sample_route(self):
        for _ in range(self.max_route_attempts):
            start = self.spawn_points[int(self.np_random.integers(len(self.spawn_points)))]
            if any(self._distance2d(start.location, loc) < START_FREE_M
                   for loc in self._occupied):
                continue
            if any(-START_REAR_FREE_M < x < 0.0 and abs(y) < 2.0
                   for x, y in (self._to_vehicle_xy(start, loc)
                                for loc in self._occupied_cars)):
                continue
            goal_wp = self.goal_candidates[int(self.np_random.integers(len(self.goal_candidates)))]
            target = goal_wp.transform.location
            straight_dist = self._distance2d(start.location, target)
            if not (0.35 * self.min_route_length <= straight_dist <= self.max_route_length):
                continue
            try:
                self.planner._previous_decision = RoadOption.VOID
                self.planner._intersection_end_node = -1
                trace = self.planner.trace_route(start.location, target)
            except (nx.NetworkXException, RuntimeError, KeyError, IndexError, ValueError, TypeError):
                continue
            if len(trace) < 3:
                continue
            wps = [wp for wp, _ in trace]
            opts = [opt for _, opt in trace]
            if any(wp.lane_id == 0 or wp.lane_type != carla.LaneType.Driving
                   for wp in wps):
                continue
            points = np.asarray(
                [[wp.transform.location.x, wp.transform.location.y] for wp in wps],
                dtype=np.float64,
            )
            distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
            if np.any(distances > 25.0):
                continue
            cumulative = np.r_[0.0, np.cumsum(distances)]
            total = float(cumulative[-1])
            if not (self.min_route_length <= total <= self.max_route_length):
                continue
            if self._distance2d(wps[-1].transform.location, target) > 12.0:
                continue

            keys = [self._key(wp) for wp in wps]
            segments = []
            for idx, key in enumerate(keys):
                if not segments or key != segments[-1]["key"]:
                    segments.append({"key": key, "start": idx, "end": idx,
                                     "junction": wps[idx].is_junction})
                else:
                    segments[-1]["end"] = idx
            if not segments or any(s["key"][1] == 0 for s in segments):
                continue
            start_wp = self.map.get_waypoint(
                start.location, project_to_road=False,
                lane_type=carla.LaneType.Driving,
            )
            if start_wp is None or self._key(start_wp) != segments[0]["key"]:
                continue
            first_len = cumulative[segments[0]["end"]] - cumulative[segments[0]["start"]]
            if (start_wp.is_junction or first_len < START_CLEARANCE
                    or any(wp.is_junction for wp, s in zip(wps, cumulative)
                           if s < START_CLEARANCE)):
                continue

            turns = []
            previous = None
            for idx, opt in enumerate(opts):
                if opt in TURN_OPTIONS:
                    if opt != previous:
                        turns.append([idx, idx, opt])
                    else:
                        turns[-1][1] = idx
                    previous = opt
                else:
                    previous = None

            self.start_transform = start
            self.goal_location = wps[-1].transform.location
            self.route = wps
            self.route_xy = points
            self.route_s_values = cumulative
            self.route_keys = keys
            self.route_segments = segments
            self.turn_events = turns
            self.route_total = total
            self.route_s = 0.0
            self.route_idx = 0
            self.route_segment_idx = 0
            return

        raise RuntimeError(
            "No valid route found; increase max_route_attempts or change "
            "min_route_length/route_length."
        )

    def _driving_waypoint(self, location):
        wp = self.map.get_waypoint(
            location, project_to_road=False, lane_type=carla.LaneType.Driving
        )
        if wp is not None:
            return wp
        found = []
        for dx, dy in ((LANE_GAP_M, 0.0), (-LANE_GAP_M, 0.0),
                       (0.0, LANE_GAP_M), (0.0, -LANE_GAP_M)):
            wp = self.map.get_waypoint(
                carla.Location(location.x + dx, location.y + dy, location.z),
                project_to_road=False, lane_type=carla.LaneType.Driving,
            )
            if wp is not None:
                found.append(wp)
        return min(found, key=lambda w: self._distance2d(w.transform.location, location),
                   default=None)

    # checks if the car is still on the route lanes
    def _check_route_status(self, location):
        wp = self._driving_waypoint(location)
        result = dict(
            waypoint=wp, on_route=False, wrong_way=False,
            off_road=(wp is None), wrong_road=False, route_key=None,
        )
        if wp is None:
            return result

        road_id, lane_sign = self._key(wp)
        begin = self.route_segment_idx
        end = min(len(self.route_segments), begin + 3)
        candidates = []
        for idx in range(begin, end):
            seg = self.route_segments[idx]
            if idx == begin + 2:
                skipped = self.route_segments[idx - 1]
                skipped_length = (self.route_s_values[skipped["end"]]
                                  - self.route_s_values[skipped["start"]])
                if skipped_length > 3.0:
                    continue
            candidates.append((idx, seg["key"]))

        exact = [i for i, key in candidates
                 if key == (road_id, lane_sign)]
        junction = [i for i, _ in candidates if self.route_segments[i]["junction"]]
        if exact or (wp.is_junction and junction):
            if exact:
                chosen = exact[0]
            else:
                connector_start = self.route_s_values[self.route_segments[junction[0]]["start"]]
                chosen = junction[0] if self.route_s >= connector_start - 2.0 else begin
            self.route_segment_idx = max(self.route_segment_idx, chosen)
            result["on_route"] = True
            result["route_key"] = self.route_segments[chosen]["key"]
        elif any(key[0] == road_id for _, key in candidates):
            result["wrong_way"] = True
        elif not wp.is_junction:
            result["wrong_road"] = True
        return result

    def _project_progress(self, location, current_key):
        x, y = location.x, location.y
        lo = max(0, self.route_idx - 15)
        hi = min(len(self.route) - 1, self.route_idx + 65)
        best_d2 = float("inf")
        best_s = None
        for i in range(lo, hi):
            if self.route_keys[i] != current_key:
                continue
            ax, ay = self.route_xy[i]
            bx, by = self.route_xy[i + 1]
            dx, dy = bx - ax, by - ay
            length2 = dx * dx + dy * dy
            t = 0.0 if length2 < 1e-9 else float(np.clip(
                ((x - ax) * dx + (y - ay) * dy) / length2, 0.0, 1.0
            ))
            px, py = ax + t * dx, ay + t * dy
            d2 = (x - px) ** 2 + (y - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_s = float(self.route_s_values[i] + t *
                               (self.route_s_values[i + 1] - self.route_s_values[i]))

        if best_s is None:
            for i in range(lo, hi + 1):
                if self.route_keys[i] == current_key:
                    dx, dy = self.route_xy[i, 0] - x, self.route_xy[i, 1] - y
                    d2 = dx * dx + dy * dy
                    if d2 < best_d2:
                        best_d2 = d2
                        best_s = float(self.route_s_values[i])
        return best_s

    # moves the progress index forward along the route
    def _update_progress(self, status, moved_m):
        if not status["on_route"]:
            return 0.0
        candidate = self._project_progress(
            self.vehicle.get_location(), status["route_key"]
        )
        if candidate is None:
            return 0.0
        delta = float(np.clip(candidate - self.route_s,
                              -moved_m - 0.5, moved_m + 0.5))
        previous = self.route_s
        self.route_s = float(np.clip(self.route_s + delta, 0.0, self.route_total))
        self.route_idx = min(
            len(self.route) - 1,
            max(0, bisect.bisect_right(self.route_s_values, self.route_s) - 1),
        )
        return self.route_s - previous

    # next turn on the route (left, right, straight)
    def _next_maneuver(self):
        for start, end, option in self.turn_events:
            if self.route_s_values[end] >= self.route_s:
                j = TURN_OPTIONS.index(option)
                cmd = [0.0, 0.0, 0.0]
                cmd[j] = 1.0
                if self.maneuver_to_entry:
                    k = start
                    while k <= end and not self.route[k].is_junction:
                        k += 1
                    entry_s = self.route_s_values[max(k - 1, 0)] if k <= end else self.route_s_values[start]
                    dist = max(0.0, float(entry_s - self.route_s) - self._front_len)
                else:
                    dist = max(0.0, float(self.route_s_values[start] - self.route_s))
                return cmd, min(dist, 100.0), 1.0
        return [0.0, 0.0, 0.0], 100.0, 0.0

    def _next_on_route(self, wp, choices):
        if self.follow_route_lanes:
            keys = {seg["key"] for seg in
                    self.route_segments[self.route_segment_idx:self.route_segment_idx + 8]}
            on_route = [c for c in choices if self._key(c) in keys]
            if on_route:
                choices = on_route
        return min(choices, key=lambda c: self._yaw_change(wp, c))

    @staticmethod
    def _yaw_change(a, b):
        return abs((b.transform.rotation.yaw - a.transform.rotation.yaw + 180.0)
                   % 360.0 - 180.0)

    # lane points ahead of the car for the observation
    def _lane_ahead(self, lane_wp):
        ahead = {}
        if lane_wp.is_junction:
            if self._jpath:
                i, along, _, _ = self._path_projection(
                    self._jpath, self.vehicle.get_location())
                for distance in LOOKAHEAD:
                    ahead[distance] = self._path_point(
                        self._jpath, i * LOOKAHEAD_STEP + along + distance)
                return ahead
            return self._route_ahead()

        ahead[0.0] = lane_wp
        wp, s, entry, junction_s = lane_wp, 0.0, lane_wp, None
        while s < LOOKAHEAD[-1]:
            choices = wp.next(LOOKAHEAD_STEP)
            if not choices:
                break
            entry = wp
            wp = self._next_on_route(wp, choices)
            s += LOOKAHEAD_STEP
            if wp.is_junction:
                junction_s = s
                break
            if s in LOOKAHEAD:
                ahead[s] = wp
        if junction_s is None:
            self._jpath = None
            return ahead
        self._jpath = self._junction_path(entry)
        fallback = self._route_ahead()
        for distance in LOOKAHEAD:
            if distance >= junction_s:
                if self._jpath:
                    i = int(round((distance - junction_s) / LOOKAHEAD_STEP))
                    ahead[distance] = self._jpath[i] if i < len(self._jpath) else None
                else:
                    ahead[distance] = fallback[distance]
        return ahead

    def _path_projection(self, path, loc):
        pts = [w.transform.location for w in path]
        if len(pts) < 2:
            w = path[0].transform
            r = w.get_right_vector()
            lateral = (loc.x - w.location.x) * r.x + (loc.y - w.location.y) * r.y
            return 0, 0.0, lateral, w.rotation.yaw
        best = None
        for i in range(len(pts) - 1):
            ax, ay, bx, by = pts[i].x, pts[i].y, pts[i + 1].x, pts[i + 1].y
            dx, dy = bx - ax, by - ay
            length2 = dx * dx + dy * dy
            t = 0.0 if length2 < 1e-9 else min(1.0, (
                (loc.x - ax) * dx + (loc.y - ay) * dy) / length2)
            if i > 0 or t > 0.0 or length2 < 1e-9:
                t = max(0.0, t)
            px, py = ax + t * dx, ay + t * dy
            d2 = (loc.x - px) ** 2 + (loc.y - py) ** 2
            if best is None or d2 < best[0]:
                best = (d2, i, t, px, py, dx, dy, length2)
        _, i, t, px, py, dx, dy, length2 = best
        length = math.sqrt(max(length2, 1e-9))
        lateral = ((loc.x - px) * -dy + (loc.y - py) * dx) / length
        y0 = path[i].transform.rotation.yaw
        y1 = path[i + 1].transform.rotation.yaw
        yaw = y0 + t * ((y1 - y0 + 180.0) % 360.0 - 180.0)
        return i, t * LOOKAHEAD_STEP, lateral, yaw

    def _path_point(self, path, s):
        if s < 0.0:
            s = 0.0
        k = int(s // LOOKAHEAD_STEP)
        if k >= len(path):
            return None
        rem = s - k * LOOKAHEAD_STEP
        if rem < 0.05 or k + 1 >= len(path):
            return path[k] if rem < 0.05 else None
        choices = path[k].next(rem)
        if not choices:
            return path[k]
        target = path[k + 1].transform.location
        return min(choices, key=lambda c: self._distance2d(c.transform.location, target))

    def _route_ahead(self):
        ahead = {}
        for distance in LOOKAHEAD:
            i = bisect.bisect_left(self.route_s_values, self.route_s + distance)
            ahead[distance] = self.route[min(i, len(self.route) - 1)]
        return ahead

    def _junction_path(self, entry):
        exit_key = route_connector = None
        for i in range(self.route_segment_idx, len(self.route_segments) - 1):
            if self.route_segments[i]["junction"]:
                exit_key = self.route_segments[i + 1]["key"]
                route_connector = self.route_segments[i]["key"][0]
                route_ahead = {seg["key"] for seg in self.route_segments[i + 1:i + 8]}
                break
        if exit_key is None:
            return None

        def follow(wp, choices):
            on_route = [c for c in choices if self._key(c) in route_ahead]
            return min(on_route or choices, key=lambda c: self._yaw_change(wp, c))
        lanes, left, right = [entry], entry, entry
        for _ in range(MAX_LANES):
            left = left.get_left_lane() if left is not None else None
            right = right.get_right_lane() if right is not None else None
            for other in (left, right):
                if (other is not None and other.lane_type == carla.LaneType.Driving
                        and other.lane_id * entry.lane_id > 0):
                    lanes.append(other)
        for lane in lanes:
            firsts = sorted(lane.next(LOOKAHEAD_STEP),
                            key=lambda f: f.road_id != route_connector)
            for first in firsts:
                if not first.is_junction:
                    continue
                path, wp = [first], first
                while wp.is_junction and len(path) < 60:
                    nxt = wp.next(LOOKAHEAD_STEP)
                    if not nxt:
                        break
                    wp = follow(wp, nxt)
                    path.append(wp)
                if wp.is_junction or self._key(wp) != exit_key:
                    continue
                while len(path) * LOOKAHEAD_STEP < 2 * LOOKAHEAD[-1]:
                    nxt = wp.next(LOOKAHEAD_STEP)
                    if not nxt or not any(self._key(c) in route_ahead for c in nxt):
                        break
                    wp = follow(wp, nxt)
                    path.append(wp)
                return path
        return None

    def _lane_counts(self, wp):
        if wp is None or wp.is_junction:
            return 0, 0
        counts = []
        for step in (lambda w: w.get_left_lane(), lambda w: w.get_right_lane()):
            n, other = 0, step(wp)
            while (other is not None and n < MAX_LANES
                   and other.lane_type == carla.LaneType.Driving
                   and other.lane_id * wp.lane_id > 0):
                n += 1
                other = step(other)
            counts.append(n)
        return counts[0], counts[1]

    @staticmethod
    def _to_vehicle_xy(vehicle_transform, point):
        yaw = math.radians(vehicle_transform.rotation.yaw)
        dx = point.x - vehicle_transform.location.x
        dy = point.y - vehicle_transform.location.y
        return dx * math.cos(yaw) + dy * math.sin(yaw), \
            -dx * math.sin(yaw) + dy * math.cos(yaw)

    # lane marking features on the left and right
    def _line_features(self, vehicle_tf, wp, side):
        if wp is None:
            return [0.0, 0.0, 0.0, 0.0, 0.0]
        if wp.is_junction:
            code = 0 if self.obs_crossability else VIRTUAL_MARKING
        else:
            mark = wp.left_lane_marking if side == "left" else wp.right_lane_marking
            code = self._marking_code(mark)
            if code == 0:
                return [0.0, 0.0, 0.0, 0.0, 0.0]
            if self.obs_crossability:
                code = 1 if self._crossable(wp, side) else 0
        right = wp.transform.get_right_vector()
        scale = (-0.5 if side == "left" else 0.5) * wp.lane_width
        origin = wp.transform.location
        boundary = carla.Location(
            x=origin.x + scale * right.x,
            y=origin.y + scale * right.y,
            z=origin.z + scale * right.z,
        )
        x, y = self._to_vehicle_xy(vehicle_tf, boundary)
        return [float(np.clip(x, -60.0, 60.0)),
                float(np.clip(y, -60.0, 60.0)), float(code), 1.0,
                1.0 if wp.is_junction else 0.0]

    @staticmethod
    def _crossable(wp, side):
        allowed = ((carla.LaneChange.Left, carla.LaneChange.Both) if side == "left"
                   else (carla.LaneChange.Right, carla.LaneChange.Both))
        if wp.lane_change not in allowed:
            return False
        other = wp.get_left_lane() if side == "left" else wp.get_right_lane()
        return (other is not None and other.lane_type == carla.LaneType.Driving
                and other.lane_id * wp.lane_id > 0)

    def _longitudinal_accel(self, tf):
        a = self.vehicle.get_acceleration()
        f = tf.get_forward_vector()
        return float(np.clip(a.x * f.x + a.y * f.y + a.z * f.z, -ACCEL_MAX, ACCEL_MAX))

    # traffic light or stop sign that controls our lane
    def _traffic_control(self, lane_wp):
        if self.control_from_route:
            return self._route_control(lane_wp)
        return self._lane_control(lane_wp)

    def _route_control(self, lane_wp):
        if lane_wp is None:
            return None
        n = len(self.route)
        j = self.route_idx
        if lane_wp.is_junction:
            while (j < n and not self.route[j].is_junction
                   and self.route_s_values[j] - self.route_s < 5.0):
                j += 1
            while j < n and self.route[j].is_junction:
                j += 1
        while (j < n and not self.route[j].is_junction
               and self.route_s_values[j] - self.route_s <= CONTROL_VIEW_M):
            j += 1
        if j >= n or not self.route[j].is_junction or j == 0:
            return None
        entry = j - 1
        ahead = float(self.route_s_values[entry] - self.route_s)
        if ahead <= 0.0 and not lane_wp.is_junction:
            return self._lane_control(lane_wp)
        ctrl = self._lane_control(self.route[entry])
        if ctrl is None:
            return None
        kind, distance, landmark_id, light = ctrl
        return (kind, distance + max(0.0, ahead), landmark_id, light)

    def _lane_control(self, lane_wp):
        if lane_wp is None or lane_wp.is_junction:
            return None
        wp, s, junction_id = lane_wp, 0.0, None
        while s < CONTROL_VIEW_M:
            choices = wp.next(LOOKAHEAD_STEP)
            if not choices:
                return None
            nxt = self._next_on_route(wp, choices)
            if nxt.is_junction:
                junction_id = nxt.get_junction().id
                break
            wp, s = nxt, s + LOOKAHEAD_STEP
        if junction_id is None:
            return None
        search_m = s + LOOKAHEAD_STEP + 5.0
        step = LOOKAHEAD_STEP
        for _ in range(4):
            step /= 2.0
            choices = wp.next(step)
            if not choices:
                break
            nxt = self._next_on_route(wp, choices)
            if not nxt.is_junction:
                wp, s = nxt, s + step
        nearest = None
        for lm in lane_wp.get_landmarks(search_m, False):
            if lm.type not in (LIGHT_TYPE, STOP_TYPE):
                continue
            lm_wp = lm.waypoint
            if lm_wp.is_junction and lm_wp.get_junction().id != junction_id:
                continue
            if nearest is None or lm.distance < nearest.distance:
                nearest = lm
        if nearest is None:
            return None
        distance = s - self._front_len
        if nearest.type == STOP_TYPE:
            return ("stop", distance, nearest.id, None)
        if nearest.id not in self._light_cache:
            self._light_cache[nearest.id] = self.world.get_traffic_light(nearest)
        light = self._light_cache[nearest.id]
        if light is None:
            return None
        kind = {carla.TrafficLightState.Red: "red",
                carla.TrafficLightState.Yellow: "yellow",
                carla.TrafficLightState.Green: "green"}.get(light.get_state())
        return None if kind is None else (kind, distance, nearest.id, light)

    def _control_features(self):
        onehot = [0.0] * len(CONTROL_KINDS)
        if self._control is None:
            return onehot + [100.0, 0.0]
        kind, distance, landmark_id, _ = self._control
        onehot[CONTROL_KINDS.index(kind)] = 1.0
        stopped = float(kind == "stop" and self._stopped_sign == landmark_id)
        return onehot + [min(distance, 100.0), stopped]

    # one simulation tick
    def _tick(self):
        frame = self.world.tick()
        self._sim_ticks += 1
        for light in self._lights:
            red = light.get_state() == carla.TrafficLightState.Red
            if red and not self._light_was_red.get(light.id, False):
                self._red_since[light.id] = self._sim_ticks
            self._light_was_red[light.id] = red
            state = light.get_state()
            if state != self._light_state.get(light.id):
                self._light_changed[light.id] = self._sim_ticks
                self._light_state[light.id] = state
        return frame

    # makes the traffic light cycles shorter
    def _shorten_light_cycles(self, red_max_s):
        yellow, all_red = 2.0, 1.0
        seen = set()
        for light in self.world.get_actors().filter("traffic.traffic_light"):
            group = light.get_group_traffic_lights() or [light]
            key = tuple(sorted(l.id for l in group))
            if key in seen:
                continue
            seen.add(key)
            others = max(1, len(group) - 1)
            green = min(10.0, (red_max_s - all_red) / others - yellow)
            for l in group:
                l.set_green_time(green)
                l.set_yellow_time(yellow)
                l.set_red_time(all_red)

    def _roadside_obstacles(self):
        names = ("Car", "Truck", "Bus", "Motorcycle", "Bicycle", "Vehicles",
                 "Poles", "TrafficSigns", "TrafficLight")
        labels = [getattr(carla.CityObjectLabel, n) for n in names
                  if hasattr(carla.CityObjectLabel, n)]
        seen, outlines, grid = set(), [], {}
        for label in labels:
            for obj in self.world.get_environment_objects(label):
                if obj.id in seen:
                    continue
                seen.add(obj.id)
                bb = obj.bounding_box
                c, e = bb.location, bb.extent
                wp = self.map.get_waypoint(c, project_to_road=True,
                                           lane_type=carla.LaneType.Driving)
                if wp is None:
                    continue
                road = wp.transform.location
                if c.z - e.z > road.z + 1.5:
                    continue
                if self._distance2d(c, road) > wp.lane_width / 2 + max(e.x, e.y) + 1.5:
                    continue
                yaw = math.radians(bb.rotation.yaw)
                fx, fy = math.cos(yaw), math.sin(yaw)
                pts = []
                for u, v in ((1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1)):
                    lx, ly = u * e.x, v * e.y
                    pts.append((c.x + lx * fx - ly * fy, c.y + lx * fy + ly * fx))
                grid.setdefault((int(c.x // 10), int(c.y // 10)), []).append(len(outlines))
                outlines.append(np.asarray(pts, dtype=np.float64))
        return grid, outlines

    def _side_clearance(self, vehicle_tf):
        loc = vehicle_tf.location
        cx, cy = int(loc.x // 10), int(loc.y // 10)
        idx = [i for gx in (cx - 1, cx, cx + 1) for gy in (cy - 1, cy, cy + 1)
               for i in self._obstacle_grid.get((gx, gy), ())]
        if not idx:
            return [CLEARANCE_MAX_M, CLEARANCE_MAX_M]
        pts = np.concatenate([self._obstacle_outlines[i] for i in idx])
        yaw = math.radians(vehicle_tf.rotation.yaw)
        dx, dy = pts[:, 0] - loc.x, pts[:, 1] - loc.y
        x = dx * math.cos(yaw) + dy * math.sin(yaw)
        y = -dx * math.sin(yaw) + dy * math.cos(yaw)
        beside = (x >= -self._rear_len - CLEARANCE_BEHIND_M) & (
            x <= self._front_len + CLEARANCE_AHEAD_M)
        out = []
        for side in (y < 0.0, y >= 0.0):
            sel = np.abs(y[beside & side])
            gap = float(sel.min()) - self._half_width if sel.size else CLEARANCE_MAX_M
            out.append(float(np.clip(gap, -1.0, CLEARANCE_MAX_M)))
        return out

    def _parked_vehicles(self):
        labels = [getattr(carla.CityObjectLabel, name) for name in
                  ("Car", "Truck", "Bus", "Motorcycle", "Bicycle", "Vehicles")
                  if hasattr(carla.CityObjectLabel, name)]
        locations = []
        for label in labels:
            for obj in self.world.get_environment_objects(label):
                locations.append(obj.bounding_box.location)
        return locations

    def _remove_old_traffic(self):
        for actor in self.world.get_actors():
            if actor.type_id.startswith("controller.ai.walker"):
                actor.stop()
                actor.destroy()
            elif actor.type_id.startswith("walker.pedestrian"):
                actor.destroy()
            elif (actor.type_id.startswith("vehicle.")
                  and actor.attributes.get("role_name") == "npc"):
                actor.destroy()
        self._tick()

    # spawns the npc cars and pedestrians
    def _spawn_traffic(self):
        hero = self.vehicle.get_location()
        library = self.world.get_blueprint_library()
        self._npcs = [a for a in self._npcs if a.is_alive]
        need = self.traffic_vehicles - len(self._npcs)
        if need > 0:
            cars = [bp for bp in library.filter("vehicle.*")
                    if bp.has_attribute("number_of_wheels")
                    and int(bp.get_attribute("number_of_wheels")) == 4]
            points = [p for p in self.spawn_points
                      if self._distance2d(p.location, hero) > 15.0]
            for i in self.np_random.permutation(len(points)):
                if need <= 0:
                    break
                bp = cars[int(self.np_random.integers(len(cars)))]
                bp.set_attribute("role_name", "npc")
                npc = self.world.try_spawn_actor(bp, points[int(i)])
                if npc is not None:
                    npc.set_autopilot(True, self.tm.get_port())
                    self._npcs.append(npc)
                    need -= 1

        alive = [(w, c) for w, c in zip(self._walkers, self._walker_ctrls)
                 if w.is_alive and c.is_alive]
        self._walkers = [w for w, _ in alive]
        self._walker_ctrls = [c for _, c in alive]
        need = self.pedestrians - len(self._walkers)
        if need > 0:
            people = library.filter("walker.pedestrian.*")
            ctrl_bp = library.find("controller.ai.walker")
            new_ctrls = []
            for _ in range(need * 3):
                if need <= 0:
                    break
                loc = self.world.get_random_location_from_navigation()
                if loc is None or self._distance2d(loc, hero) < 15.0:
                    continue
                bp = people[int(self.np_random.integers(len(people)))]
                if bp.has_attribute("is_invincible"):
                    bp.set_attribute("is_invincible", "false")
                walker = self.world.try_spawn_actor(bp, carla.Transform(loc))
                if walker is None:
                    continue
                ctrl = self.world.spawn_actor(ctrl_bp, carla.Transform(), walker)
                self._walkers.append(walker)
                self._walker_ctrls.append(ctrl)
                new_ctrls.append(ctrl)
                need -= 1
            self._tick()
            for ctrl in new_ctrls:
                ctrl.start()
                ctrl.go_to_location(self.world.get_random_location_from_navigation())
                ctrl.set_max_speed(1.4)

    # car or pedestrian in front of us on our path
    def _front_features(self, vehicle_tf, ahead):
        self._front = None
        path = [(0.0, 0.0)] + [
            self._to_vehicle_xy(vehicle_tf, wp.transform.location)
            for _, wp in sorted(ahead.items()) if wp is not None]
        ego_v = self.vehicle.get_velocity()
        objects = [(a, True, False) for a in self._npcs if a.is_alive]
        objects += [(a, True, True) for a in self._walkers if a.is_alive]
        objects += [(loc, False, False) for loc in self._parked]
        best = None
        for obj, moving, walker in objects:
            loc = obj.get_location() if moving else obj
            x, y = self._to_vehicle_xy(vehicle_tf, loc)
            dist = math.hypot(x, y)
            if x <= 0.0 or dist > FRONT_RANGE_M or (best and dist >= best[0]):
                continue
            if self._distance_to_path(path, x, y) > PATH_HALF_WIDTH_M:
                continue
            if walker and self.map.get_waypoint(
                    loc, project_to_road=False, lane_type=carla.LaneType.Driving) is None:
                continue
            v = obj.get_velocity() if moving else carla.Vector3D()
            closing = ((ego_v.x - v.x) * (loc.x - vehicle_tf.location.x)
                       + (ego_v.y - v.y) * (loc.y - vehicle_tf.location.y)) / max(dist, 0.1)
            best = (dist, closing, moving, math.hypot(v.x, v.y))
        self._front = best
        if best is None:
            return [0.0, FRONT_RANGE_M, 0.0]
        return [1.0, best[0], float(np.clip(best[1], -30.0, 30.0))]

    @staticmethod
    def _distance_to_path(path, x, y):
        if len(path) < 2:
            return abs(y)
        best = float("inf")
        for (ax, ay), (bx, by) in zip(path[:-1], path[1:]):
            dx, dy = bx - ax, by - ay
            length2 = dx * dx + dy * dy
            t = 0.0 if length2 < 1e-9 else min(1.0, max(0.0, ((x - ax) * dx + (y - ay) * dy) / length2))
            best = min(best, math.hypot(x - ax - t * dx, y - ay - t * dy))
        return best

    def _lane_offset(self, vehicle_tf, lane_wp):
        if lane_wp is None or lane_wp.is_junction:
            return 0.0, 0.0
        c = lane_wp.transform.location
        r = lane_wp.transform.get_right_vector()
        offset = ((vehicle_tf.location.x - c.x) * r.x
                  + (vehicle_tf.location.y - c.y) * r.y)
        heading = ((vehicle_tf.rotation.yaw - lane_wp.transform.rotation.yaw + 180.0)
                   % 360.0 - 180.0)
        return float(np.clip(offset, -3.0, 3.0)), float(np.clip(heading, -90.0, 90.0))

    def _lane_cost(self, lane_wp):
        if lane_wp is None:
            return OFF_LANE_COST
        tf = self.vehicle.get_transform()
        if lane_wp is not None and lane_wp.is_junction:
            offset, heading = self._path_offset(tf)
        else:
            offset, heading = self._lane_offset(tf, lane_wp)
        if not self.lane_heading_penalty:
            return LANE_PENALTY * abs(offset)
        return LANE_PENALTY * (abs(offset) + abs(math.radians(heading)))

    def _path_offset(self, vehicle_tf):
        ref = self._jpath or self.route[max(0, self.route_idx - 5):self.route_idx + 15]
        if not ref:
            return 0.0, 0.0
        _, _, lateral, yaw = self._path_projection(ref, vehicle_tf.location)
        offset = float(np.clip(lateral, -3.0, 3.0))
        heading = float(np.clip((vehicle_tf.rotation.yaw - yaw + 180.0) % 360.0 - 180.0,
                                -90.0, 90.0))
        return offset, heading

    def _offset_obs(self, vehicle_tf, lane_wp):
        if lane_wp is not None and lane_wp.is_junction:
            return self._path_offset(vehicle_tf)
        return self._lane_offset(vehicle_tf, lane_wp)

    # cars on the left and right lanes
    def _side_features(self, vehicle_tf, lane_wp):
        empty = [0.0, 0.0, 0.0]
        if lane_wp is None or lane_wp.is_junction:
            return empty * 3

        def neighbour(wp):
            if (wp is not None and wp.lane_type == carla.LaneType.Driving
                    and wp.lane_id * lane_wp.lane_id > 0):
                return wp.lane_id
            return None

        lanes = {"left": neighbour(lane_wp.get_left_lane()),
                 "right": neighbour(lane_wp.get_right_lane()),
                 "rear": lane_wp.lane_id}
        yaw = math.radians(vehicle_tf.rotation.yaw)
        fx, fy = math.cos(yaw), math.sin(yaw)
        ego_v = self.vehicle.get_velocity()
        ego_fwd = ego_v.x * fx + ego_v.y * fy
        best = {}
        objects = [(a, True) for a in self._npcs if a.is_alive]
        objects += [(loc, False) for loc in self._parked]
        for obj, moving in objects:
            loc = obj.get_location() if moving else obj
            x, y = self._to_vehicle_xy(vehicle_tf, loc)
            if abs(x) > SIDE_RANGE_M or abs(y) > 8.0:
                continue
            wp = self.map.get_waypoint(loc, project_to_road=False,
                                       lane_type=carla.LaneType.Driving)
            if wp is None or wp.road_id != lane_wp.road_id:
                continue
            for slot, lane_id in lanes.items():
                if lane_id is None or wp.lane_id != lane_id:
                    continue
                if slot == "rear" and x >= 0.0:
                    continue
                if slot not in best or abs(x) < abs(best[slot][0]):
                    v = obj.get_velocity() if moving else carla.Vector3D()
                    best[slot] = (x, (v.x * fx + v.y * fy) - ego_fwd)
        features = []
        for slot in ("left", "right", "rear"):
            if slot in best:
                x, rel = best[slot]
                features += [1.0, float(x), float(np.clip(rel, -30.0, 30.0))]
            else:
                features += empty
        return features

    def _speed_and_limit(self):
        v = self.vehicle.get_velocity()
        speed = 3.6 * math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
        raw_limit = float(self.vehicle.get_speed_limit())
        valid = math.isfinite(raw_limit) and 1.0 <= raw_limit <= 200.0
        return speed, (raw_limit if valid else 0.0), valid

    def _perceive_ahead(self, wp):
        tf = self.vehicle.get_transform()
        ahead = self._lane_ahead(wp) if wp is not None else {}
        return tf, ahead, self._front_features(tf, ahead)

    # builds the 79 number observation
    def _get_state(self, status, perceived=None):
        tf, ahead, front = perceived or self._perceive_ahead(status["waypoint"])
        speed, limit, _ = self._speed_and_limit()
        cmd, maneuver_dist, _ = self._next_maneuver()
        line_wp = status["waypoint"]
        if line_wp is None:
            all_lines = [[0.0] * 5 for _ in range(2 * len(LOOKAHEAD))]
        else:
            all_lines = []
            for distance in LOOKAHEAD:
                ahead_wp = ahead.get(distance)
                for side in ("left", "right"):
                    all_lines.append(self._line_features(tf, ahead_wp, side))

        lanes_left, lanes_right = self._lane_counts(line_wp)
        lines = []
        for i, (x, y, code, _valid, junction) in enumerate(all_lines):
            tail = [code, junction] if self.obs_crossability else [code]
            lines += ([y] if i < 2 else [x, y]) + tail
        values = (
            [speed, limit, self.prev_steer, float(self.vehicle.get_angular_velocity().z)]
            + ([self._longitudinal_accel(tf)] if self.obs_accel else [])
            + cmd + [maneuver_dist]
            + [float(lanes_left), float(lanes_right)]
            + self._control_features()
            + ([1.0 if (line_wp is not None and line_wp.is_junction) else 0.0]
               if self.obs_in_junction else [])
            + front
            + list(self._offset_obs(tf, status["waypoint"]))
            + self._side_features(tf, status["waypoint"])
            + self._side_clearance(tf)
            + lines
        )
        obs = np.asarray(values, dtype=np.float32)
        return np.clip(obs, self.observation_space.low,
                       self.observation_space.high).astype(np.float32)

    @staticmethod
    # lane change over a solid line is not allowed
    def _is_forbidden_lane_change(before, after):
        if before is None or after is None:
            return False
        if before.is_junction or after.is_junction:
            return False
        if before.road_id != after.road_id or before.lane_id == after.lane_id:
            return False
        if (before.lane_id > 0) != (after.lane_id > 0):
            return False
        a = before.transform.location
        b = after.transform.location
        right = before.transform.get_right_vector()
        side_dot = (b.x - a.x) * right.x + (b.y - a.y) * right.y
        lane_change = before.lane_change
        permitted = (
            lane_change in (carla.LaneChange.Right, carla.LaneChange.Both)
            if side_dot >= 0 else
            lane_change in (carla.LaneChange.Left, carla.LaneChange.Both)
        )
        return not permitted or abs(after.lane_id - before.lane_id) > 1

    def _consume_forbidden_invasions(self, before, after):
        forbidden = []
        while self._lane_events:
            frame, marking_types = self._lane_events.popleft()
            if frame < self.episode_start_frame:
                continue
            if before is None or after is None:
                continue
            if before.is_junction or after.is_junction:
                continue
            if before.road_id != after.road_id:
                continue
            forbidden += [t for t in marking_types if t in ("Solid", "SolidSolid")]
        return forbidden

    # new episode: new route, new traffic, car at the start
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
        self._spawn_traffic()
        self._occupied = [a.get_location() for a in self._npcs + self._walkers
                          if a.is_alive]
        self._occupied_cars = [a.get_location() for a in self._npcs if a.is_alive]
        for _ in range(20):
            self._sample_route()
            self.vehicle.set_simulate_physics(False)
            self.vehicle.set_transform(self.start_transform)
            self.vehicle.set_target_velocity(carla.Vector3D())
            self.vehicle.set_target_angular_velocity(carla.Vector3D())
            self.vehicle.set_simulate_physics(True)
            for _ in range(SETTLE_TICKS):
                frame = self._tick()
            status = self._check_route_status(self.vehicle.get_location())
            if status["on_route"]:
                break
        else:
            wp = status["waypoint"]
            raise RuntimeError(
                "Reset placed vehicle outside the planned start lane: vehicle "
                f"{None if wp is None else self._key(wp)}, route starts "
                f"{[s['key'] for s in self.route_segments[:3]]}"
            )

        self.steps = 0
        self.stuck_steps = 0
        self.prev_steer = 0.0
        self._maneuver_idx = 0
        self._episode_parts = {}
        self._diag = Counter()
        self._was_stopped = True
        self._stop_rewarded = set()
        self._red_info = None
        self._ramp_v = None
        self._prev_red_like = False
        self._go_timer = None
        self.episode_start_frame = frame + 1
        self.collided = False
        self._collision_impulse = 0.0
        self._prev_accel = 0.0
        self._lane_events.clear()
        self.prev_lane_wp = status["waypoint"]
        self._latched_control = None
        self._stopped_sign = None
        self._stop_wait = 0
        self._judged_control = None
        self._jpath = None
        self._control = self._traffic_control(status["waypoint"])
        obs = self._get_state(status)
        return obs, {}

    # all reward terms are computed here
    def _reward_parts(self, *, speed, speed_limit, speed_limit_valid, progress_m,
                      rule_ctrl, waiting_ok, wp, illegal_crossing, approach_cost,
                      stop_reward, speed_reward, control_violation, stuck,
                      off_road, status, reached_goal, steer, prev_steer, accel,
                      prev_accel):
        parts = {
            "illegal_crossing": (-5.0 * self.step_scale
                                 if illegal_crossing else 0.0),
            "lane": -self._lane_cost(wp) * self.step_scale,
        }
        if self.target_speed_reward:
            v_max = (speed_limit if speed_limit_valid else 30.0) / 3.6
            v_route = progress_m / self.dt
            v_target = v_max
            stand_near = False
            red_like = False
            sign_stopped_now = False
            if self.traffic_rules and rule_ctrl is not None:
                kind, distance, landmark_id, _ = rule_ctrl
                v = speed / 3.6
                can_stop = distance > v * v / (2.0 * TARGET_DECEL) + self.target_stop_m
                sign_ahead = kind == "stop" and self._stopped_sign != landmark_id
                red_like = kind == "red" or (kind == "yellow" and can_stop)
                sign_stopped_now = (kind == "stop" and self._stopped_sign == landmark_id
                                    and self._stop_wait == 1)
                if red_like or sign_ahead:
                    slow_m = self.stop_target_slow_m if kind == "stop" else self.light_target_slow_m
                    frac = float(np.clip((distance - self.target_stop_m) / (slow_m - self.target_stop_m), 0.0, 1.0))
                    if kind == "stop" and self.stop_target_linear:
                        v_floor = self.stop_sign_kmh / 3.6
                        v_target = v_floor + (v_max - v_floor) * frac
                    else:
                        v_target = v_max * (math.sqrt(frac) if self.target_brake_profile else frac)
                queued = (self._front is not None and self._front[2]
                          and self._front[0] <= QUEUE_GAP_M)
                stand_near = (self.near_stop_bonus > 0.0 and (red_like or sign_ahead)
                              and speed < STOP_SPEED_KMH and 0.0 < distance <= self.near_stop_m)
                if speed < STOP_SPEED_KMH and not queued:
                    if kind in ("red", "yellow", "stop") and distance > STAND_FAR_M:
                        parts["stand_far"] = (-STAND_FAR_MAX
                                              * min((distance - STAND_FAR_M) / STAND_FAR_SPAN_M, 1.0)
                                              * self.step_scale)
            light_cleared = self._prev_red_like and not red_like
            if self.release_on_green:
                light_cleared = light_cleared and rule_ctrl is not None and rule_ctrl[0] == "green"
            released = sign_stopped_now or light_cleared
            if self.go_bonus > 0.0:
                parts["go_bonus"] = 0.0
                if released and (sign_stopped_now or speed < GO_SLOW_KMH):
                    self._go_timer = 0
                elif self._go_timer is not None:
                    self._go_timer += 1
                    if speed >= GO_KMH:
                        parts["go_bonus"] = self.go_bonus
                        self._diag["go_bonus"] += 1
                        self._go_timer = None
                    elif red_like or self._go_timer > GO_WINDOW_STEPS:
                        self._go_timer = None
            if self.go_ramp > 0.0:
                if released:
                    self._ramp_v = max(v_route, self.go_ramp_start_kmh / 3.6)
                elif self._ramp_v is not None:
                    self._ramp_v += self.go_ramp * self.dt
                if red_like or (self._ramp_v is not None and self._ramp_v >= v_max):
                    self._ramp_v = None
                if self._ramp_v is not None:
                    v_target = min(v_target, self._ramp_v)
            self._prev_red_like = red_like
            front = self._front
            if front is not None:
                frac = (front[0] - FRONT_STOP_M) / (FRONT_SLOW_M - FRONT_STOP_M)
                v_target = min(v_target, v_max * float(np.clip(frac, 0.0, 1.0)))
            gap = v_route - v_target
            gap_w = 2.0 if (self.overspeed_double and gap > 0.0) else 1.0
            term = 1.0 - gap_w * abs(gap) / v_max
            if (self.standstill_penalty and v_target >= v_max - 1e-6
                    and speed < STOP_SPEED_KMH and not waiting_ok):
                term = 1.0 - 2.0 * abs(v_route - v_target) / v_max
                self._diag["standstill_steps"] += 1
            if stand_near:
                term += self.near_stop_bonus
            parts["target_speed"] = TARGET_SPEED_COEF * term * self.step_scale
        else:
            parts["progress"] = self.progress_reward * progress_m
            parts["speed"] = speed_reward
        front = self._front
        if front is not None and front[1] > 0.0:
            ttc = front[0] / max(front[1], 0.1)
            if ttc < TTC_HORIZON_S:
                parts["ttc"] = (-TTC_MAX_PENALTY
                                * (1.0 - ttc / TTC_HORIZON_S) * self.step_scale)
            if front[2] and front[0] < CLOSE_GAP_M:
                parts["close_gap"] = -CLOSE_GAP_PENALTY * self.step_scale

        parts["comfort"] = (-STEER_RATE_PENALTY * abs(steer - prev_steer)
                            - JERK_PENALTY * min(abs(accel - prev_accel), 5.0)) * self.step_scale
        self._prev_accel = accel

        if self.step_penalty:
            parts["step"] = -0.04 * self.step_scale
        if self.approach_penalty:
            parts["approach"] = -approach_cost
        if self.stop_bonus > 0.0:
            parts["stop_bonus"] = stop_reward

        if self.collided:
            reason = "collision"
        elif off_road:
            reason = "off_road"
        elif status["wrong_road"]:
            reason = "wrong_road"
        elif status["wrong_way"]:
            reason = "wrong_way"
        elif control_violation:
            reason = control_violation
        elif stuck:
            reason = "stuck"
        elif reached_goal:
            reason = "goal"
        else:
            reason = None
        if reason in ("collision", "off_road", "wrong_road", "wrong_way",
                      "red_light", "stop_sign", "stuck"):
            if reason == "collision":
                imp = getattr(self, "_collision_impulse", 0.0) or 0.0
                frac = min(imp / IMPULSE_REF, 1.0)
                parts["terminal"] = -(TERM_COLLISION_SOFT
                                     + (TERM_COLLISION_HARD - TERM_COLLISION_SOFT) * frac)
            elif reason in ("off_road", "wrong_way"):
                parts["terminal"] = -TERM_OFF_ROAD
            elif reason == "wrong_road":
                parts["terminal"] = -TERM_WRONG_ROAD
            elif reason in ("red_light", "stop_sign"):
                parts["terminal"] = -self.rule_violation_penalty
            elif reason == "stuck":
                parts["terminal"] = -TERM_STUCK
        elif reason == "goal":
            parts["terminal"] = min(GOAL_CAP, GOAL_BASE + GOAL_PER_M * self.route_total)
        reward = sum(parts.values())
        return parts, reward, reason

    # apply steer and pedal, tick, then check how the episode ends
    def step(self, action):
        steer = float(np.clip(action[0], -1.0, 1.0))
        longitudinal = float(np.clip(action[1], -1.0, 1.0))
        prev_steer = self.prev_steer
        prev_accel = self._prev_accel
        creep = self.creep_throttle
        zero_at = -creep / (1.0 - creep)
        throttle = float(np.clip(creep + (1.0 - creep) * longitudinal, 0.0, 1.0))
        brake = float(np.clip((zero_at - longitudinal) / (1.0 + zero_at), 0.0, 1.0))

        before_location = self.vehicle.get_location()
        before_wp = self.prev_lane_wp
        self.vehicle.apply_control(carla.VehicleControl(
            steer=steer, throttle=throttle, brake=brake
        ))
        self._tick()
        self.steps += 1
        self.prev_steer = steer

        location = self.vehicle.get_location()
        moved_m = self._distance2d(before_location, location)
        status = self._check_route_status(location)
        wp = status["waypoint"]
        progress_m = self._update_progress(status, moved_m)
        speed, speed_limit, speed_limit_valid = self._speed_and_limit()

        control = self._control = self._traffic_control(wp)
        rule_ctrl = control
        if rule_ctrl is not None and rule_ctrl[0] == "stop" and not self.stop_signs:
            rule_ctrl = None
        perceived = self._perceive_ahead(wp)
        accel = self._longitudinal_accel(perceived[0])
        waiting_ok = False
        if control is not None:
            if control[0] != "red":
                self._red_info = None
            elif self._red_info is None or self._red_info[0] != control[2]:
                self._red_info = (control[2], self.steps, control[1])
        if rule_ctrl is not None and self.traffic_rules:
            kind, distance, landmark_id, _ = rule_ctrl
            if wp is None or not wp.is_junction:
                self._latched_control = rule_ctrl
            if kind in ("red", "yellow") and distance <= CONTROL_VIEW_M:
                waiting_ok = True
            elif kind == "stop" and distance <= CONTROL_VIEW_M:
                if (self._stopped_sign != landmark_id and distance <= self.stop_zone_m
                        and speed < self.stop_sign_kmh):
                    self._stopped_sign, self._stop_wait = landmark_id, 0
                if self._stopped_sign == landmark_id:
                    self._stop_wait += 1
                waiting_ok = (self._stopped_sign != landmark_id
                              or self._stop_wait <= self.stop_wait_steps)

        entering_junction = (wp is not None and wp.is_junction
                             and before_wp is not None and not before_wp.is_junction)
        control_violation = None
        red_info = None
        judged = None
        if not self.traffic_rules:
            pass
        elif (rule_ctrl is not None and rule_ctrl[1] <= 0.0
                and self._judged_control != rule_ctrl[2]):
            judged = rule_ctrl
        elif (entering_junction and self._latched_control is not None
                and self._judged_control != self._latched_control[2]):
            judged = self._latched_control
        if judged is not None:
            kind, _, landmark_id, light = judged
            self._judged_control = landmark_id
            if kind == "stop":
                if self._stopped_sign != landmark_id:
                    control_violation = "stop_sign"
            elif light is not None and light.get_state() == carla.TrafficLightState.Red:
                since = self._red_since.get(light.id)
                red_for = math.inf if since is None else (self._sim_ticks - since) * self.dt
                if red_for > RED_GRACE_S:
                    control_violation = "red_light"
            red_info, self._red_info = self._red_info, None
        if entering_junction:
            self._latched_control = None
            self._stopped_sign, self._stop_wait = None, 0
            self._judged_control = None

        approach_cost = 0.0
        if (self.approach_penalty and self.traffic_rules
                and rule_ctrl is not None and rule_ctrl[0] == "red"
                and rule_ctrl[1] > 0.0):
            allowed = math.sqrt(2.0 * APPROACH_DECEL_MPS2 * rule_ctrl[1])
            excess = max(0.0, speed / 3.6 - allowed)
            approach_cost = APPROACH_PENALTY * excess * self.step_scale

        front = self._front
        if front is not None and front[2] and front[0] <= QUEUE_GAP_M:
            waiting_ok = True

        stopped = speed < STOP_SPEED_KMH
        if (stopped and not self._was_stopped and control is not None
                and control[0] in ("red", "yellow") and control[1] <= CONTROL_VIEW_M):
            self._diag["red_stops"] += 1
            self._diag["red_stop_dist_sum"] += float(control[1])
            if wp is not None and wp.is_junction:
                self._diag["red_stops_in_junction"] += 1
        self._was_stopped = stopped

        stop_reward = 0.0
        if self.stop_bonus > 0.0 and self.traffic_rules and rule_ctrl is not None:
            kind, distance, landmark_id, _ = rule_ctrl
            if landmark_id not in self._stop_rewarded:
                red_stop = (kind == "red" and stopped and 0.0 < distance <= self.stop_bonus_red_m
                            and not (wp is not None and wp.is_junction))
                sign_stop = kind == "stop" and self._stopped_sign == landmark_id
                if red_stop or sign_stop:
                    self._stop_rewarded.add(landmark_id)
                    stop_reward = self.stop_bonus
                    self._diag["stop_bonus_red" if red_stop else "stop_bonus_sign"] += 1

        if speed < 2.0 and not waiting_ok:
            self.stuck_steps += 1
        else:
            self.stuck_steps = 0
        stuck = self.stuck_steps >= self.stuck_timeout_steps

        off_road = status["off_road"]

        speed_reward = 0.0
        if speed_limit_valid:
            ratio = speed / speed_limit
            speed_reward -= 4.0 * min(max(0.0, ratio - 1.0), 5.0)
        if self.crawl_penalty and speed < MIN_SPEED_KMH and not waiting_ok:
            speed_reward -= LOW_SPEED_PENALTY * (MIN_SPEED_KMH - speed) / MIN_SPEED_KMH
        speed_reward *= self.step_scale

        illegal_by_map = self._is_forbidden_lane_change(before_wp, wp)
        sensor_marks = self._consume_forbidden_invasions(before_wp, wp)
        illegal_by_sensor = bool(sensor_marks)
        illegal_crossing = illegal_by_map or (
            self.solidsolid_touch_penalty and "SolidSolid" in sensor_marks)
        if illegal_by_map or illegal_by_sensor:
            diag = self._diag
            diag["illegal_steps"] += int(illegal_crossing)
            diag["illegal_map"] += int(illegal_by_map)
            if illegal_by_sensor:
                same_lane = (before_wp is not None and wp is not None
                             and before_wp.lane_id == wp.lane_id)
                diag["illegal_sensor_touch" if same_lane else "illegal_sensor_change"] += 1
                for mark in sensor_marks:
                    diag[f"sensor_{mark}"] += 1

        distance_to_goal = self._distance2d(location, self.goal_location)
        reached_goal = (
            status["on_route"] and distance_to_goal <= 5.0
            and self.route_total - self.route_s <= 12.0
        )
        parts, reward, reason = self._reward_parts(
            speed=speed, speed_limit=speed_limit,
            speed_limit_valid=speed_limit_valid, progress_m=progress_m,
            rule_ctrl=rule_ctrl, waiting_ok=waiting_ok, wp=wp,
            illegal_crossing=illegal_crossing, approach_cost=approach_cost,
            stop_reward=stop_reward, speed_reward=speed_reward,
            control_violation=control_violation, stuck=stuck,
            off_road=off_road, status=status, reached_goal=reached_goal,
            steer=steer, prev_steer=prev_steer, accel=accel,
            prev_accel=prev_accel,
        )
        self._last_parts = parts
        for name, value in parts.items():
            self._episode_parts[name] = self._episode_parts.get(name, 0.0) + value
        terminated = reason is not None
        truncated = bool(self.steps >= self.max_steps and not terminated)
        if truncated:
            reason = "time_limit"
        if reason in ("collision", "off_road", "wrong_road", "wrong_way",
                      "red_light", "stop_sign", "stuck"):
            ctrl = self._control
            if ctrl is None:
                extra = " control=none"
            else:
                kind, dist, landmark_id, light = ctrl
                extra = f" control={kind}@{dist:.1f}m"
                if light is not None:
                    since = self._light_changed.get(light.id)
                    extra += (" state_for=?" if since is None else
                              f" state_for={(self._sim_ticks - since) * self.dt:.1f}s")
                elif kind == "stop":
                    extra += f" stopped_here={self._stopped_sign == landmark_id}"
            if reason == "red_light":
                extra += (" red_seen=none" if red_info is None else
                          f" red_seen={(self.steps - red_info[1]) * self.dt:.1f}s"
                          f" red_seen_from={red_info[2]:.1f}m")
            if reason == "stuck":
                front = self._front
                extra += (" front=none" if front is None else
                          f" front={'moving' if front[2] else 'static'}@{front[0]:.1f}m")
            self._print_failure(reason, location, wp, speed, extra)

        maneuver_results = []
        while (self._maneuver_idx < len(self.turn_events)
               and self.route_s_values[self.turn_events[self._maneuver_idx][1]] < self.route_s):
            maneuver_results.append((self.turn_events[self._maneuver_idx][2].name, True))
            self._maneuver_idx += 1
        if (reason in ("collision", "off_road", "wrong_road", "wrong_way", "red_light", "stop_sign", "stuck")
                and self._maneuver_idx < len(self.turn_events)):
            start, _, option = self.turn_events[self._maneuver_idx]
            if self.route_s >= self.route_s_values[start] - JUNCTION_ATTEMPT_M:
                maneuver_results.append((option.name, False))

        obs = self._get_state(status, perceived)
        self.prev_lane_wp = wp
        info = {
            "termination_reason": reason,
            "maneuver_results": maneuver_results,
            "reward_parts": dict(self._episode_parts) if reason else None,
            "diagnostics": dict(self._diag) if reason else None,
            "route_progress_m": self.route_s,
            "route_remaining_m": max(0.0, self.route_total - self.route_s),
        }
        return obs, float(reward), bool(terminated), bool(truncated), info

    # prints what happened when the episode fails
    def _print_failure(self, reason, location, wp, speed, extra=""):
        d = np.hypot(self.route_xy[:, 0] - location.x, self.route_xy[:, 1] - location.y)
        nearest = int(np.argmin(d))
        upcoming = [s["key"] for s in
                    self.route_segments[self.route_segment_idx:self.route_segment_idx + 3]]
        cmd, maneuver_dist, maneuver_valid = self._next_maneuver()
        maneuver = TURN_OPTIONS[cmd.index(1.0)].name if maneuver_valid else "NONE"
        print(
            f"[fail] {reason} step={self.steps} speed={speed:.1f}km/h "
            f"vehicle={None if wp is None else self._key(wp)} "
            f"junction={None if wp is None else wp.is_junction} "
            f"expected={upcoming} route_dist={d[nearest]:.2f}m "
            f"nearest_route_key={self.route_keys[nearest]} "
            f"progress={self.route_s:.0f}/{self.route_total:.0f}m maneuver={maneuver} "
            f"maneuver_dist={maneuver_dist:.0f}m{extra}",
            flush=True,
        )

    def close(self):
        for sensor in self._sensors:
            if sensor is not None and sensor.is_alive:
                sensor.stop()
                sensor.destroy()
        self._sensors.clear()
        if self.vehicle is not None and self.vehicle.is_alive:
            self.vehicle.apply_control(carla.VehicleControl(
                throttle=0.0, brake=1.0
            ))
        if self.tm is not None:
            self.tm.set_synchronous_mode(False)
        self.world.apply_settings(self.original_settings)
        for ctrl in self._walker_ctrls:
            if ctrl.is_alive:
                ctrl.stop()
        actors = [a for a in self._walker_ctrls + self._walkers + self._npcs if a.is_alive]
        if actors:
            self.client.apply_batch([carla.command.DestroyActor(a) for a in actors])
