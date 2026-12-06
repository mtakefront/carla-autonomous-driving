"""CARLA 0.9.16 / Gymnasium navigation environment using map-based virtual perception.

Requires CARLA PythonAPI's `agents` directory on PYTHONPATH and existing `hero.py`.
Single synchronous CARLA world owner; do not run another world.tick() client concurrently.
"""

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
START_CLEARANCE = 10.0  # meters of non-junction road required at the start
# Dense enough to show where a junction arc starts bending before the car
# reaches it; 50 m so turns and lights ahead can be prepared for early.
LOOKAHEAD = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0)
LOOKAHEAD_STEP = 2.5  # walk step; must divide every LOOKAHEAD distance
MAX_LANES = 6
GOAL_SPACING = 10.0  # meters between candidate goal points on driving lanes
JUNCTION_ATTEMPT_M = 10.0  # failing this close before a maneuver counts against it
# Traffic lights and stop signs (OpenDRIVE signal types)
LIGHT_TYPE, STOP_TYPE = "1000001", "206"
CONTROL_VIEW_M = 50.0  # lights/signs on the ego lane are seen this far ahead
LIGHT_WAIT_M = 30.0    # waiting at red/yellow this close to the line is free
STOP_ZONE_M = 6.0      # a stop counts only within this distance of the line
STOP_SPEED_KMH = 1.0   # "stopped" means below this speed
STOP_WAIT_STEPS = 30   # after stopping at a sign, 3 s of free waiting
YAW_RATE_MAX = 120.0      # deg/s, clip of the yaw-rate observation
APPROACH_DECEL_MPS2 = 2.5  # a gentle stop: sets the speed allowed at each distance to a red
APPROACH_PENALTY = 0.3     # per 10 Hz step and per m/s above that speed (~progress at 3 m/s)
# Pedal: with no pedal (action 0) the car creeps forward on this much throttle,
# like an automatic transmission; braking starts where throttle reaches 0.
CREEP_THROTTLE = 0.25
# Crossing within this long after a light turned red is not a violation: the
# all-red interval (red_time = 1 s, see _shorten_light_cycles) keeps every
# direction red that long, for cars that entered at the end of yellow.
RED_GRACE_S = 1.0
# Control distances and the line-crossing rule use the front bumper, which
# is about half a car length ahead of the center the map lookups use.
CONTROL_KINDS = ("red", "yellow", "green", "stop")
# Traffic and pedestrians
TM_PORT = 8000
FRONT_RANGE_M = 40.0      # the front sensor sees this far along the path
PATH_HALF_WIDTH_M = 2.0   # an object this close to the path is "in front"
QUEUE_GAP_M = 12.0        # waiting behind a moving car or person this close is free
START_FREE_M = 8.0        # no vehicle or pedestrian this close to a start point
START_REAR_FREE_M = 30.0  # nor a car this far behind it in its lane (it couldn't stop)
SIDE_RANGE_M = 25.0       # side/rear sensors: this far ahead and behind
# Side clearance (like parking/ultrasonic sensors): gap from each side of the
# car to the nearest static obstacle (parked car, pole, sign) beside it.
CLEARANCE_MAX_M = 3.0     # reported when nothing is closer
CLEARANCE_AHEAD_M = 3.0   # also look this far past the front bumper
CLEARANCE_BEHIND_M = 1.0  # and past the rear bumper
SETTLE_TICKS = 5          # reset: ticks for the dropped car to settle
LANE_PENALTY = 0.1        # per 10 Hz step, per meter off center and per rad of heading
MIN_SPEED_KMH = 10.0  # below this, a per-step penalty growing as the car slows
LOW_SPEED_PENALTY = 0.4  # per 10 Hz step at standstill
LANE_GAP_M = 0.06  # widest no-lane gap measured between adjacent lanes is ~5 cm
MARKING_TYPES = {
    "NONE": 0, "Other": 1, "Broken": 2, "Solid": 3,
    "SolidSolid": 4, "SolidBroken": 5, "BrokenSolid": 6,
    "BrokenBroken": 7, "BottsDots": 8, "Grass": 9, "Curb": 10,
}
VIRTUAL_MARKING = 11  # edge of the route's path through a junction (no paint)
TURN_OPTIONS = (RoadOption.LEFT, RoadOption.RIGHT, RoadOption.STRAIGHT)


class CarlaEnv(gym.Env):
    """Actions: [steering, combined throttle/brake], each in [-1, 1].
    Longitudinal 0 means light throttle (CREEP_THROTTLE, like an automatic's
    creep); throttle reaches 0 just below 0 (-0.33), and braking grows from
    there to full at -1.

    Observations (78 floats):
      speed_kmh, speed_limit_kmh (0 = unknown), previous_steer,
      yaw_rate_dps (IMU-like, + turning right),
      next_maneuver_onehot(LEFT, RIGHT, STRAIGHT) (all 0 = no maneuver),
      distance_to_maneuver_m (100 = none/far), lanes_to_left, lanes_to_right,
      control_onehot(red, yellow, green, stop) (all 0 = none ahead),
      distance_to_stop_line_m (100 = none), stopped_at_this_sign,
      front_object_present, front_distance_m (40 = none), front_closing_speed_mps
          (nearest vehicle/pedestrian on the path ahead, parked cars included),
      lane_offset_m (+ right of center), lane_heading_deg (+ pointing right)
          (own lane; in junctions the path the virtual lines show; 0 off the lane),
      for [left lane, right lane, own lane behind]: [present, longitudinal_m,
          relative_speed_mps] of the nearest vehicle within 25 m (0 in junctions),
      side_clearance_left_m, side_clearance_right_m (gap to the nearest
          parked car/pole/sign beside the car; 3 = none, < 0 = touching),
      at d=0 for each side [left,right]: [line_y_vehicle_m, marking_type_code]
      for d in [5,10,15,20,30,40,50] and each side: [line_x_vehicle_m, line_y_vehicle_m,
          marking_type_code]

    Vehicle frame: +x forward, +y right. Missing lines are all zeros
    (marking code 0 = no line).
    Lane lines show the ego lane up to the next junction and, past it, the
    road the route continues on (see _lane_ahead); inside junctions, the
    edges of the route's connector as virtual lines (marking code 11).
    Route and waypoint indices are intentionally not in the observation.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        max_steps=3000,                # 300 s at 10 Hz: a 600 m route plus red-light waits
        route_length=600.0,            # maximum path length, meters
        min_route_length=120.0,
        max_route_attempts=100,
        fixed_delta_seconds=0.1,       # 10 Hz control
        stuck_timeout_steps=100,       # 10 seconds at 10 Hz
        traffic_vehicles=0,            # autopilot cars (Traffic Manager)
        pedestrians=0,                 # AI walkers
        no_rendering=False,            # faster; nothing is drawn (no Live View)
        traffic_rules=True,            # False: red lights/stop signs not enforced
        light_red_max_s=20.0,          # cap on a light's red time; None = CARLA's
        stop_signs=True,               # False: stop signs observed but not enforced
    ):
        super().__init__()
        self.client = carla.Client("127.0.0.1", 2000)
        self.client.set_timeout(20.0)
        self.world = self.client.get_world()
        self.original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = float(fixed_delta_seconds)
        # Physics substeps must cover the whole tick (0.01 s * 10 = 0.1 s).
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = max(1, math.ceil(fixed_delta_seconds / 0.01))
        # The env uses no camera, so drawing frames is only for people watching.
        settings.no_rendering_mode = bool(no_rendering)
        self.world.apply_settings(settings)
        # Per-step time terms below are per 10 Hz step; scale them if the
        # tick differs so they stay equal per second.
        self.dt = float(fixed_delta_seconds)
        self.step_scale = self.dt / 0.1

        self.vehicle = find_hero(self.world)
        if self.vehicle is None:
            raise RuntimeError("Vehicle not found")
        # Center -> front bumper (about 2.4 m for the Model 3), rear, half width
        bb = self.vehicle.bounding_box
        self._front_len = float(bb.location.x + bb.extent.x)
        self._rear_len = float(bb.extent.x - bb.location.x)
        self._half_width = float(bb.extent.y)

        self.map = self.world.get_map()
        self.spawn_points = self.map.get_spawn_points()
        if not self.spawn_points:
            raise RuntimeError("Map has no spawn points")
        # Starts stay on spawn points (safe to place a car); goals can be any
        # plain driving-lane point, so routes vary far more than spawn pairs.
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

        # Build the route graph once; every reset traces a new start/goal pair.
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
        self._jpath = None  # path through the junction ahead (see _lane_ahead)
        self._front = None  # (distance, closing speed, moving, its speed m/s)
        self._occupied = []  # vehicle/pedestrian locations at reset
        self._occupied_cars = []
        self._control = None          # (kind, distance, landmark id, light actor)
        self._latched_control = None  # last control passed before the junction
        self._stopped_sign = None     # landmark id of the stop sign stopped at
        self._stop_wait = 0
        self._judged_control = None   # landmark id whose rule was already checked
        self._diag = Counter()  # per-episode diagnostic counts (not reward)
        self._red_info = None   # (light id, step it was first seen red, distance then)
        self.prev_lane_wp = None
        self.collided = False
        self.episode_start_frame = 0
        self._lane_events = deque()
        self._sensors = []

        # 9 scalar/navigation/lane fields, 6 traffic-control fields, then lane lines: at d=0 only the
        # lateral offset and type (forward offset is always ~0), further
        # ahead forward + lateral offset and type.
        low = ([0.0, 0.0, -1.0, -YAW_RATE_MAX] + [0.0] * 3 + [0.0] + [0.0, 0.0]
               + [0.0] * 4 + [0.0, 0.0] + [0.0, 0.0, -30.0]
               + [-3.0, -90.0] + [0.0, -SIDE_RANGE_M, -30.0] * 3
               + [-1.0, -1.0])
        high = ([200.0, 200.0, 1.0, YAW_RATE_MAX] + [1.0] * 3 + [100.0] + [float(MAX_LANES)] * 2
                + [1.0] * 4 + [100.0, 1.0] + [1.0, FRONT_RANGE_M, 30.0]
                + [3.0, 90.0] + [1.0, SIDE_RANGE_M, 30.0] * 3
                + [CLEARANCE_MAX_M, CLEARANCE_MAX_M])
        for distance in LOOKAHEAD:
            for _side in ("left", "right"):
                if distance == 0.0:
                    low.extend([-60.0, 0.0])
                    high.extend([60.0, float(VIRTUAL_MARKING)])
                else:
                    low.extend([-60.0, -60.0, 0.0])
                    high.extend([60.0, 60.0, float(VIRTUAL_MARKING)])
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

        # Retain the previous script's cleanup of stale sensors attached to hero.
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
        # Our own red-light timer: the client's TrafficLight.get_elapsed_time()
        # stays 0 in synchronous mode, so record the tick each light turns red.
        self._lights = list(self.world.get_actors().filter("traffic.traffic_light"))
        self._sim_ticks = 0
        self._red_since = {}  # light id -> tick it turned red (unknown if red at start)
        self._light_was_red = {l.id: l.get_state() == carla.TrafficLightState.Red
                               for l in self._lights}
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
            # Cars far from ours skip full physics: same traffic, much cheaper.
            self.tm.set_hybrid_physics_mode(True)
            self.tm.set_hybrid_physics_radius(70.0)
            # Generous gap: the agent can brake hard and without warning.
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

    def _on_lane_invasion(self, event):
        if event.frame >= self.episode_start_frame:
            types = tuple(str(mark.type).split(".")[-1]
                          for mark in event.crossed_lane_markings)
            self._lane_events.append((event.frame, types))

    def _sample_route(self):
        """Pick a fresh start/goal and reject unsuitable or broken traces."""
        for _ in range(self.max_route_attempts):
            start = self.spawn_points[int(self.np_random.integers(len(self.spawn_points)))]
            if any(self._distance2d(start.location, loc) < START_FREE_M
                   for loc in self._occupied):
                continue
            # A car coming up behind can't brake for one that appears in front of it.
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
                # CARLA 0.9.16's planner retains turn-decision state between
                # trace_route() calls; clear it for independent episodes.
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
            if np.any(distances > 25.0):  # discontinuous/teleporting trace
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
            # Spawn points in junctions or at road ends can sit on a different
            # road/lane than the trace's first segment; reset() would reject them.
            start_wp = self.map.get_waypoint(
                start.location, project_to_road=False,
                lane_type=carla.LaneType.Driving,
            )
            if start_wp is None or self._key(start_wp) != segments[0]["key"]:
                continue
            # Start on a plain road with room before the first junction, so the
            # car can't slip onto an overlapping connector right after reset.
            first_len = cumulative[segments[0]["end"]] - cumulative[segments[0]["start"]]
            if (start_wp.is_junction or first_len < START_CLEARANCE
                    or any(wp.is_junction for wp, s in zip(wps, cumulative)
                           if s < START_CLEARANCE)):
                continue

            # Consecutive LEFT/RIGHT/STRAIGHT samples make one maneuver event.
            turns = []
            previous = None
            for idx, opt in enumerate(opts):
                if opt in TURN_OPTIONS:
                    if opt != previous:
                        turns.append([idx, idx, opt])  # start, end, option
                    else:
                        turns[-1][1] = idx
                    previous = opt
                else:
                    previous = None

            self.start_transform = start
            # The trace may stop a few meters short of the target; use its
            # end so the 5 m goal radius is always reachable.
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
        """Driving lane under location, or None.

        Town10's OpenDRIVE leaves hairline gaps (median 2 mm, max ~5 cm)
        between adjacent driving lanes, where the map reports no lane at all.
        A point within LANE_GAP_M of a driving lane is on the road.
        """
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
        # On a line between two lanes, take the lane whose center is nearer,
        # so a gap on the center line can't flip the car into oncoming lanes.
        return min(found, key=lambda w: self._distance2d(w.transform.location, location),
                   default=None)

    def _check_route_status(self, location):
        """Road order + lane direction, without any section_id checks.

        Acceptable: the current segment, the next one, and (if the next one is
        extremely short) the segment after it.
        Inside a junction the map can report any of the overlapping connectors,
        so the car always counts as on the route's connector there; whether it
        took the right turn is judged by the road it exits onto.
        """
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
                # Near a junction the map may briefly report one of its lanes
                # before the car gets there; only move on to the route's
                # connector once progress has actually reached it.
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
        """Project onto nearby planned polyline edges of the matching road/direction.

        This is for measuring travel distance, not for penalizing lateral offset.
        """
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

        # Can occur on a short road that has only one route waypoint.
        if best_s is None:
            for i in range(lo, hi + 1):
                if self.route_keys[i] == current_key:
                    dx, dy = self.route_xy[i, 0] - x, self.route_xy[i, 1] - y
                    d2 = dx * dx + dy * dy
                    if d2 < best_d2:
                        best_d2 = d2
                        best_s = float(self.route_s_values[i])
        return best_s

    def _update_progress(self, status, moved_m):
        if not status["on_route"]:
            return 0.0
        candidate = self._project_progress(
            self.vehicle.get_location(), status["route_key"]
        )
        if candidate is None:
            return 0.0
        # Limit jumps caused by crossing/parallel lanes and sparse route samples.
        delta = float(np.clip(candidate - self.route_s,
                              -moved_m - 0.5, moved_m + 0.5))
        previous = self.route_s
        self.route_s = float(np.clip(self.route_s + delta, 0.0, self.route_total))
        self.route_idx = min(
            len(self.route) - 1,
            max(0, bisect.bisect_right(self.route_s_values, self.route_s) - 1),
        )
        return self.route_s - previous

    def _next_maneuver(self):
        """0=LEFT,1=RIGHT,2=STRAIGHT; valid distinguishes no maneuver.

        A maneuver stays active until the car has passed its last waypoint,
        so the command doesn't vanish halfway through the junction.
        """
        for start, end, option in self.turn_events:
            if self.route_s_values[end] >= self.route_s:
                j = TURN_OPTIONS.index(option)
                cmd = [0.0, 0.0, 0.0]
                cmd[j] = 1.0
                dist = max(0.0, float(self.route_s_values[start] - self.route_s))
                return cmd, min(dist, 100.0), 1.0
        return [0.0, 0.0, 0.0], 100.0, 0.0

    @staticmethod
    def _yaw_change(a, b):
        return abs((b.transform.rotation.yaw - a.transform.rotation.yaw + 180.0)
                   % 360.0 - 180.0)

    def _lane_ahead(self, lane_wp):
        """{distance: waypoint} for each LOOKAHEAD distance.

        Before the next junction: the ego lane (its straightest continuation).
        From the junction on: the path through it that the car can take from
        its own lane to the road the route continues on (see _junction_path),
        then that road. If the car's lane can't make the maneuver, the path
        starts from the nearest lane that can, so it shows up off to the side.
        Junction waypoints are shown as virtual lines.
        """
        ahead = {}
        if lane_wp.is_junction:
            # Keep following the path chosen at the junction entry, sampled
            # at exact distances from the car's projection onto it.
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
            wp = min(choices, key=lambda c: self._yaw_change(wp, c))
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
        """Project loc onto the polyline through path's waypoints:
        (segment index i, meters along it from path[i], lateral offset m
        (+ right), path yaw deg interpolated along the segment)."""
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
            # Before the first point (just inside the junction) extend the
            # first segment backwards, so "along" goes negative, not 0.
            if i > 0 or t > 0.0 or length2 < 1e-9:
                t = max(0.0, t)
            px, py = ax + t * dx, ay + t * dy
            d2 = (loc.x - px) ** 2 + (loc.y - py) ** 2
            if best is None or d2 < best[0]:
                best = (d2, i, t, px, py, dx, dy, length2)
        _, i, t, px, py, dx, dy, length2 = best
        length = math.sqrt(max(length2, 1e-9))
        # Right of the direction (dx, dy) in CARLA's frame (+y right) is (-dy, dx)
        lateral = ((loc.x - px) * -dy + (loc.y - py) * dx) / length
        y0 = path[i].transform.rotation.yaw
        y1 = path[i + 1].transform.rotation.yaw
        yaw = y0 + t * ((y1 - y0 + 180.0) % 360.0 - 180.0)
        return i, t * LOOKAHEAD_STEP, lateral, yaw

    def _path_point(self, path, s):
        """Waypoint s meters along path (its points are LOOKAHEAD_STEP apart),
        or None past its end."""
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
        """Route waypoints at route_s + distance (fallback when no lane path)."""
        ahead = {}
        for distance in LOOKAHEAD:
            i = bisect.bisect_left(self.route_s_values, self.route_s + distance)
            ahead[distance] = self.route[min(i, len(self.route) - 1)]
        return ahead

    def _junction_path(self, entry):
        """Waypoints (LOOKAHEAD_STEP apart) from the junction entry through a
        connector to the route's next road and on along it.

        Tries the connectors of the car's own lane first, then same-direction
        neighbour lanes by distance; None if none reaches the route's exit.
        Within a lane, the route's own connector goes first: several
        connectors can reach the exit road (into different exit lanes).
        """
        exit_key = route_connector = None
        for i in range(self.route_segment_idx, len(self.route_segments) - 1):
            if self.route_segments[i]["junction"]:
                exit_key = self.route_segments[i + 1]["key"]
                route_connector = self.route_segments[i]["key"][0]
                # Past the exit the path can reach the next junction; follow
                # the route's roads there, not just the straightest branch.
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
                # Continue along the exit road far enough for every LOOKAHEAD.
                # Stop where no branch stays on the route (its next turn needs
                # another lane): no line is better than a wrong one there.
                while len(path) * LOOKAHEAD_STEP < 2 * LOOKAHEAD[-1]:
                    nxt = wp.next(LOOKAHEAD_STEP)
                    if not nxt or not any(self._key(c) in route_ahead for c in nxt):
                        break
                    wp = follow(wp, nxt)
                    path.append(wp)
                return path
        return None

    def _lane_counts(self, wp):
        """Same-direction driving lanes to the (left, right) of the ego lane,
        as a lane detector counting markings would report."""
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

    def _line_features(self, vehicle_tf, wp, side):
        if wp is None:
            return [0.0, 0.0, 0.0, 0.0]
        if wp.is_junction:
            # No paint inside junctions: give the edges of the route's
            # connector, marked virtual so they differ from real lines.
            code = VIRTUAL_MARKING
        else:
            mark = wp.left_lane_marking if side == "left" else wp.right_lane_marking
            code = self._marking_code(mark)
            if code == 0:
                return [0.0, 0.0, 0.0, 0.0]
        # In CARLA's local frame, positive y points right.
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
                float(np.clip(y, -60.0, 60.0)), float(code), 1.0]

    def _traffic_control(self, lane_wp):
        """Traffic light or stop sign controlling the ego lane at the next
        junction, as a camera would see it: (kind, distance, id, light actor).

        Town10 places its signals on the connector roads just inside the
        junction, so they are looked up past the junction entry and kept only
        if they belong to that junction. Distance is to the junction entry
        (the stop line).
        """
        if lane_wp is None or lane_wp.is_junction:
            return None
        # wp/s: last point before the junction and its distance along the lane
        wp, s, junction_id = lane_wp, 0.0, None
        while s < CONTROL_VIEW_M:
            choices = wp.next(LOOKAHEAD_STEP)
            if not choices:
                return None
            nxt = min(choices, key=lambda c: self._yaw_change(wp, c))
            if nxt.is_junction:
                junction_id = nxt.get_junction().id
                break
            wp, s = nxt, s + LOOKAHEAD_STEP
        if junction_id is None:
            return None
        search_m = s + LOOKAHEAD_STEP + 5.0  # 5 m past the first junction point
        # The entry lies within the last LOOKAHEAD_STEP; halve the step to
        # find it to ~0.16 m.
        step = LOOKAHEAD_STEP
        for _ in range(4):
            step /= 2.0
            choices = wp.next(step)
            if not choices:
                break
            nxt = min(choices, key=lambda c: self._yaw_change(wp, c))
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
        # Last non-junction point = stop line; measured from the front
        # bumper, so it goes negative once the nose is past the line.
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

    def _tick(self):
        """world.tick() that also notes when each traffic light turns red."""
        frame = self.world.tick()
        self._sim_ticks += 1
        for light in self._lights:
            red = light.get_state() == carla.TrafficLightState.Red
            if red and not self._light_was_red.get(light.id, False):
                self._red_since[light.id] = self._sim_ticks
            self._light_was_red[light.id] = red
        return frame

    def _shorten_light_cycles(self, red_max_s):
        """Set every light group's timing so no light stays red longer than
        red_max_s. A light is red while the others in its group are green or
        yellow (CARLA default 10 s green + 3 s yellow: ~28 s red in a group
        of 3, ~41 s in one of 4), so green is shortened per group size."""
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
        """Static things a car can hit next to driving lanes: parked
        vehicles, poles, signs, traffic lights (map objects, not actors).
        Returns ({grid cell: [index]}, [8x2 array of outline points]).
        Objects that start above car height (lamp arms over the road) or
        far from any driving lane are left out."""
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
                if c.z - e.z > road.z + 1.5:  # overhead (lamp arm, sign gantry)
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
        """[left, right] gap (m) from the car's sides to the nearest roadside
        obstacle beside it (from CLEARANCE_BEHIND_M behind the rear bumper
        to CLEARANCE_AHEAD_M past the front one); CLEARANCE_MAX_M if none,
        negative if overlapping."""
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
        """Locations of parked cars (map objects, not actors)."""
        labels = [getattr(carla.CityObjectLabel, name) for name in
                  ("Car", "Truck", "Bus", "Motorcycle", "Bicycle", "Vehicles")
                  if hasattr(carla.CityObjectLabel, name)]
        locations = []
        for label in labels:
            for obj in self.world.get_environment_objects(label):
                locations.append(obj.bounding_box.location)
        return locations

    def _remove_old_traffic(self):
        """Destroy traffic left behind by an earlier run that did not close()."""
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

    def _spawn_traffic(self):
        """Top up autopilot cars and AI pedestrians to the requested counts."""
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
            self._tick()  # controllers need a tick before they start
            for ctrl in new_ctrls:
                ctrl.start()
                ctrl.go_to_location(self.world.get_random_location_from_navigation())
                ctrl.set_max_speed(1.4)

    def _front_features(self, vehicle_tf, ahead):
        """Front sensor: nearest vehicle or pedestrian on the path ahead.

        The path is the lookahead lane centers (the ego lane, or the arc
        through a junction). Pedestrians count only when on a driving lane,
        not on the sidewalk. Sets self._front for the waiting rule in step().
        """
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
            # People on the sidewalk next to the lane are no obstacle; only
            # those actually on the road (crossing, stepping out) are.
            if walker and self.map.get_waypoint(
                    loc, project_to_road=False, lane_type=carla.LaneType.Driving) is None:
                continue
            v = obj.get_velocity() if moving else carla.Vector3D()
            # Closing speed: how fast the gap shrinks (positive = approaching).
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
        """(lateral offset m, heading error deg) from the own lane's center,
        as a lane-keeping camera reports it; (0, 0) in junctions/off-lane."""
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
        offset, heading = self._lane_offset(self.vehicle.get_transform(), lane_wp)
        return LANE_PENALTY * (abs(offset) + abs(math.radians(heading)))

    def _path_offset(self, vehicle_tf):
        """(lateral offset m, heading error deg) from the path through the
        junction that the lane lines show (_jpath), or the route's own
        points if there is none; (0, 0) without either."""
        ref = self._jpath or self.route[max(0, self.route_idx - 5):self.route_idx + 15]
        if not ref:
            return 0.0, 0.0
        # Projection onto the path segment (not the nearest point), the same
        # one the junction lookahead uses, so heading isn't off by up to the
        # turn over half a point spacing.
        _, _, lateral, yaw = self._path_projection(ref, vehicle_tf.location)
        offset = float(np.clip(lateral, -3.0, 3.0))
        heading = float(np.clip((vehicle_tf.rotation.yaw - yaw + 180.0) % 360.0 - 180.0,
                                -90.0, 90.0))
        return offset, heading

    def _offset_obs(self, vehicle_tf, lane_wp):
        """Observed lane offset/heading: from the own lane outside junctions,
        from the shown path inside them (it starts at the own lane, so the
        values stay continuous at the entry instead of dropping to 0)."""
        if lane_wp is not None and lane_wp.is_junction:
            return self._path_offset(vehicle_tf)
        return self._lane_offset(vehicle_tf, lane_wp)

    def _path_cost(self, lane_wp):
        """Inside a junction (where _lane_cost is 0): the same cost against
        the path the lane lines show (see _path_offset), which the
        observation's lane offset/heading also report there."""
        if lane_wp is None or not lane_wp.is_junction:
            return 0.0
        offset, heading = self._path_offset(self.vehicle.get_transform())
        return LANE_PENALTY * (abs(offset) + abs(math.radians(heading)))

    def _side_features(self, vehicle_tf, lane_wp):
        """Blind-spot / rear radar: nearest vehicle in the left lane, the right
        lane (ahead or behind) and behind in the own lane, within SIDE_RANGE_M.
        Lanes are matched on the map, so curves don't confuse sides."""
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
        """Lane ahead + front sensor for this tick; sets self._front."""
        tf = self.vehicle.get_transform()
        ahead = self._lane_ahead(wp) if wp is not None else {}
        return tf, ahead, self._front_features(tf, ahead)

    def _get_state(self, status, perceived=None):
        """perceived: this tick's _perceive_ahead() result if step() already
        computed it (step needs the front sensor before the reward)."""
        tf, ahead, front = perceived or self._perceive_ahead(status["waypoint"])
        speed, limit, _ = self._speed_and_limit()  # limit is 0 when unknown
        cmd, maneuver_dist, _ = self._next_maneuver()
        line_wp = status["waypoint"]
        if line_wp is None:
            # Off the lane: no lines.
            all_lines = [[0.0] * 4 for _ in range(2 * len(LOOKAHEAD))]
        else:
            all_lines = []
            for distance in LOOKAHEAD:
                ahead_wp = ahead.get(distance)
                for side in ("left", "right"):
                    all_lines.append(self._line_features(tf, ahead_wp, side))

        lanes_left, lanes_right = self._lane_counts(line_wp)
        lines = []
        for i, (x, y, code, _valid) in enumerate(all_lines):
            # all_lines is ordered (d, side); the first two are at d=0.
            lines += [y, code] if i < 2 else [x, y, code]
        values = (
            # Yaw rate: how fast the car is turning (a gyro would report it);
            # a single observation can't show it otherwise, and turns need it.
            [speed, limit, self.prev_steer, float(self.vehicle.get_angular_velocity().z)]
            + cmd + [maneuver_dist]
            + [float(lanes_left), float(lanes_right)]
            + self._control_features()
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
    def _is_forbidden_lane_change(before, after):
        if before is None or after is None:
            return False
        if before.is_junction or after.is_junction:
            return False
        if before.road_id != after.road_id or before.lane_id == after.lane_id:
            return False
        if (before.lane_id > 0) != (after.lane_id > 0):
            return False  # opposite-direction lane is handled by wrong_way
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
        """Sensor catches solid crossings even when lane center has not switched.

        Mixed SolidBroken/BrokenSolid markings are direction-dependent, so
        `_is_forbidden_lane_change` handles them through OpenDRIVE permissions.
        Returns the marking types of the forbidden crossings (empty = none).
        """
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

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
        self._spawn_traffic()
        self._occupied = [a.get_location() for a in self._npcs + self._walkers
                          if a.is_alive]
        self._occupied_cars = [a.get_location() for a in self._npcs if a.is_alive]
        # Where roads overlap (junctions), the settled vehicle can map to a
        # different road than its spawn point did; try another route then.
        for _ in range(20):
            self._sample_route()
            self.vehicle.set_simulate_physics(False)
            self.vehicle.set_transform(self.start_transform)
            self.vehicle.set_target_velocity(carla.Vector3D())
            self.vehicle.set_target_angular_velocity(carla.Vector3D())
            self.vehicle.set_simulate_physics(True)
            # Spawn points are ~0.5 m up: let the car drop and settle before
            # checking where it is. Checked right after one tick, it could
            # still map to the route's road and then, settled, to an
            # overlapping one (wrong_road at step 3).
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
        self._red_info = None
        # Discard notifications generated by moving/resetting the vehicle.
        self.episode_start_frame = frame + 1
        self.collided = False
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

    def step(self, action):
        steer = float(np.clip(action[0], -1.0, 1.0))
        longitudinal = float(np.clip(action[1], -1.0, 1.0))
        # Like an automatic transmission: with no pedal (0) the car creeps
        # forward, so random early actions still drive; braking starts where
        # throttle reaches 0 (zero_at = -1/3 for a 0.25 creep).
        zero_at = -CREEP_THROTTLE / (1.0 - CREEP_THROTTLE)
        throttle = float(np.clip(CREEP_THROTTLE + (1.0 - CREEP_THROTTLE) * longitudinal, 0.0, 1.0))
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

        # Traffic control seen this step; remember the last one passed so the
        # rule can be checked when the car actually enters the junction.
        control = self._control = self._traffic_control(wp)
        # What the rules act on: the observed control, minus stop signs when
        # they're disabled (they stay in the observation either way).
        rule_ctrl = control
        if rule_ctrl is not None and rule_ctrl[0] == "stop" and not self.stop_signs:
            rule_ctrl = None
        # Front sensor for this tick (the queue rule below reads self._front)
        perceived = self._perceive_ahead(wp)
        waiting_ok = False
        # Diagnostics: when the light ahead was first seen red, and how far
        # the car was then (kept through the junction entry for [fail] lines).
        if control is not None:
            if control[0] != "red":
                self._red_info = None
            elif self._red_info is None or self._red_info[0] != control[2]:
                self._red_info = (control[2], self.steps, control[1])
        # traffic_rules=False: lights/signs are still observed, but neither
        # enforced nor an excuse to stop (no waiting exemption, no approach
        # cost, no violation), so turns can be learned first.
        if rule_ctrl is not None and self.traffic_rules:
            kind, distance, landmark_id, _ = rule_ctrl
            self._latched_control = rule_ctrl
            if kind in ("red", "yellow") and distance <= LIGHT_WAIT_M:
                waiting_ok = True
            elif kind == "stop" and distance <= STOP_ZONE_M + 4.0:
                if (self._stopped_sign != landmark_id and distance <= STOP_ZONE_M
                        and speed < STOP_SPEED_KMH):
                    self._stopped_sign, self._stop_wait = landmark_id, 0
                if self._stopped_sign == landmark_id:
                    self._stop_wait += 1
                waiting_ok = (self._stopped_sign != landmark_id
                              or self._stop_wait <= STOP_WAIT_STEPS)

        entering_junction = (wp is not None and wp.is_junction
                             and before_wp is not None and not before_wp.is_junction)
        # The rule is judged once per light/sign: when the front bumper
        # crosses the stop line (distance <= 0), or at the junction entry if
        # the crossing was never seen (e.g. the control vanished for a tick).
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

        # Approaching a red light (not stop signs: one full stop is enough
        # there, which the rule itself checks): a soft stop at
        # the line allows at most sqrt(2 a d) at distance d (51 km/h at 40 m,
        # 25 at 10 m, 0 at the line). Each step costs the excess speed, so the
        # signal grows as the car closes in without slowing, well before the
        # -30 at the line; a stopped car pays nothing.
        approach_cost = 0.0
        if (self.traffic_rules and rule_ctrl is not None and rule_ctrl[0] == "red"
                and rule_ctrl[1] > 0.0):
            allowed = math.sqrt(2.0 * APPROACH_DECEL_MPS2 * rule_ctrl[1])
            excess = max(0.0, speed / 3.6 - allowed)
            approach_cost = APPROACH_PENALTY * excess * self.step_scale

        # Waiting behind a car or pedestrian close ahead is fine too, whatever
        # its speed (not a parked car, which has to be driven around).
        front = self._front
        if front is not None and front[2] and front[0] <= QUEUE_GAP_M:
            waiting_ok = True

        # Waiting at a red light or a stop sign is not being stuck.
        if speed < 2.0 and not waiting_ok:
            self.stuck_steps += 1
        else:
            self.stuck_steps = 0
        stuck = self.stuck_steps >= self.stuck_timeout_steps

        off_road = status["off_road"]

        # No bonus for speed itself (it pushed the car into turns too fast):
        # only penalties above the limit and for crawling below MIN_SPEED_KMH.
        speed_reward = 0.0
        if speed_limit_valid:
            ratio = speed / speed_limit
            # A linear overspeed penalty must outweigh the extra progress
            # reward from driving above the legal limit at fixed time steps.
            speed_reward -= 4.0 * min(max(0.0, ratio - 1.0), 5.0)
        if speed < MIN_SPEED_KMH and not waiting_ok:
            # Grows as the car slows: stopped costs about what driving at
            # 15 km/h earns in progress, so creeping is never the safe choice.
            speed_reward -= LOW_SPEED_PENALTY * (MIN_SPEED_KMH - speed) / MIN_SPEED_KMH
        speed_reward *= self.step_scale

        illegal_by_map = self._is_forbidden_lane_change(before_wp, wp)
        sensor_marks = self._consume_forbidden_invasions(before_wp, wp)
        illegal_by_sensor = bool(sensor_marks)
        # Penalized: a lane change where the map doesn't allow it, and
        # touching the double solid line that separates oncoming traffic.
        # Touching a single solid line (road edge, lane line before a
        # junction) is left to _lane_cost; it is still counted in diag/.
        illegal_crossing = illegal_by_map or "SolidSolid" in sensor_marks
        # Diagnostics only (not reward): which check fired, and whether the
        # sensor fired while the car stayed in its lane (touching a line).
        if illegal_by_map or illegal_by_sensor:
            diag = self._diag
            diag["illegal_steps"] += int(illegal_crossing)  # penalized steps
            diag["illegal_map"] += int(illegal_by_map)
            if illegal_by_sensor:
                same_lane = (before_wp is not None and wp is not None
                             and before_wp.lane_id == wp.lane_id)
                diag["illegal_sensor_touch" if same_lane else "illegal_sensor_change"] += 1
                for mark in sensor_marks:
                    diag[f"sensor_{mark}"] += 1

        # Dense reward: actual path progress (signed), not lane center/heading.
        parts = {
            "progress": 1.5 * progress_m,
            "speed": speed_reward,
            "step": -0.04 * self.step_scale,
            "illegal_crossing": -5.0 if illegal_crossing else 0.0,
            "lane": -self._lane_cost(wp),
            "path": -self._path_cost(wp),
            "approach": -approach_cost,
        }

        distance_to_goal = self._distance2d(location, self.goal_location)
        reached_goal = (
            status["on_route"] and distance_to_goal <= 5.0
            and self.route_total - self.route_s <= 12.0
        )
        if self.collided:
            reason = "collision"
        elif off_road:
            reason = "off_road"
        elif status["wrong_road"]:
            reason = "wrong_road"
        elif status["wrong_way"]:
            # Oncoming lanes end the episode like leaving the road: crossing
            # into them is a crash-level mistake, not a per-step cost.
            reason = "wrong_way"
        elif control_violation:
            reason = control_violation
        elif stuck:
            reason = "stuck"
        elif reached_goal:
            reason = "goal"
        else:
            reason = None
        terminated = reason is not None
        truncated = bool(self.steps >= self.max_steps and not terminated)
        if truncated:
            reason = "time_limit"
        if reason in ("collision", "off_road", "wrong_road", "wrong_way", "red_light", "stop_sign", "stuck"):
            # Stuck must cost as much as a crash, or stopping before a hard
            # junction becomes the cheapest way to end the episode.
            parts = {"terminal": -30.0}
        elif reason == "goal":
            # Well above the -30 of a failure, so failing near the goal costs
            # clearly more than failing far from it.
            parts["terminal"] = 100.0
        reward = sum(parts.values())
        for name, value in parts.items():
            self._episode_parts[name] = self._episode_parts.get(name, 0.0) + value
        if reason in ("collision", "off_road", "wrong_road", "wrong_way",
                      "red_light", "stop_sign"):
            extra = ""
            if reason == "red_light":
                # red_seen: how long the car saw this light red before
                # entering, and its distance to the line when it first did.
                extra = (" red_seen=none" if red_info is None else
                         f" red_seen={(self.steps - red_info[1]) * self.dt:.1f}s"
                         f" red_seen_from={red_info[2]:.1f}m")
            self._print_failure(reason, location, wp, speed, extra)

        # Junction outcome per maneuver, for the training log only (no reward).
        # Passed = progress went beyond the maneuver's last route point;
        # failed = the episode failed at or within JUNCTION_ATTEMPT_M of it.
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
            # Per-episode sum of each reward term, only on the last step.
            "reward_parts": dict(self._episode_parts) if reason else None,
            # Per-episode diagnostic counts, only on the last step.
            "diagnostics": dict(self._diag) if reason else None,
            "route_progress_m": self.route_s,
            "route_remaining_m": max(0.0, self.route_total - self.route_s),
        }
        return obs, float(reward), bool(terminated), bool(truncated), info

    def _print_failure(self, reason, location, wp, speed, extra=""):
        """One diagnostic line per failed episode (goes to train_v15.log)."""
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
        # Leave synchronous mode first: in it the server only handles destroy
        # requests while someone ticks, so destroying first just times out.
        if self.tm is not None:
            self.tm.set_synchronous_mode(False)
        self.world.apply_settings(self.original_settings)
        for ctrl in self._walker_ctrls:
            if ctrl.is_alive:
                ctrl.stop()
        actors = [a for a in self._walker_ctrls + self._walkers + self._npcs if a.is_alive]
        if actors:
            self.client.apply_batch([carla.command.DestroyActor(a) for a in actors])
