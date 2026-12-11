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
LIGHT_WAIT_M = 30.0    # FIX (F1): retained for API compatibility only;
                     # waiting is now free within CONTROL_VIEW_M (see step()).
STOP_ZONE_M = 6.0      # a stop counts only within this distance of the line
STOP_SPEED_KMH = 1.0   # "stopped" means below this speed
STOP_WAIT_STEPS = 30   # after stopping at a sign, 3 s of free waiting
GO_KMH = 10.0          # v21i go bonus: reach this speed ...
GO_WINDOW_STEPS = 50   # ... within 5 s after the stop at a sign / the green
GO_SLOW_KMH = 5.0      # a green only counts as a start if the car was slower than this
YAW_RATE_MAX = 120.0      # deg/s, clip of the yaw-rate observation
ACCEL_MAX = 10.0          # m/s^2, clip of the longitudinal acceleration observation (v18)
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
TARGET_SPEED_COEF = 1.25  # v21c: per-step weight of the target-speed term (1.25 at the
                          # limit = the old progress reward of 1.5/m at 30 km/h)
TARGET_SLOW_M = 25.0   # v21c target speed: starts falling this far before a red/stop line
TARGET_STOP_M = 2.0    # ... and is 0 from here to the line
TARGET_DECEL = 3.0     # m/s^2: a yellow counts as red if the car can stop this gently
FRONT_SLOW_M = 15.0    # target speed falls for a moving vehicle/pedestrian ahead from here
FRONT_STOP_M = 5.0     # ... to 0 at this gap
LANE_PENALTY = 0.1        # per 10 Hz step, per meter off center and per rad of heading
# FIX (v21i-fixed): reward-shaping constants for the fixes below. All
# per-step terms are multiplied by step_scale (F8) so they stay equal
# per second if the tick ever differs from 10 Hz.
OFF_LANE_COST = 0.8       # F3: per-step cost while off the lane (was 0)
TTC_HORIZON_S = 4.0       # F5 + Dec 10 traffic fix: TTC penalty below this horizon (was 3.0)
TTC_MAX_PENALTY = 1.0     # F5 + Dec 10 traffic fix: per-step penalty at TTC -> 0 (was 0.5 — at 0.5 the agent still netted +0.75/step closing hard at target speed, so tailgating paid; at 1.0 it no longer does)
CLOSE_GAP_M = 5.0         # F5: bumper gap below this on a moving leader
CLOSE_GAP_PENALTY = 0.4   # F5 + Dec 10 traffic fix: per-step penalty while that close (was 0.2)
STEER_RATE_PENALTY = 0.10 # F6: per unit |steer - prev_steer| in one step
JERK_PENALTY = 0.02       # F6: per m/s^2 of |accel - prev_accel|, capped at 5
STAND_FAR_M = 10.0        # F2: graded stand penalty starts beyond this distance
STAND_FAR_SPAN_M = 20.0   # F2: ... ramps up over this span
STAND_FAR_MAX = 0.6       # F2: ... capped at this per-step cost
IMPULSE_REF = 1500.0      # F4: collision impulse (N*s) that counts as a hard crash
TERM_COLLISION_HARD = 50.0  # F4: terminal cost of a hard crash
TERM_COLLISION_SOFT = 20.0  # F4: terminal cost of a feather touch
TERM_OFF_ROAD = 30.0      # F4: terminal cost of off_road / wrong_way
TERM_WRONG_ROAD = 25.0    # F4: terminal cost of wrong_road
TERM_STUCK = 15.0         # F4: terminal cost of stuck (was 30, same as a crash)
GOAL_BASE = 40.0          # F10: goal = min(100, 40 + 0.1 * route_total_m)
GOAL_PER_M = 0.1
GOAL_CAP = 100.0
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
    there to full at -1. With creep_throttle=0 (v18f) the mapping is plain:
    > 0 throttle, < 0 brake, 0 no pedal.

    Observations (78 floats in v17; v18 = obs_crossability + obs_accel: 95):
      speed_kmh, speed_limit_kmh (0 = unknown), previous_steer,
      yaw_rate_dps (IMU-like, + turning right),
      [obs_accel only] longitudinal_accel_mps2 (IMU-like, + speeding up),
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
    With obs_crossability (v18) each line point's marking code is replaced
    by two 0/1 flags (categorical, no fake order): crossable = 1 only if the
    map's lane_change allows a lane change to that side here AND the lane on
    that side is a same-direction driving lane (0 for solid, curb, grass,
    oncoming lane, shoulder, junction lines); junction = 1 for the virtual
    lines inside junctions. Missing lines stay all zeros.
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
        obs_crossability=False,        # v18: marking code -> crossable + junction flags (+16 obs)
        obs_accel=False,               # v18: + longitudinal acceleration (+1 obs)
        step_penalty=True,             # v18c False: no -0.04 per-step time cost
        approach_penalty=True,         # v18c False: no red-light approach cost
        crawl_penalty=True,            # v18d False: no low-speed (<10 km/h) cost; stuck stays
        solidsolid_touch_penalty=True, # v18e False: illegal_crossing = map lane-change check only
        creep_throttle=CREEP_THROTTLE, # v18f 0: action 0 = no pedal (no built-in creep)
        progress_reward=1.5,           # per meter along the route (v18g4: 3.0)
        lane_heading_penalty=True,     # v18d2 False: lane cost = offset only (heading still observed)
        control_from_route=False,      # v20 True: the next light/sign is found along the route
        follow_route_lanes=False,      # v20 True: lane walks take the route's branch, not the straightest
        maneuver_to_entry=False,       # v20 True: maneuver distance to the junction entry (like the stop line)
        obs_in_junction=False,         # v21a True: + 1 obs: the car is inside a junction (0/1)
        stop_bonus=0.0,                # v21b 10: one-time reward for a full stop at a red light / stop sign
        stop_bonus_red_m=15.0,         # the red-light stop must be this close to the line
        light_wait_m=LIGHT_WAIT_M,     # FIX (F1): retained for API compatibility only;
                                       # waiting is now free within CONTROL_VIEW_M (see step()).
        target_speed_reward=False,     # v21c True: Roach-style speed term replaces progress + overspeed
        stop_zone_m=STOP_ZONE_M,       # a stop at a sign counts this close to its line (v21c: 10)
        stop_free_m=STOP_ZONE_M + 4.0, # FIX (F1): retained for API compatibility only;
                                       # waiting is now free within CONTROL_VIEW_M (see step()).
        stop_target_slow_m=TARGET_SLOW_M,  # target speed starts falling this far before a stop sign (v21d: 15)
        stop_stand_penalty=False,      # v21d True: standing still before a sign, outside stop_zone_m: -coef/step
        light_target_slow_m=TARGET_SLOW_M,  # target speed starts falling this far before a red (v21d: 15)
        light_stand_penalty=False,     # v21d True: standing still at a red, farther than light_stand_m: -coef/step
        light_stand_m=10.0,            # ... from the line
        target_stop_m=TARGET_STOP_M,   # target speed is 0 this close to a red/stop line
        near_stop_bonus=0.0,           # v21f 0.5: extra per-step term for standing within near_stop_m
        near_stop_m=4.0,               # ... of a red light's / stop sign's line
        target_brake_profile=False,    # v21f True: target falls like a constant-deceleration stop
                                       # (sqrt of distance) instead of linearly
        standstill_penalty=True,       # FIX: default True (was False). The proposal keeps the
                                       # v21g standstill penalty: standing still where the target
                                       # is the full speed limit and there is no reason to wait
                                       # counts the speed gap twice (term -1 instead of 0).
                                       # Pass standstill_penalty=False to disable it.
        stop_target_linear=False,      # v21g True: before stop signs the target falls linearly
                                       # even with target_brake_profile (red lights keep sqrt)
        stop_sign_kmh=STOP_SPEED_KMH,  # a stop at a sign counts below this speed (v21g: 2); with
                                       # stop_target_linear the sign's target also ends at it
        go_ramp=0.0,                   # v21g 2.5: after a stop at a sign, or when a red/yellow
                                       # the car slowed for clears (green), the target rises from
                                       # the car's speed at this many m/s^2 instead of jumping
        red_line_overspeed_w=0.0,      # v2 (steep red line) 10: within target_stop_m of a red /
                                       # stoppable-yellow line (target 0) the speed above the target
                                       # costs x this instead of x2, floored at -1 (0 = off)
        rule_violation_penalty=40.0,   # FIX (F4) + Dec 10: terminal cost of running a red / a stop sign (was 25; raised after the 500k eval showed reds at 34% — a -25 once is cheaper than the progress + goal it buys)
                                       # (was 30.0; now below off_road's 30 and above stuck's 15,
                                       # so stopping is never the safe way out, but a rule
                                       # violation is still cheaper than a crash)
        stop_wait_steps=STOP_WAIT_STEPS,  # free waiting after the stop at a sign before the stuck
                                       # timer runs (v21i: 0)
        go_ramp_start_kmh=0.0,         # v21i 10: the ramp starts at least at this speed, so
                                       # standing right after the stop doesn't pay fully
        release_on_green=False,        # v21i True: only a red/yellow turning green starts the
                                       # ramp / go bonus (not a yellow the car is too close to stop for)
        go_bonus=0.0,                  # v21i 10: one-time reward for starting off (GO_KMH within
                                       # GO_WINDOW_STEPS) after a stop at a sign or a red turning green
        overspeed_double=False,        # v21g True: driving above the target speed counts the gap
                                       # twice (target 0 at 30 km/h: -1 instead of 0)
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
        self.red_line_overspeed_w = float(red_line_overspeed_w)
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
        self._ramp_v = None           # v21g: rising target cap after a stop / green (m/s)
        self._prev_red_like = False   # v21g: last step's target was slowed by a red/yellow
        self._go_timer = None         # v21i: steps since a stop at a sign / a green, until the start
        self._stop_wait = 0
        self._judged_control = None   # landmark id whose rule was already checked
        self._diag = Counter()  # per-episode diagnostic counts (not reward)
        self._red_info = None   # (light id, step it was first seen red, distance then)
        self.prev_lane_wp = None
        self.collided = False
        self._collision_impulse = 0.0  # FIX (F4): largest impact impulse this episode (N*s)
        self._prev_accel = 0.0         # FIX (F6): last step's longitudinal accel (jerk term)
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
        if self.obs_accel:
            low.insert(4, -ACCEL_MAX)
            high.insert(4, ACCEL_MAX)
        if self.obs_in_junction:
            # right after the 6 traffic-control values
            at = 16 + (1 if self.obs_accel else 0)
            low.insert(at, 0.0)
            high.insert(at, 1.0)
        # v17: one marking code per line point; v18: crossable + in-junction flags.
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
        # Diagnostics only ([fail] stuck lines): tick of each light's last change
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
            # FIX (F4): record the impact impulse so the terminal penalty
            # can be graded (feather touch -20 .. hard crash -50) instead
            # of a flat -30 for any touch.
            imp = event.normal_impulse
            mag = math.sqrt(imp.x ** 2 + imp.y ** 2 + imp.z ** 2)
            self._collision_impulse = max(
                getattr(self, "_collision_impulse", 0.0), mag)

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
                if self.maneuver_to_entry:
                    # To the junction entry, from the front bumper: the same
                    # point the stop-line distance uses (the planner's
                    # maneuver label starts some meters before the junction).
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
        """The continuation of wp to follow: with follow_route_lanes, one on
        the route's next roads (straightest among those); otherwise, or if
        none is on the route, the straightest."""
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
            return [0.0, 0.0, 0.0, 0.0, 0.0]
        if wp.is_junction:
            # No paint inside junctions: give the edges of the route's
            # connector, marked virtual so they differ from real lines
            # (with obs_crossability: crossable 0, junction flag 1).
            code = 0 if self.obs_crossability else VIRTUAL_MARKING
        else:
            mark = wp.left_lane_marking if side == "left" else wp.right_lane_marking
            code = self._marking_code(mark)
            if code == 0:
                return [0.0, 0.0, 0.0, 0.0, 0.0]
            if self.obs_crossability:
                code = 1 if self._crossable(wp, side) else 0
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
                float(np.clip(y, -60.0, 60.0)), float(code), 1.0,
                1.0 if wp.is_junction else 0.0]

    @staticmethod
    def _crossable(wp, side):
        """v18 line flag: may the car legally change into the lane on this
        side, and is that lane a same-direction driving lane? Uses the same
        lane_change permission as _is_forbidden_lane_change (CARLA gives it
        for this lane and its direction, so SolidBroken/BrokenSolid are
        handled); the neighbour check rules out oncoming lanes and shoulders
        behind a broken line (those end in wrong_way/off_road)."""
        allowed = ((carla.LaneChange.Left, carla.LaneChange.Both) if side == "left"
                   else (carla.LaneChange.Right, carla.LaneChange.Both))
        if wp.lane_change not in allowed:
            return False
        other = wp.get_left_lane() if side == "left" else wp.get_right_lane()
        return (other is not None and other.lane_type == carla.LaneType.Driving
                and other.lane_id * wp.lane_id > 0)

    def _longitudinal_accel(self, tf):
        """IMU-like acceleration along the car's heading, m/s^2 (+ speeding up)."""
        a = self.vehicle.get_acceleration()
        f = tf.get_forward_vector()
        return float(np.clip(a.x * f.x + a.y * f.y + a.z * f.z, -ACCEL_MAX, ACCEL_MAX))

    def _traffic_control(self, lane_wp):
        """The next light/sign: along the route (v20), or along the ego lane
        (v17-v19, see _lane_control)."""
        if self.control_from_route:
            return self._route_control(lane_wp)
        return self._lane_control(lane_wp)

    def _route_control(self, lane_wp):
        """v20: the control at the next junction entry along the route, also
        from inside a junction (two junctions can be only ~9 m apart) and
        past lane splits, where the ego-lane walk could take another branch
        than the route. The route's last point before that junction is looked
        up with _lane_control (no branch can come within one route step) and
        the route distance to it is added; None beyond CONTROL_VIEW_M."""
        if lane_wp is None:
            return None
        n = len(self.route)
        j = self.route_idx
        if lane_wp.is_junction:
            # Skip the junction the car is in (route_idx can still be the
            # point just before its entry).
            while (j < n and not self.route[j].is_junction
                   and self.route_s_values[j] - self.route_s < 5.0):
                j += 1
            while j < n and self.route[j].is_junction:
                j += 1
        # Next junction along the route
        while (j < n and not self.route[j].is_junction
               and self.route_s_values[j] - self.route_s <= CONTROL_VIEW_M):
            j += 1
        if j >= n or not self.route[j].is_junction or j == 0:
            return None
        entry = j - 1  # last route point before that junction
        ahead = float(self.route_s_values[entry] - self.route_s)
        if ahead <= 0.0 and not lane_wp.is_junction:
            # Already past that point: the own lane leads straight in
            return self._lane_control(lane_wp)
        ctrl = self._lane_control(self.route[entry])
        if ctrl is None:
            return None
        kind, distance, landmark_id, light = ctrl
        return (kind, distance + max(0.0, ahead), landmark_id, light)

    def _lane_control(self, lane_wp):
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
            nxt = self._next_on_route(wp, choices)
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
            state = light.get_state()
            if state != self._light_state.get(light.id):
                self._light_changed[light.id] = self._sim_ticks
                self._light_state[light.id] = state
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
        """Cost of being off where the car should drive: the own lane's center
        outside junctions, and inside a junction the path the lane lines show
        (see _path_offset), which the observation's offset/heading also
        report there; OFF_LANE_COST off the lane."""
        # FIX (F3): off the lane used to cost exactly 0 (_lane_offset
        # returns (0, 0) when the waypoint is None), so only the -30
        # termination pushed back. Now it costs more than the worst
        # on-lane cost. (Note: off-lane also ends the episode, so in
        # practice this is charged on the terminal step, alongside
        # the -30 off_road terminal.)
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
            # all_lines is ordered (d, side); the first two are at d=0.
            # v18: code is the crossable flag, plus an in-junction flag.
            tail = [code, junction] if self.obs_crossability else [code]
            lines += ([y] if i < 2 else [x, y]) + tail
        values = (
            # Yaw rate: how fast the car is turning (a gyro would report it);
            # a single observation can't show it otherwise, and turns need it.
            [speed, limit, self.prev_steer, float(self.vehicle.get_angular_velocity().z)]
            # Longitudinal acceleration (v18): the policy sees no previous
            # pedal, so this tells it whether it is already braking.
            + ([self._longitudinal_accel(tf)] if self.obs_accel else [])
            + cmd + [maneuver_dist]
            + [float(lanes_left), float(lanes_right)]
            + self._control_features()
            # v21a: inside a junction the control above is the NEXT junction's,
            # which the car must not stop for here; this says where it is.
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
        self._was_stopped = True  # the car starts at rest; only later stops count
        self._stop_rewarded = set()  # lights/signs whose stop bonus was given this episode
        self._red_info = None
        self._ramp_v = None
        self._prev_red_like = False
        self._go_timer = None
        # Discard notifications generated by moving/resetting the vehicle.
        self.episode_start_frame = frame + 1
        self.collided = False
        self._collision_impulse = 0.0  # FIX (F4): reset the impact record
        self._prev_accel = 0.0         # FIX (F6): reset the jerk reference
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

    def _reward_parts(self, *, speed, speed_limit, speed_limit_valid, progress_m,
                      rule_ctrl, waiting_ok, wp, illegal_crossing, approach_cost,
                      stop_reward, speed_reward, control_violation, stuck,
                      off_road, status, reached_goal, steer, prev_steer, accel,
                      prev_accel):
        """Per-step reward parts, terminal penalty and termination reason.

        FIX (v21i-fixed): this was inline in step(); it is a method so the
        reward logic can be unit-tested without a CARLA server (see
        test_reward.py in this folder). step() stages the inputs; the math
        here is the same code path training runs. Per-fix comments are
        marked FIX (F1-F10). Returns (parts, reward, reason); reason is
        None if the episode continues (step() may still override it to
        "time_limit").
        """
        # Dense reward: actual path progress (signed), not lane center/heading.
        # FIX (F8): step_scale now applies to EVERY per-step term. Lane and
        # illegal_crossing were unscaled: invisible at dt=0.1, a silent
        # reweighting if dt ever changes.
        parts = {
            "illegal_crossing": (-5.0 * self.step_scale
                                 if illegal_crossing else 0.0),
            "lane": -self._lane_cost(wp) * self.step_scale,  # lane center, or junction path
        }
        if self.target_speed_reward:
            # v21c (Roach-style): 1 - |v - v_target| / v_max per step, v = speed
            # along the route. v_target = the limit, falling linearly to 0
            # between TARGET_SLOW_M and TARGET_STOP_M before the line of a red
            # light, a yellow the car can still stop for, or a stop sign not
            # yet stopped at; and from FRONT_SLOW_M to FRONT_STOP_M behind a
            # moving vehicle/pedestrian ahead. Below the target it
            # pays in proportion to speed (like progress); waiting at a red
            # light's line pays fully; above the target costs (like overspeed).
            v_max = (speed_limit if speed_limit_valid else 30.0) / 3.6
            v_route = progress_m / self.dt
            v_target = v_max
            stand_near = False   # standing close to the line of a red / a sign not yet stopped at
            red_like = False
            sign_stopped_now = False
            if self.traffic_rules and rule_ctrl is not None:
                kind, distance, landmark_id, _ = rule_ctrl
                v = speed / 3.6
                # A yellow is a red if the car can still stop gently before
                # the line; otherwise it may go on (like a driver).
                can_stop = distance > v * v / (2.0 * TARGET_DECEL) + self.target_stop_m
                sign_ahead = kind == "stop" and self._stopped_sign != landmark_id
                red_like = kind == "red" or (kind == "yellow" and can_stop)
                # this step is the one the stop at the sign was counted on
                sign_stopped_now = (kind == "stop" and self._stopped_sign == landmark_id
                                    and self._stop_wait == 1)
                if red_like or sign_ahead:
                    slow_m = self.stop_target_slow_m if kind == "stop" else self.light_target_slow_m
                    frac = float(np.clip((distance - self.target_stop_m) / (slow_m - self.target_stop_m), 0.0, 1.0))
                    # v21f: v = sqrt(2 a (d - stop)), a set so v = v_max at slow_m:
                    # the speed of a constant-deceleration stop at the line.
                    if kind == "stop" and self.stop_target_linear:
                        # v21g: linear from v_max at slow_m down to the stop
                        # speed (stop_sign_kmh) at target_stop_m; below it the
                        # stop counts and the target goes back to v_max.
                        v_floor = self.stop_sign_kmh / 3.6
                        v_target = v_floor + (v_max - v_floor) * frac
                    else:
                        v_target = v_max * (math.sqrt(frac) if self.target_brake_profile else frac)
                # FIX (F2): the old hard switch (stand_short -> term = -1 the
                # moment the car stood still >10 m from a red) is replaced by
                # the graded stand_far term below. stop_stand_penalty /
                # light_stand_penalty are retained for API compatibility but
                # no longer gate anything.
                queued = (self._front is not None and self._front[2]
                          and self._front[0] <= QUEUE_GAP_M)
                stand_near = (self.near_stop_bonus > 0.0 and (red_like or sign_ahead)
                              and speed < STOP_SPEED_KMH and 0.0 < distance <= self.near_stop_m)
                # FIX (F2): graded stand penalty. Standing still before a
                # red/yellow/stop costs smoothly more the farther back the
                # car stopped (0 at 10 m, -0.6/step at 30 m+), instead of
                # the old term = -1 cliff at 10 m. Queuing behind a moving
                # vehicle is exempt (queued above).
                if speed < STOP_SPEED_KMH and not queued:
                    if kind in ("red", "yellow", "stop") and distance > STAND_FAR_M:
                        parts["stand_far"] = (-STAND_FAR_MAX
                                              * min((distance - STAND_FAR_M) / STAND_FAR_SPAN_M, 1.0)
                                              * self.step_scale)
            # v21g: after the stop at a sign, or when the red/yellow the car
            # slowed for clears, the target rises from the car's speed at
            # go_ramp m/s^2 (a normal start) instead of jumping to the limit.
            light_cleared = self._prev_red_like and not red_like
            if self.release_on_green:
                light_cleared = light_cleared and rule_ctrl is not None and rule_ctrl[0] == "green"
            released = sign_stopped_now or light_cleared
            # v21i: one-time go bonus for starting off after the stop at a sign,
            # or after a red/yellow the car had (nearly) stopped for turns green.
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
            # FIX (F9): any object on the path ahead slows the target, not
            # only moving ones. A parked car used to be ignored by the reward
            # (the agent only learned about it by touching it, -30).
            front = self._front
            if front is not None:
                frac = (front[0] - FRONT_STOP_M) / (FRONT_SLOW_M - FRONT_STOP_M)
                v_target = min(v_target, v_max * float(np.clip(frac, 0.0, 1.0)))
            gap = v_route - v_target
            # v21g: above the target the gap counts twice (below it unchanged)
            gap_w = 2.0 if (self.overspeed_double and gap > 0.0) else 1.0
            # FIX (F2): no more hard term = -1 switch for standing short;
            # the graded stand_far term above handles it.
            term = 1.0 - gap_w * abs(gap) / v_max
            if (getattr(self, "red_line_overspeed_w", 0.0) > 0.0 and red_like and gap > 0.0
                    and rule_ctrl is not None and 0.0 < rule_ctrl[1] <= self.target_stop_m):
                # v2: at the red line any speed is overspeed; it costs steeply (smooth, no cliff)
                term = max(-1.0, 1.0 - self.red_line_overspeed_w * gap / v_max)
                self._diag["red_line_steps"] += 1
            # v21g: standing still with the target at the full limit (no red /
            # sign / object slowing it) and no reason to wait (stop-sign 3 s,
            # red/stop ahead in view, queue): 1 - 2|v - v_target|/v_max = -1.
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
        # FIX (F5): time-to-collision / close-gap penalty. The agent used to
        # get zero signal about closing on a leader until it touched it.
        # self._front = (distance, closing speed, moving, its speed);
        # closing > 0 means the gap shrinks.
        front = self._front
        if front is not None and front[1] > 0.0:
            ttc = front[0] / max(front[1], 0.1)
            if ttc < TTC_HORIZON_S:
                parts["ttc"] = (-TTC_MAX_PENALTY
                                * (1.0 - ttc / TTC_HORIZON_S) * self.step_scale)
            if front[2] and front[0] < CLOSE_GAP_M:
                parts["close_gap"] = -CLOSE_GAP_PENALTY * self.step_scale

        # FIX (F6): comfort. Steering lock-to-lock in one step, or a jerk
        # spike, costs up to ~0.2/step -- enough to prefer smooth control,
        # small enough not to fight the 1.25/step speed term. Signals already
        # in the observation (prev_steer, accel).
        parts["comfort"] = (-STEER_RATE_PENALTY * abs(steer - prev_steer)
                            - JERK_PENALTY * min(abs(accel - prev_accel), 5.0)) * self.step_scale
        self._prev_accel = accel

        # Only the terms that are switched on (v18c/d drop both).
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
        if reason in ("collision", "off_road", "wrong_road", "wrong_way",
                      "red_light", "stop_sign", "stuck"):
            # FIX (F4): terminals are differentiated, and the dense terms are
            # KEPT (the old code replaced the whole parts dict with a flat
            # -30, discarding the step's driving and equating crashing with
            # waiting too long, so the agent had no safety gradient).
            if reason == "collision":
                # Impact-scaled: a feather touch is -20, a hard crash -50.
                # _on_collision records event.normal_impulse (see above).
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
            # FIX (F10): the goal scales with route length (40 + 0.1/m, cap
            # 100) instead of a flat +100 for a 60 m route and a 600 m route
            # alike. Still well above any failure, so failing near the goal
            # costs clearly more than failing far from it.
            parts["terminal"] = min(GOAL_CAP, GOAL_BASE + GOAL_PER_M * self.route_total)
        reward = sum(parts.values())
        return parts, reward, reason

    def step(self, action):
        steer = float(np.clip(action[0], -1.0, 1.0))
        longitudinal = float(np.clip(action[1], -1.0, 1.0))
        # FIX (F6): keep this step's inputs for the comfort term. At this
        # point self.prev_steer is still the PREVIOUS step's steer (it is
        # overwritten below) and self._prev_accel is the previous accel.
        prev_steer = self.prev_steer
        prev_accel = self._prev_accel
        # Like an automatic transmission: with no pedal (0) the car creeps
        # forward, so random early actions still drive; braking starts where
        # throttle reaches 0 (zero_at = -1/3 for a 0.25 creep).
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
        # FIX (F6): current longitudinal acceleration for the jerk term.
        accel = self._longitudinal_accel(perceived[0])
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
            # Remember the control of the junction being approached; inside a
            # junction the observed one can be the next junction's (v20), which
            # must not replace the one judged at this junction's entry.
            if wp is None or not wp.is_junction:
                self._latched_control = rule_ctrl
            # FIX (F1): waiting is legitimate whenever the next control
            # ahead is red/yellow/stop within view (CONTROL_VIEW_M = 50 m),
            # not only within light_wait_m (15 m) / stop_free_m. The old
            # cliff turned a legal wait 16 m back from a red into a -30
            # stuck termination; the logs show stuck fails at red@15.2-17.6 m.
            # Positioning is still enforced by the reward (graded stand
            # penalty + target speed), just not by termination.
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
        if (self.approach_penalty and self.traffic_rules
                and rule_ctrl is not None and rule_ctrl[0] == "red"
                and rule_ctrl[1] > 0.0):
            allowed = math.sqrt(2.0 * APPROACH_DECEL_MPS2 * rule_ctrl[1])
            excess = max(0.0, speed / 3.6 - allowed)
            approach_cost = APPROACH_PENALTY * excess * self.step_scale

        # Waiting behind a car or pedestrian close ahead is fine too, whatever
        # its speed (not a parked car, which has to be driven around).
        front = self._front
        if front is not None and front[2] and front[0] <= QUEUE_GAP_M:
            waiting_ok = True

        # Diagnostics only: where the car comes to rest in front of a red or
        # yellow light (distance to its line), for diag/red_stop_* in the log.
        stopped = speed < STOP_SPEED_KMH
        if (stopped and not self._was_stopped and control is not None
                and control[0] in ("red", "yellow") and control[1] <= CONTROL_VIEW_M):
            self._diag["red_stops"] += 1
            self._diag["red_stop_dist_sum"] += float(control[1])
            if wp is not None and wp.is_junction:
                self._diag["red_stops_in_junction"] += 1
        self._was_stopped = stopped

        # v21b: reward the stop itself, once per light/sign per episode: a full
        # stop close to a red light's line (outside junctions), or the legal
        # full stop at a stop sign (when _stopped_sign is set above).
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
        if self.crawl_penalty and speed < MIN_SPEED_KMH and not waiting_ok:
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
        illegal_crossing = illegal_by_map or (
            self.solidsolid_touch_penalty and "SolidSolid" in sensor_marks)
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

        distance_to_goal = self._distance2d(location, self.goal_location)
        reached_goal = (
            status["on_route"] and distance_to_goal <= 5.0
            and self.route_total - self.route_s <= 12.0
        )
        # FIX: the reward computation lives in _reward_parts() (same file) so
        # it can be unit-tested without a CARLA server; step() only stages
        # its inputs here. See _reward_parts() for the per-fix comments.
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
        self._last_parts = parts  # diagnostics only (per-step reward terms)
        for name, value in parts.items():
            self._episode_parts[name] = self._episode_parts.get(name, 0.0) + value
        terminated = reason is not None
        truncated = bool(self.steps >= self.max_steps and not terminated)
        if truncated:
            reason = "time_limit"
        if reason in ("collision", "off_road", "wrong_road", "wrong_way",
                      "red_light", "stop_sign", "stuck"):
            # Every [fail] line: the control ahead with its distance to the
            # stop line and how long the light has been in its current state
            # ("?" = unchanged since the env started).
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
                # red_seen: how long the car saw this light red before
                # entering, and its distance to the line when it first did.
                extra += (" red_seen=none" if red_info is None else
                          f" red_seen={(self.steps - red_info[1]) * self.dt:.1f}s"
                          f" red_seen_from={red_info[2]:.1f}m")
            if reason == "stuck":
                front = self._front
                extra += (" front=none" if front is None else
                          f" front={'moving' if front[2] else 'static'}@{front[0]:.1f}m")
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
