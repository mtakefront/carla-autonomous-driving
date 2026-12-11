#!/usr/bin/env python3
import argparse
import csv
import math
import os
import random
from collections import Counter, defaultdict, deque

import numpy as np
import torch

import carla_env
from train_v21i import ActorCritic, RunningMeanStd

MODES = {
    "no_rule":      dict(traffic=0, pedestrians=0, rules=False),
    "only_rule":    dict(traffic=0, pedestrians=0, rules=True),
    "full_traffic": dict(traffic=15, pedestrians=20, rules=True),
}
NON_FAILURES = (None, "goal", "time_limit")


# loads the .pt file and builds the right network (mlp, stacked or lstm)
def load_policy(model_path, obs_dim, act_dim=2, stacked=False, lstm=False):
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    if stacked:
        from train_v21i_stacked import N_FRAMES, StackedAttentionActorCritic
        frame_dim = obs_dim // N_FRAMES
        policy = StackedAttentionActorCritic(frame_dim, N_FRAMES, act_dim)
    elif lstm:
        from train_v21i_lstm import LSTMActorCritic
        policy = LSTMActorCritic(obs_dim, act_dim)
    else:
        policy = ActorCritic(obs_dim, act_dim)
    policy.load_state_dict(ckpt["model"])
    policy.eval()
    normalizer = RunningMeanStd((obs_dim,))
    rms = ckpt["obs_rms"]
    normalizer.mean = np.asarray(rms["mean"], dtype=np.float64)
    normalizer.var = np.asarray(rms["var"], dtype=np.float64)
    normalizer.count = float(rms["count"])
    return policy, normalizer, ckpt


# deterministic action of the mlp policy
def mean_action(policy, obs_n):
    with torch.no_grad():
        obs_t = torch.as_tensor(obs_n)
        if hasattr(policy, "deterministic_action"):
            mean = policy.deterministic_action(obs_t)
        else:
            mean = policy.action_mean(policy.actor(obs_t))
    return np.clip(mean.numpy(), -1.0, 1.0)


# runs the episodes with fixed seeds and prints the endings
def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=sorted(MODES))
    parser.add_argument("--tag", default="",
                        help="same --tag as in training")
    parser.add_argument("--model", default=None,
                        help="default: ppo_v21i_<mode>.pt (final model file); "
                             "pass a checkpoints/.../ppo_..._<steps>.pt file to "
                             "evaluate an intermediate checkpoint")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--stacked", action="store_true",
                        help="evaluate a train_v21i_stacked.py checkpoint "
                             "(4-frame attention model; obs is stacked 4x79)")
    parser.add_argument("--lstm", action="store_true",
                        help="evaluate a train_v21i_lstm.py checkpoint "
                             "(LSTM model; hidden state carried across steps)")
    parser.add_argument("--csv", default=None,
                        help="default: eval_v21i_<mode>.csv (one row per run)")
    args = parser.parse_args()
    cfg = MODES[args.mode]
    name = f"v21i_{args.mode}" + (f"_{args.tag}" if args.tag else "")
    model_path = args.model or f"ppo_{name}.pt"
    csv_path = args.csv or f"eval_{name}.csv"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    raw_env = carla_env.CarlaEnv(
        min_route_length=60.0, traffic_vehicles=cfg["traffic"],
        pedestrians=cfg["pedestrians"], no_rendering=args.no_render,
        traffic_rules=cfg["rules"], stop_signs=True,
        obs_crossability=False, obs_accel=True,
        step_penalty=False, approach_penalty=True,
        crawl_penalty=False, creep_throttle=0.0,
        control_from_route=True, light_wait_m=15.0,
        follow_route_lanes=True, maneuver_to_entry=True,
        target_speed_reward=True,
        stop_zone_m=15.0, stop_free_m=15.0,
        stop_target_slow_m=15.0, light_target_slow_m=15.0,
        target_brake_profile=True,
        overspeed_double=True,
        stop_target_linear=True, stop_sign_kmh=2.0, go_ramp=2.5,
        stop_bonus=5.0, stop_bonus_red_m=5.0, go_bonus=5.0,
        go_ramp_start_kmh=10.0, release_on_green=True,
        stop_wait_steps=0)
    obs_dim = int(np.prod(raw_env.observation_space.shape))
    act_dim = int(np.prod(raw_env.action_space.shape))
    if args.stacked:
        from train_v21i_stacked import FRAME_DIM, N_FRAMES, FrameStack
        assert obs_dim == FRAME_DIM, f"env obs {obs_dim} != FRAME_DIM {FRAME_DIM}"
        obs_dim = N_FRAMES * FRAME_DIM
        frame_stack = FrameStack(FRAME_DIM, N_FRAMES)
    policy, normalizer, ckpt = load_policy(model_path, obs_dim, act_dim,
                                           stacked=args.stacked, lstm=args.lstm)
    print(f"model {model_path} (trained {ckpt.get('total_timesteps')} steps, "
          f"obs_dim={obs_dim}"
          + (", stacked 4-frame attention" if args.stacked else "")
          + (", LSTM" if args.lstm else "") + ")", flush=True)

    recent = deque(maxlen=20)
    junction_speed = defaultdict(list)
    connector_speed = defaultdict(list)
    failures = []
    _env_step = raw_env.step

    # wraps env.step so we keep the last 2 seconds before a failure
    def _step_with_record(action):
        out = _env_step(action)
        info = out[4]
        e = raw_env
        wp = e.prev_lane_wp
        v = e.vehicle.get_velocity()
        speed = 3.6 * math.hypot(v.x, v.y)
        cmd, _, valid = e._next_maneuver()
        man = carla_env.TURN_OPTIONS[cmd.index(1.0)].name if valid else "NONE"
        ctrl = e._control
        kind = "none" if ctrl is None else ctrl[0]
        in_j = wp is not None and wp.is_junction
        recent.append((round(speed, 1), kind,
                       None if ctrl is None else round(ctrl[1], 1),
                       in_j, round(float(action[1]), 2)))
        if in_j:
            junction_speed[(man, kind)].append(speed)
            connector_speed[(wp.road_id, man)].append(speed)
        reason = info.get("termination_reason")
        if reason not in NON_FAILURES:
            failures.append((reason, man, list(recent)))
        if reason is not None:
            recent.clear()
        return out

    raw_env.step = _step_with_record

    reasons = Counter()
    junctions = Counter()
    route_done_fracs = []
    km_driven = 0.0
    if args.lstm:
        h, c = policy.initial_state()
    try:
        obs, _ = raw_env.reset(seed=args.seed)
        cur = frame_stack.reset(obs) if args.stacked else obs
        ep = 0
        while ep < args.episodes:
            if args.lstm:
                with torch.no_grad():
                    mean, h, c = policy.deterministic_action(
                        torch.as_tensor(normalizer.normalize(cur)), h, c)
                action = np.clip(mean.numpy(), -1.0, 1.0)
            else:
                action = mean_action(policy, normalizer.normalize(cur))
            obs, _, terminated, truncated, info = raw_env.step(action)
            for maneuver, passed in info.get("maneuver_results", ()):
                junctions[(maneuver, passed)] += 1
            if terminated or truncated:
                ep += 1
                reason = info.get("termination_reason") or "unknown"
                reasons[reason] += 1
                done_m = info.get("route_progress_m", 0.0)
                total_m = done_m + info.get("route_remaining_m", 0.0)
                if total_m > 0:
                    route_done_fracs.append(done_m / total_m)
                km_driven += done_m / 1000.0
                print(f"episode {ep:3d}: {reason:10s} {done_m:5.0f}/{total_m:4.0f} m",
                      flush=True)
                if ep < args.episodes:
                    obs, _ = raw_env.reset()
                    cur = frame_stack.reset(obs) if args.stacked else obs
                    if args.lstm:
                        h, c = policy.initial_state()
            else:
                cur = frame_stack.push(obs) if args.stacked else obs
    finally:
        raw_env.close()

    n = sum(reasons.values())
    print(f"\n{n} episodes, deterministic policy, model {model_path}")
    print("endings:", ", ".join(
        f"{k} {v} ({100 * v / n:.0f}%)" for k, v in reasons.most_common()))
    for m in ("LEFT", "RIGHT", "STRAIGHT"):
        ok, fail = junctions[(m, True)], junctions[(m, False)]
        print(f"  {m:8s} passed {ok}/{ok + fail}  "
              f"{f'{100 * ok / (ok + fail):.0f}%' if ok + fail else '-'}")
    route_done = float(np.mean(route_done_fracs)) if route_done_fracs else 0.0
    print(f"\nroute done (mean): {route_done:.3f}   km driven: {km_driven:.1f}")

    print("\nspeed inside junctions (km/h) by maneuver and the next control seen there:")
    for (man, kind), sp in sorted(junction_speed.items()):
        sp = np.array(sp)
        print(f"  {man:8s} next={kind:6s} steps {len(sp):5d}  mean {sp.mean():5.1f}  "
              f"p90 {np.percentile(sp, 90):5.1f}  max {sp.max():5.1f}")
    print("\nRIGHT/LEFT turns, speed by connector road (most used first):")
    for (road, man), sp in sorted(connector_speed.items(),
                                  key=lambda kv: -len(kv[1]))[:12]:
        if man in ("LEFT", "RIGHT"):
            sp = np.array(sp)
            print(f"  connector {road:4d} {man:5s} steps {len(sp):4d}  "
                  f"mean {sp.mean():5.1f}  p90 {np.percentile(sp, 90):5.1f}")
    print(f"\nfailures ({len(failures)}): last 2 s as "
          "(speed, next control, its distance, in junction, pedal)")
    for reason, man, rec in failures:
        print(f"  {reason:10s} {man:8s}",
              " ".join(f"[{s},{k},{d},{'J' if j else '-'},{p}]"
                       for s, k, d, j, p in rec[-10:]))

    row = {
        "mode": args.mode, "tag": args.tag, "model": model_path,
        "episodes": n,
        "goal": round(reasons.get("goal", 0) / n, 4) if n else 0.0,
        "collision": round(reasons.get("collision", 0) / n, 4) if n else 0.0,
        "red_light": round(reasons.get("red_light", 0) / n, 4) if n else 0.0,
        "stop_sign": round(reasons.get("stop_sign", 0) / n, 4) if n else 0.0,
        "off_road": round(reasons.get("off_road", 0) / n, 4) if n else 0.0,
        "wrong_way": round(reasons.get("wrong_way", 0) / n, 4) if n else 0.0,
        "wrong_road": round(reasons.get("wrong_road", 0) / n, 4) if n else 0.0,
        "stuck": round(reasons.get("stuck", 0) / n, 4) if n else 0.0,
        "time_limit": round(reasons.get("time_limit", 0) / n, 4) if n else 0.0,
        "route_done": round(route_done, 4),
        "km_driven": round(km_driven, 1),
    }
    new_file = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new_file:
            w.writeheader()
        w.writerow(row)
    print(f"\nrow appended to {csv_path}")


if __name__ == "__main__":
    main()
