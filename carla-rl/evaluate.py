#!/usr/bin/env python3
"""Deterministic evaluation of a trained policy (.pt checkpoint from train_mlp.py,
train_lstm.py or train_stacked.py).

Drives the same random routes for every model (episode k is reset with seed + k, the traffic
lights are put back to their initial phase) with the policy's mean action (no exploration
noise), in the training environment of the mode (carla_env.make_env). By default 30 episodes
in Town10 (the training map) and 10 each in Town01 and Town02, two maps the model has never
seen (the other CARLA maps are left out: their map files lack most stop signs, so the env
would not see them). Prints how each episode ended, the pass rate per junction maneuver,
speeds inside junctions, the last 2 s before every failure and a breakdown of the
collisions, and appends to two CSV files (below).

  cd carla-rl
  python evaluate.py --mode only_rule --no-render                 # MLP: newest ../results/only_rule_mlp/*.pt
  python evaluate.py --mode full_traffic --stacked --no-render    # stacked model
  python evaluate.py --mode only_rule --lstm --tag noise --no-render   # LSTM trained with sensor noise
  python evaluate.py --mode only_rule --model ../results/only_rule_mlp/checkpoints/only_rule_mlp_491520.pt --no-render
  python evaluate.py --mode only_rule --towns Town10HD:50 --no-render   # only Town10, 50 episodes
  python evaluate.py --mode only_rule --towns Town10HD:3 --video      # mp4 per episode (GPU job)

Two CSV files (appended to, one header):
  ../results/<name>/eval_<name>.csv, one row per town of an evaluation run and, with more
    than one town, an "all" row (all towns together): mode, tag, model, obs_noise,
    imperfect_traffic, town, episodes; the share of episodes per ending (goal, collision,
    red_light, ...) and per kind of collision (coll_vehicle / coll_walker / coll_static,
    coll_front / coll_rear / coll_side); pass_left / pass_right / pass_straight (share of
    junctions passed per maneuver); route_done (mean fraction of the route), km_driven,
    mean_speed_kmh, mean_episode_s, mean_goal_time_s, mean_return, lane_offset_m (mean
    distance from the lane center); red_stops_per_ep and red_stop_dist_m (where the car
    stops for a red), stop/go bonuses per episode, illegal_crossings_per_km; steer_rate and
    jerk_mps3 (comfort).
  ../results/<name>/eval_<name>_episodes.csv, one row per episode: its town, ending, route and
    distance driven, time, return, mean speed, distance from the lane center, comfort, what it
    hit and from which side, red stops, bonuses and illegal line crossings.
"""
import argparse
import csv
import glob
import math
import os
import queue
import random
import re
import shutil
import subprocess
from collections import Counter, defaultdict, deque

import carla
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import carla_env
import spawn_vehicle
from train_mlp import ActorCritic, RunningMeanStd, run_name

# True: evaluate WITH observation noise (carla_env NOISE_*). A model trained with noise
# is found with --tag noise (its files are <mode>_<model>_noise_...).
OBS_NOISE = False
# True: evaluate in imperfect traffic (carla_env IMP_*: other cars sometimes run a red light,
# drive above the limit or change lanes; some pedestrians cross anywhere or run). Only
# matters in full_traffic. A model trained with it is found with --tag imperfect.
IMPERFECT_TRAFFIC = False
# Endings that are not failures (time_limit: the route was not finished, but nothing went wrong).
NON_FAILURES = (None, "goal", "time_limit")
# --video: chase camera 6 m behind and 3 m above the car (as live_view.py), 10 frames/s.
VIDEO_SIZE = (1280, 720)
FFMPEG_FALLBACK = "/shared/EL9/explorer/FFmpeg/7.1.1/bin/ffmpeg"  # Explorer's FFmpeg module


def load_policy(model_path, act_dim=2, stacked=False, lstm=False):
    """Load a train_mlp.py (or train_stacked.py / train_lstm.py)
    .pt checkpoint: policy weights + obs normalizer. The input size comes from the
    normalizer: 79, or 316 for a stacked checkpoint (the attention model over 4x79 frames).
    """
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    rms = ckpt["obs_rms"]
    obs_dim = len(rms["mean"])
    if stacked:
        from train_stacked import N_FRAMES, StackedAttentionActorCritic
        frame_dim = obs_dim // N_FRAMES
        policy = StackedAttentionActorCritic(frame_dim, N_FRAMES, act_dim)
    elif lstm:
        from train_lstm import LSTMActorCritic
        policy = LSTMActorCritic(obs_dim, act_dim)
    else:
        policy = ActorCritic(obs_dim, act_dim)
    policy.load_state_dict(ckpt["model"])
    policy.eval()
    normalizer = RunningMeanStd((obs_dim,))
    normalizer.mean = np.asarray(rms["mean"], dtype=np.float64)
    normalizer.var = np.asarray(rms["var"], dtype=np.float64)
    normalizer.count = float(rms["count"])
    return policy, normalizer, ckpt


def mean_action(policy, obs_n):
    """Deterministic action: the Gaussian policy's mean, clipped to [-1, 1]."""
    with torch.no_grad():
        obs_t = torch.as_tensor(obs_n)
        if hasattr(policy, "deterministic_action"):
            mean = policy.deterministic_action(obs_t)
        else:
            mean = policy.action_mean(policy.actor(obs_t))
    return np.clip(mean.numpy(), -1.0, 1.0)


def parse_args():
    """Command-line options."""
    parser = argparse.ArgumentParser(description="Deterministic evaluation of a trained policy.")
    parser.add_argument("--mode", required=True, choices=sorted(carla_env.MODES))
    parser.add_argument("--tag", default="",
                        help="the run's name suffix, as in training (e.g. noise)")
    parser.add_argument("--model", default=None,
                        help="default: the newest <name>_<start>k-<end>k.pt in ../results/<name>/ "
                             "(or here); pass a checkpoints/<name>_<step>.pt file for an "
                             "intermediate checkpoint")
    parser.add_argument("--towns", default="Town10HD:30,Town01:10,Town02:10",
                        help="maps driven one after the other, each as <map>:<episodes> "
                             "(default: %(default)s)")
    parser.add_argument("--seed", type=int, default=12345,
                        help="episode k uses seed + k (the same routes for every model)")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--video", action="store_true",
                        help="an mp4 per episode in ../results/<name>/videos/ (needs a CARLA "
                             "that renders: GPU job, not with --no-render)")
    parser.add_argument("--stacked", action="store_true",
                        help="evaluate a train_stacked.py checkpoint "
                             "(4-frame attention model; obs is stacked 4x79)")
    parser.add_argument("--lstm", action="store_true",
                        help="evaluate a train_lstm.py checkpoint "
                             "(LSTM model; hidden state carried across steps)")
    parser.add_argument("--csv", default=None,
                        help="default: ../results/<name>/eval_<name>.csv (one row per town)")
    parser.add_argument("--episodes-csv", default=None,
                        help="default: ../results/<name>/eval_<name>_episodes.csv "
                             "(one row per episode)")
    args = parser.parse_args()
    if args.video and args.no_render:
        parser.error("--video needs rendering: leave out --no-render")
    return args


def find_model(name, model_arg):
    """(model file, run folder) of the run <name>: --model if given, else the newest
    <name>_<start>k-<end>k.pt in ../results/<name>/ (finished runs) or in this folder. Only
    files of exactly this name count (not <name>_noise_...)."""
    run_dir = f"../results/{name}" if os.path.isdir(f"../results/{name}") else "."
    if model_arg is not None:
        return model_arg, run_dir
    files = glob.glob(f"{run_dir}/{name}_*k-*k.pt") + glob.glob(f"{name}_*k-*k.pt")
    found = sorted((p for p in files
                    if re.fullmatch(rf"{re.escape(name)}_\d+k-\d+k\.pt", os.path.basename(p))),
                   key=os.path.getmtime)
    return (found[-1] if found else f"{name}.pt"), run_dir


class FailureRecorder:
    """What the car saw and did, step by step (kept for the last 2 s), for the failure lines,
    and its speeds inside junctions by maneuver and by connector road."""

    def __init__(self):
        self.recent = deque(maxlen=20)
        self.junction_speed = defaultdict(list)
        self.connector_speed = defaultdict(list)
        self.failures = []  # (reason, maneuver, last steps, collision info)

    def record(self, env, action, info):
        """Called after every env.step(action) with its info."""
        wp = env.prev_lane_wp
        v = env.vehicle.get_velocity()
        speed = 3.6 * math.hypot(v.x, v.y)
        cmd, _, valid = env._next_maneuver()
        man = carla_env.TURN_OPTIONS[cmd.index(1.0)].name if valid else "NONE"
        ctrl = env._control
        kind = "none" if ctrl is None else ctrl[0]
        in_j = wp is not None and wp.is_junction
        self.recent.append((round(speed, 1), kind,
                            None if ctrl is None else round(ctrl[1], 1),
                            in_j, round(float(action[1]), 2)))
        if in_j:
            self.junction_speed[(man, kind)].append(speed)
            self.connector_speed[(wp.road_id, man)].append(speed)
        reason = info.get("termination_reason")
        if reason not in NON_FAILURES:
            self.failures.append((reason, man, list(self.recent), info.get("collision")))
        if reason is not None:
            self.recent.clear()


class EpisodeStats:
    """Running sums of one episode: return, speed, distance from the lane center, steering
    and acceleration changes."""

    def __init__(self):
        self.steps, self.ret, self.speed_sum, self.offset_sum = 0, 0.0, 0.0, 0.0
        self.steer_change_sum, self.accel_change_sum = 0.0, 0.0
        self.prev_steer, self.prev_accel = None, None

    def add_step(self, env, action, reward):
        """Adds one step (after env.step): reward, speed, distance from the lane center (true
        value, the one the observation shows before noise), steering and acceleration changes."""
        v = env.vehicle.get_velocity()
        offset, _ = env._offset_obs(env.vehicle.get_transform(), env.prev_lane_wp)
        accel = env._prev_accel  # this step's longitudinal acceleration (set by the reward)
        self.steps += 1
        self.ret += reward
        self.speed_sum += 3.6 * math.hypot(v.x, v.y)
        self.offset_sum += abs(offset)
        if self.prev_steer is not None:
            self.steer_change_sum += abs(float(action[0]) - self.prev_steer)
            self.accel_change_sum += abs(accel - self.prev_accel)
        self.prev_steer, self.prev_accel = float(action[0]), accel

    def episode_row(self, number, info, dt):
        """One row of the per-episode CSV, from the sums and the episode's last info."""
        done_m = info.get("route_progress_m", 0.0)
        diag = info.get("diagnostics") or {}
        coll = info.get("collision") or {}
        red_stops = diag.get("red_stops", 0)
        changes = max(self.steps - 1, 1)  # steering / acceleration changes
        steps = max(self.steps, 1)
        return {
            "episode": number,
            "reason": info.get("termination_reason") or "unknown",
            "route_m": round(done_m + info.get("route_remaining_m", 0.0), 1),
            "done_m": round(done_m, 1),
            "steps": self.steps,
            "time_s": round(self.steps * dt, 1),
            "return": round(self.ret, 1),
            "mean_speed_kmh": round(self.speed_sum / steps, 1),
            "lane_offset_m": round(self.offset_sum / steps, 3),           # mean |offset|
            "steer_rate": round(self.steer_change_sum / changes, 4),      # |steer change|/step
            "jerk_mps3": round(self.accel_change_sum / changes / dt, 2),  # |accel change|/s
            "coll_what": coll.get("what", ""),
            "coll_side": coll.get("side", ""),
            "coll_type": coll.get("type", ""),
            "red_stops": red_stops,
            "red_stop_dist_m": (round(diag.get("red_stop_dist_sum", 0.0) / red_stops, 1)
                                if red_stops else ""),
            "stop_bonus_red": diag.get("stop_bonus_red", 0),
            "stop_bonus_sign": diag.get("stop_bonus_sign", 0),
            "go_bonus": diag.get("go_bonus", 0),
            "illegal_crossings": diag.get("illegal_steps", 0),
            "illegal_lane_changes": diag.get("illegal_map", 0),
        }


class VideoRecorder:
    """--video: the chase camera's view of every episode, one mp4 file per episode
    (<folder>/<town>_ep<k>_<ending>.mp4) with the speed, the next light or sign and the
    action written on top. Needs a CARLA that renders (a GPU job: under -nullrhi a camera
    crashes CARLA)."""

    def __init__(self, env, folder, town):
        self.world, self.folder, self.town = env.world, folder, town
        self.ffmpeg = shutil.which("ffmpeg") or FFMPEG_FALLBACK
        os.makedirs(folder, exist_ok=True)
        bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(VIDEO_SIZE[0]))
        bp.set_attribute("image_size_y", str(VIDEO_SIZE[1]))
        bp.set_attribute("fov", "90")
        self.camera = self.world.spawn_actor(
            bp, carla.Transform(carla.Location(x=-6.0, z=3.0), carla.Rotation(pitch=-10.0)),
            attach_to=env.vehicle)
        self.frames = queue.Queue()  # filled by the camera's thread, one image per tick
        self.camera.listen(self.frames.put)
        try:
            self.font = ImageFont.load_default(size=22)
        except TypeError:  # Pillow < 10.1 has one fixed-size default font
            self.font = ImageFont.load_default()
        self.proc, self.first_frame = None, 0

    def start(self):
        """Opens the video of a new episode (right after env.reset): an ffmpeg process that
        encodes the raw frames it is given to H.264."""
        self.first_frame = self.world.get_snapshot().frame + 1  # not the settling ticks
        env = dict(os.environ)
        lib = os.path.join(os.path.dirname(os.path.dirname(self.ffmpeg)), "lib")
        env["LD_LIBRARY_PATH"] = lib + ":" + env.get("LD_LIBRARY_PATH", "")
        self.tmp_path = os.path.join(self.folder, f"{self.town}_recording.mp4")
        self.proc = subprocess.Popen(
            [self.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{VIDEO_SIZE[0]}x{VIDEO_SIZE[1]}", "-r", str(round(1.0 / carla_env.DT)),
             "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
             "-pix_fmt", "yuv420p", self.tmp_path], stdin=subprocess.PIPE, env=env)

    def add_frame(self, env, episode, action):
        """Writes the camera image of the step just taken, with a bar on top: town, episode,
        speed, the next light or sign and its distance, and the action."""
        v = env.vehicle.get_velocity()
        ctrl = env._control
        text = (f"{self.town}  episode {episode}  {3.6 * math.hypot(v.x, v.y):5.1f} km/h  "
                f"next: {'none' if ctrl is None else f'{ctrl[0]} {ctrl[1]:.0f} m'}  "
                f"steer {action[0]:+.2f}  pedal {action[1]:+.2f}")
        last = self.world.get_snapshot().frame
        while True:  # skip older images (the settling ticks after a reset)
            image = self.frames.get(timeout=20.0)
            if image.frame >= max(last, self.first_frame):
                break
        img = Image.frombytes("RGBA", (image.width, image.height), bytes(image.raw_data),
                              "raw", "BGRA").convert("RGB")
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, VIDEO_SIZE[0], 36), fill=(0, 0, 0))
        draw.text((12, 7), text, fill=(255, 255, 255), font=self.font)
        self.proc.stdin.write(img.tobytes())

    def finish(self, number, reason):
        """Closes the episode's video and names it after the town, episode and ending."""
        self.proc.stdin.close()
        self.proc.wait()
        self.proc = None
        path = os.path.join(self.folder, f"{self.town}_ep{number:02d}_{reason}.mp4")
        os.replace(self.tmp_path, path)
        print(f"  video: {path}", flush=True)

    def close(self):
        """Stops an unfinished video and removes the camera (after env.close: in synchronous
        mode CARLA only destroys actors while someone ticks)."""
        if self.proc is not None:  # stopped mid-episode: keep the part as *_unfinished.mp4
            self.proc.kill()
            self.proc = None
            os.replace(self.tmp_path, self.tmp_path.replace("_recording", "_unfinished"))
        self.camera.stop()
        self.camera.destroy()


def run_episodes(env, n_episodes, policy, normalizer, args, recorder, frame_stack=None,
                 video=None):
    """Drives n_episodes episodes in env's map with the policy's mean action (and records
    them if video is a VideoRecorder). Returns one dict per episode (see episode_row) and the
    junction results (Counter of (maneuver, passed))."""
    episodes, junctions = [], Counter()
    for k in range(n_episodes):
        # Episode k starts with reset(seed=args.seed + k): its route depends only on k, not on
        # how long the earlier episodes were (noise and traffic draw from the same generator).
        # The traffic lights run on from the start of CARLA, so they are put back to their
        # initial phase too. Every model, with or without noise, meets the same routes and lights.
        env.world.reset_all_traffic_lights()
        obs, _ = env.reset(seed=args.seed + k)
        cur = frame_stack.reset(obs) if frame_stack else obs  # the policy's input
        if args.lstm:
            h, c = policy.initial_state()  # the hidden state is carried through the episode
        ep = EpisodeStats()
        if video:
            video.start()
        done = False
        while not done:
            if args.lstm:
                with torch.no_grad():
                    mean, h, c = policy.deterministic_action(
                        torch.as_tensor(normalizer.normalize(cur)), h, c)
                action = np.clip(mean.numpy().reshape(-1), -1.0, 1.0)  # LSTM output: (1, 2)
            else:
                action = mean_action(policy, normalizer.normalize(cur))
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            cur = frame_stack.push(obs) if frame_stack else obs
            recorder.record(env, action, info)
            ep.add_step(env, action, reward)
            for maneuver, passed in info.get("maneuver_results", ()):
                junctions[(maneuver, passed)] += 1
            if video:
                video.add_frame(env, k + 1, action)
        row = ep.episode_row(k + 1, info, env.dt)
        episodes.append(row)
        hit = f"  hit {row['coll_what']} ({row['coll_side']})" if row["coll_what"] else ""
        print(f"episode {k + 1:3d}: {row['reason']:10s} "
              f"{row['done_m']:5.0f}/{row['route_m']:4.0f} m  {row['time_s']:5.1f} s  "
              f"{row['mean_speed_kmh']:4.1f} km/h{hit}", flush=True)
        if video:
            video.finish(k + 1, row["reason"])
    return episodes, junctions


def summarize(episodes, junctions):
    """The run's summary (the CSV row without mode/model): shares of episodes per ending and
    per collision kind, junction pass rates, route done, km, speed, times, return, lane
    keeping, rule behaviour and comfort."""
    n = len(episodes)
    steps = sum(e["steps"] for e in episodes)
    km = sum(e["done_m"] for e in episodes) / 1000.0
    red_stops = sum(e["red_stops"] for e in episodes)

    def share(pred):
        """Share of the episodes for which pred(episode) holds."""
        return round(sum(1 for e in episodes if pred(e)) / n, 4) if n else 0.0

    def per_episode(key, rows=episodes, digits=2):
        """Mean of key over rows (episodes)."""
        return round(float(np.mean([e[key] for e in rows])), digits) if rows else ""

    def per_step(key, digits):
        """Mean of key weighted by the episodes' steps: the mean over all driven steps (a long
        wait at a red counts as slow driving)."""
        return round(sum(e[key] * e["steps"] for e in episodes) / steps, digits) if steps else ""

    def per(total, unit):
        """total / unit (per episode, per km), or "" if unit is 0."""
        return round(total / unit, 2) if unit else ""

    out = {"episodes": n}
    for reason in ("goal", "collision", "red_light", "stop_sign", "off_road", "wrong_way",
                   "wrong_road", "stuck", "time_limit"):
        out[reason] = share(lambda e, r=reason: e["reason"] == r)
    for what in ("vehicle", "walker", "static"):
        out[f"coll_{what}"] = share(lambda e, w=what: e["coll_what"] == w)
    for side in ("front", "rear"):
        out[f"coll_{side}"] = share(lambda e, sd=side: e["coll_side"] == sd)
    out["coll_side"] = share(lambda e: e["coll_side"] in ("left", "right"))
    for m in ("LEFT", "RIGHT", "STRAIGHT"):  # share of junctions passed per maneuver
        ok, fail = junctions[(m, True)], junctions[(m, False)]
        out[f"pass_{m.lower()}"] = round(ok / (ok + fail), 4) if ok + fail else ""
    done = [e["done_m"] / e["route_m"] for e in episodes if e["route_m"] > 0]
    red_dist = sum(e["red_stop_dist_m"] * e["red_stops"] for e in episodes if e["red_stops"])
    out.update({
        "route_done": round(float(np.mean(done)), 4) if done else 0.0,
        "km_driven": round(km, 2),
        "mean_speed_kmh": per_step("mean_speed_kmh", 1),
        "mean_episode_s": per_episode("time_s"),
        "mean_goal_time_s": per_episode("time_s", [e for e in episodes if e["reason"] == "goal"]),
        "mean_return": per_episode("return"),
        "lane_offset_m": per_step("lane_offset_m", 3),
        "red_stops_per_ep": per(red_stops, n),
        "red_stop_dist_m": round(red_dist / red_stops, 1) if red_stops else "",
        "stop_bonus_per_ep": per(sum(e["stop_bonus_red"] + e["stop_bonus_sign"]
                                     for e in episodes), n),
        "go_bonus_per_ep": per(sum(e["go_bonus"] for e in episodes), n),
        "illegal_crossings_per_km": per(sum(e["illegal_crossings"] for e in episodes), km),
        "steer_rate": per_step("steer_rate", 4),
        "jerk_mps3": per_step("jerk_mps3", 2),
    })
    return out


def print_report(model_path, summary, episodes, junctions, recorder):
    """Endings, collisions, driving, rules and comfort, junction pass rates, speeds in junctions
    and the failures with their last 2 s."""
    n = summary["episodes"]
    reasons = Counter(e["reason"] for e in episodes)
    print(f"\n{n} episodes, deterministic policy, model {model_path}")
    print("endings:", ", ".join(
        f"{k} {v} ({100 * v / n:.0f}%)" for k, v in reasons.most_common()))
    for m in ("LEFT", "RIGHT", "STRAIGHT"):
        ok, fail, rate = junctions[(m, True)], junctions[(m, False)], summary[f"pass_{m.lower()}"]
        print(f"  {m:8s} passed {ok}/{ok + fail}  {f'{100 * rate:.0f}%' if rate != '' else '-'}")
    sm = summary  # short name for the lines below
    print(f"\nroute done (mean): {sm['route_done']:.3f}   km driven: {sm['km_driven']:.1f}")
    print(f"driving: mean speed {sm['mean_speed_kmh']} km/h, episode {sm['mean_episode_s']} s, "
          f"time to goal {sm['mean_goal_time_s']} s, return {sm['mean_return']}, "
          f"distance from the lane center {sm['lane_offset_m']} m")
    print(f"rules: red-light stops {sm['red_stops_per_ep']}/episode at {sm['red_stop_dist_m']} m "
          f"from the line, stop bonuses {sm['stop_bonus_per_ep']}/episode, go bonuses "
          f"{sm['go_bonus_per_ep']}/episode, "
          f"illegal line crossings {sm['illegal_crossings_per_km']}/km")
    print(f"comfort: |steering change| {sm['steer_rate']} per step, jerk {sm['jerk_mps3']} m/s^3")

    # Speeds in junctions show turns taken too fast and slowing for a light inside them.
    print("\nspeed inside junctions (km/h) by maneuver and the next control seen there:")
    for (man, kind), sp in sorted(recorder.junction_speed.items()):
        sp = np.array(sp)
        print(f"  {man:8s} next={kind:6s} steps {len(sp):5d}  mean {sp.mean():5.1f}  "
              f"p90 {np.percentile(sp, 90):5.1f}  max {sp.max():5.1f}")
    print("\nRIGHT/LEFT turns, speed by connector road (most used first):")
    for (road, man), sp in sorted(recorder.connector_speed.items(),
                                  key=lambda kv: -len(kv[1]))[:12]:
        if man in ("LEFT", "RIGHT"):
            sp = np.array(sp)
            print(f"  connector {road:4d} {man:5s} steps {len(sp):4d}  "
                  f"mean {sp.mean():5.1f}  p90 {np.percentile(sp, 90):5.1f}")
    print(f"\nfailures ({len(recorder.failures)}): last 2 s as "
          "(speed, next control, its distance, in junction, pedal)")
    for reason, man, rec, ci in recorder.failures:
        hit = (f" hit={ci['what']}:{ci['type']} side={ci['side']} impulse={ci['impulse']:.0f}"
               f" other={ci['other_speed_kmh']:.0f}km/h") if ci else ""
        print(f"  {reason:10s} {man:8s}{hit}",
              " ".join(f"[{s},{k},{d},{'J' if j else '-'},{p}]"
                       for s, k, d, j, p in rec[-10:]))
    colls = [ci for r, _, _, ci in recorder.failures if r == "collision" and ci]
    if colls:
        what = dict(Counter(c["what"] for c in colls))
        side = dict(Counter(c["side"] for c in colls))
        both = dict(Counter(f"{c['what']}-{c['side']}" for c in colls))
        print(f"\ncollisions ({len(colls)}): by what {what} | by side {side} | by what+side {both}")
        print(f"  types hit: {dict(Counter(c['type'] for c in colls).most_common(8))}")


def append_csv(path, rows):
    """Appends rows (dicts with the same keys) to a CSV file, with a header if it is new."""
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new_file:
            w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} row(s) appended to {path}")


def load_town(town):
    """Loads <town> in CARLA unless it is already loaded (Town10HD matches the loaded
    Town10HD_Opt) and spawns the hero car there (loading a map removes all actors). Returns
    the loaded map's name."""
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(180.0)  # loading a map takes up to a minute or two
    current = client.get_world().get_map().name.split("/")[-1]
    if current.startswith(town):
        return current
    print(f"\nloading {town} ...", flush=True)
    client.load_world(town)
    spawn_vehicle.main()
    return client.get_world().get_map().name.split("/")[-1]


def main():
    """Evaluates one model (see the module docstring) and appends its CSV rows."""
    torch.set_num_threads(1)
    args = parse_args()
    # the trainers' name: <mode>_<mlp|lstm|stacked>[_tag]; the model is <name>_<start>k-<end>k.pt
    model = "lstm" if args.lstm else "stacked" if args.stacked else "mlp"
    name = run_name(args.mode, model, tag=args.tag)
    model_path, run_dir = find_model(name, args.model)
    csv_path = args.csv or os.path.join(run_dir, f"eval_{name}.csv")
    episodes_csv = args.episodes_csv or os.path.join(run_dir, f"eval_{name}_episodes.csv")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # The policy's input: the env's 79 values, or the last 4 of them for a stacked model.
    policy, normalizer, ckpt = load_policy(model_path, stacked=args.stacked, lstm=args.lstm)
    obs_dim = len(normalizer.mean)
    frame_stack = None
    if args.stacked:
        from train_stacked import FRAME_DIM, N_FRAMES, FrameStack
        frame_stack = FrameStack(FRAME_DIM, N_FRAMES)
    carla_env.OBS_NOISE = OBS_NOISE
    carla_env.IMPERFECT_TRAFFIC = IMPERFECT_TRAFFIC
    print(f"observation noise: {'ON' if OBS_NOISE else 'off'}, "
          f"imperfect traffic: {'ON' if IMPERFECT_TRAFFIC else 'off'}", flush=True)
    print(f"model {model_path} (trained {ckpt.get('total_timesteps')} steps, "
          f"obs_dim={obs_dim}"
          + (", stacked 4-frame attention" if args.stacked else "")
          + (", LSTM" if args.lstm else "") + ")", flush=True)

    # One town after the other, each in the training environment of the mode; the map that
    # was loaded before (Town10) is loaded again at the end.
    towns = [(t.split(":")[0], int(t.split(":")[1])) for t in args.towns.split(",")]
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(20.0)
    start_map = client.get_world().get_map().name.split("/")[-1]
    run_info = {"mode": args.mode, "tag": args.tag, "model": model_path, "obs_noise": OBS_NOISE,
                "imperfect_traffic": IMPERFECT_TRAFFIC}
    rows, all_episodes, all_junctions = [], [], Counter()
    try:
        for town, n_episodes in towns:
            load_town(town)
            env = carla_env.make_env(args.mode, no_render=args.no_render)
            town = env.map.name.split("/")[-1]
            env_dim = env.observation_space.shape[0] * (N_FRAMES if args.stacked else 1)
            assert env_dim == obs_dim, f"env gives {env_dim} values, the model expects {obs_dim}"
            print(f"\n=== {town}: {n_episodes} episodes", flush=True)
            recorder = FailureRecorder()
            video = (VideoRecorder(env, os.path.join(run_dir, "videos"), town)
                     if args.video else None)
            try:
                episodes, junctions = run_episodes(env, n_episodes, policy, normalizer, args,
                                                   recorder, frame_stack, video)
            finally:
                env.close()
                if video:
                    video.close()
            summary = summarize(episodes, junctions)
            print_report(f"{model_path} in {town}", summary, episodes, junctions, recorder)
            rows.append({**run_info, "town": town, **summary})
            all_episodes += [{"town": town, **e} for e in episodes]
            all_junctions += junctions
    finally:
        load_town(start_map)
    if len(towns) > 1:
        # all towns together, and a short table of the towns
        rows.append({**run_info, "town": "all", **summarize(all_episodes, all_junctions)})
        print("\n" + f"{'town':14s} {'goal':>6s} {'collision':>9s} {'red_light':>9s} "
              f"{'route_done':>10s} {'km':>6s}")
        for r in rows:
            print(f"{r['town']:14s} {r['goal']:6.2f} {r['collision']:9.2f} {r['red_light']:9.2f} "
                  f"{r['route_done']:10.3f} {r['km_driven']:6.1f}")
    print()
    append_csv(csv_path, rows)
    append_csv(episodes_csv, [{**run_info, **e} for e in all_episodes])


if __name__ == "__main__":
    main()
