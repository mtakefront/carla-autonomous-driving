"""Summary of every run (training or finished), from the runs' .jsonl logs.

usage: python summary.py [name ...]      (no names: all runs in carla-rl/ and results/)
Per run: last step; goal / red light / collision / off road+wrong lane share of episodes over
the last 25k training steps at the end; the best goal share and where it was reached; the same
four shares at 100k, 250k and 500k."""
import json
import sys

from runpath import all_runs, jsonl


def cell(r):
    """goal / red / collision / off-road+wrong-lane shares of one log row, as text."""
    g = lambda k: float(r.get("last25k/" + k, 0))
    return (f"{g('goal_pct'):.0f} / {g('red_light_pct'):.0f} / {g('collision_pct'):.0f} / "
            f"{g('off_road_pct') + g('wrong_way_pct') + g('wrong_road_pct'):.0f}")


print("run | step | goal / red / coll / off at the end | best goal | 100k ; 250k ; 500k")
for n in sys.argv[1:] or all_runs():
    rows = []
    try:
        for line in open(jsonl(n)):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    except FileNotFoundError:
        continue
    if not rows:
        print(f"{n} | -")
        continue
    at = lambda s: min(rows, key=lambda r: abs(int(r["total_timesteps"]) - s))
    last = rows[-1]
    s_last = int(last["total_timesteps"])
    ok = [r for r in rows if int(r["total_timesteps"]) >= 25000]
    best = max(ok or rows, key=lambda r: float(r.get("last25k/goal_pct", 0)))
    mids = " ; ".join(f"{k // 1000}k {cell(at(k))}" for k in (100000, 250000, 500000) if k < s_last - 5000)
    print(f"{n} | {s_last // 1000}k | {cell(last)} | "
          f"{float(best['last25k/goal_pct']):.0f}% @{int(best['total_timesteps']) // 1000}k | {mids}")
