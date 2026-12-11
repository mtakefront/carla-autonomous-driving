"""Training progress, one row per 10k steps, from the runs' .jsonl logs.

usage: python progress.py <name>=<last step shown> ...   e.g.  progress.py traffic_mlp=0 only_rule_lstm=200000
Prints the rows after <last step shown> (share of episodes over the last 25k steps that reached
the goal / ran a red light / collided / ran a stop sign / left the road or lane / got stuck), then
"LAST <name> <step>": the step to pass next time to see only new rows."""
import json
import sys

from runpath import jsonl

for arg in sys.argv[1:]:
    name, last = arg.split("=")
    last = int(last)
    rows = []
    try:
        for line in open(jsonl(name)):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass  # a line still being written
    except FileNotFoundError:
        continue
    shown = last
    for r in rows:
        s = int(r["total_timesteps"])
        k = s // 10000 * 10000
        if k > shown and s - k < 2100:
            g = lambda x: float(r.get("last25k/" + x, 0))
            print(f"{name} {k // 1000}k | goal {g('goal_pct'):.0f} red {g('red_light_pct'):.0f} "
                  f"coll {g('collision_pct'):.0f} stop {g('stop_sign_pct'):.0f} "
                  f"off+ww {g('off_road_pct') + g('wrong_way_pct'):.0f} stuck {g('stuck_pct'):.0f}")
            shown = k
    print(f"LAST {name} {shown}")
