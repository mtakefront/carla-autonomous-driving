#!/bin/bash
# Wait until a run has finished, then move its outputs into results/<name>/ (repository root)
# (noisy runs too: results/<name>_noise/): model(s), .log, .jsonl, checkpoints/.
# usage: move_to_results.sh <name>      e.g. traffic_mlp, no_rule_mlp_noise
n=$1; cd "$(dirname "${BASH_SOURCE[0]}")/../carla-rl"
until grep -q "Training completed\|stopped early" $n.log 2>/dev/null; do sleep 30; done
sleep 30   # let the final save and exit finish
d=../results/$n
mkdir -p $d
for f in ${n}_[0-9]*k-*k.pt $n.log ${n}_[0-9]*k-*k.log $n.jsonl; do [ -e "$f" ] && mv "$f" $d/; done
[ -d checkpoints/$n ] && mv checkpoints/$n $d/checkpoints
echo "$(date +%H:%M) moved $n -> $d: $(ls $d | tr '\n' ' ')"
