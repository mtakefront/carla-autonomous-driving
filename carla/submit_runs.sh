#!/bin/bash
# Submit the MLP, LSTM and stacked runs of one mode, one job at a time, each on its own node:
# every next job excludes the nodes my jobs already use (one CARLA per node, port 2000), and
# start_train_cpu_keep.sh also refuses a node whose port 2000 is taken. When a run finishes,
# move_to_results.sh moves its files to results/<name>/ (repository root).
# usage: submit_runs.sh <no_rule|only_rule|full_traffic> <time limit> [noise] [steps]
#   e.g. setsid nohup ./submit_runs.sh full_traffic 04:00:00 noise > logs/submit.out 2>&1 &
# Outputs: carla-rl/<mode>_<model>[_noise].log/.jsonl, checkpoints/<name>/, <name>_0k-<steps>k.pt
# (mode full_traffic is named "traffic").
MODE=$1; TIME=$2; NOISE=$3; STEPS=${4:-500000}
[ -n "$MODE" ] && [ -n "$TIME" ] || { echo "usage: submit_runs.sh <mode> <time> [noise] [steps]"; exit 1; }
[ -z "$NOISE" ] || [ "$NOISE" = noise ] || { echo "3rd argument must be 'noise' or empty"; exit 1; }
L="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; T="$(cd "$L/../carla-rl" && pwd)"
mkdir -p "$L/logs"   # Slurm writes the job output there (not in git)
SHORT=${MODE/full_traffic/traffic}
for m in mlp lstm stacked; do
  name=${SHORT}_${m}${NOISE:+_noise}
  # never overwrite a run that is already there
  [ -e $T/$name.log ] && { echo "$name.log exists, skipping $m"; continue; }
  if [ -n "$NOISE" ]; then cmd="python -u $L/run_with_noise.py train_$m.py"; else cmd="python -u train_$m.py"; fi
  # nodes my jobs already use: one CARLA per node
  ex=$(squeue -u $USER -h -t RUNNING,CONFIGURING -o %N | sort -u | paste -sd, -)
  j=$(sbatch --parsable --job-name=${SHORT//_/}-$m${NOISE:+-noise} --partition=short --nodes=1 --ntasks=1 \
      --cpus-per-task=4 --mem=12G --time=$TIME --constraint="haswell|broadwell|skylake_avx512|cascadelake" \
      ${ex:+--exclude=$ex} --output=$L/logs/${name}_%j.log \
      --wrap="$L/start_train_cpu_keep.sh $T/$name.log $cmd --mode $MODE --steps $STEPS --no-render")
  echo "$(date +%H:%M) submitted $name job $j exclude=$ex"
  # wait until it runs, so the next job sees (and avoids) its node
  while true; do
    st=$(squeue -j $j -h -o "%T %N")
    case "$st" in RUNNING*) echo "$(date +%H:%M) $name job $j running on ${st#RUNNING }"; break;;
                  "") echo "$(date +%H:%M) $name job $j gone"; break;; esac
    sleep 20
  done
  # in the background: move the run's files to results/ when it finishes
  setsid nohup $L/move_to_results.sh $name > $L/logs/move_$name.out 2>&1 < /dev/null &
done
echo "$(date +%H:%M) all submitted"
