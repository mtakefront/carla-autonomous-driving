# ppo policy comparison: mlp vs lstm vs stacked (full_traffic)

ppo written by hand in torch (no stable baselines). three policies with the same env and reward:

- `code/train_v21i.py` mlp
- `code/train_v21i_lstm.py` lstm
- `code/train_v21i_stacked.py` last 4 frames + attention
- `code/evaluate_fixed.py` deterministic test on fixed routes
- `code/carla_env.py` the env (79 obs, steer + pedal)

## how to run

needs `hero.py`, `spawn_vehicle.py` and `agents/` from `carla-rl/` on the python path, and a hero car in the world.

```
python spawn_vehicle.py
python train_v21i.py --mode full_traffic --steps 500000 --seed 42 --tag traffic --no-render
python evaluate_fixed.py --mode full_traffic --tag traffic --model <file.pt> --episodes 100 --no-render   # add --lstm or --stacked
```

for the lstm test the action has to be reshaped to (2,) (`deterministic_action` gives (1, 2)), otherwise evaluate_fixed.py crashes.

## weights

`weights/{mlp,lstm,stacked}/*_500000.pt`, 500k steps, full_traffic (15 cars, 20 pedestrians), seed 42, trained on explorer (cpu, carla 0.9.16).
each file has `model`, `optimizer`, `obs_rms` (obs normalizer, needed), `total_timesteps`. check with `sha256sum -c SHA256SUMS`.

## results (500k, 100 fixed routes, full_traffic)

| model | goal | red light | collision | stop sign | off road | wrong way | stuck | route done | km |
|---|---|---|---|---|---|---|---|---|---|
| mlp | 46% | 35% | 9% | 8% | 2% | 0% | 0% | 68% | 22.5 |
| lstm | 26% | 31% | 22% | 20% | 0% | 0% | 1% | 49% | 15.2 |
| stacked | 28% | 43% | 16% | 10% | 1% | 2% | 0% | 55% | 18.4 |

one seed per model so small differences dont mean much. red lights are the main problem for all three.
