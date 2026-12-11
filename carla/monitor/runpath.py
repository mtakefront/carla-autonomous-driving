"""Where a run's .jsonl log is: carla-rl/<name>.jsonl while it trains,
results/<name>/<name>.jsonl once it has finished. Paths are relative to this repository."""
import os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def jsonl(name):
    """Path of the run's .jsonl log (the training copy if it exists, else the finished one)."""
    for p in (os.path.join(REPO, "carla-rl", name + ".jsonl"),
              os.path.join(REPO, "results", name, name + ".jsonl")):
        if os.path.exists(p):
            return p
    return os.path.join(REPO, "carla-rl", name + ".jsonl")


def all_runs():
    """Names of every run with a .jsonl log, training or finished."""
    names = {f[:-6] for f in os.listdir(os.path.join(REPO, "carla-rl")) if f.endswith(".jsonl")}
    res = os.path.join(REPO, "results")
    if os.path.isdir(res):
        names |= {d for d in os.listdir(res) if os.path.exists(os.path.join(res, d, d + ".jsonl"))}
    return sorted(names)
