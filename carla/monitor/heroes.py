"""Lists the hero cars (role_name "hero") and the number of other vehicles in the CARLA world
on this node. Exactly one hero must exist; a second one is a parked obstacle (remove it with
remove_stray.py). Run inside the job:
    srun --jobid=<job> --overlap ../carla-rl/env/bin/python heroes.py"""
import carla

c = carla.Client("127.0.0.1", 2000)
c.set_timeout(20)
w = c.get_world()
try:
    w.wait_for_tick(10)
except RuntimeError as e:
    print("no tick", e)
vs = [a for a in w.get_actors().filter("vehicle.*") if a.attributes.get("role_name") == "hero"]
npc = len(w.get_actors().filter("vehicle.*")) - len(vs)
print("heroes:", len(vs), "npc vehicles:", npc, " ".join(
    f"[{a.id} ({a.get_location().x:.0f},{a.get_location().y:.0f}) "
    f"{(a.get_velocity().x ** 2 + a.get_velocity().y ** 2) ** 0.5:.1f}m/s]" for a in vs))
