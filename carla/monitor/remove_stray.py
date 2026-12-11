"""Destroys one vehicle by actor id (from heroes.py) in the CARLA world on this node, only if it
stands still: meant for a stray parked hero car, not the one being trained (that one moves).
Run inside the job:
    srun --jobid=<job> --overlap ../carla-rl/env/bin/python remove_stray.py <actor id>"""
import sys

import carla

aid = int(sys.argv[1])
c = carla.Client("127.0.0.1", 2000)
c.set_timeout(30)
w = c.get_world()
w.wait_for_tick(10)
a = w.get_actor(aid)
assert a is not None and a.type_id.startswith("vehicle."), "not a vehicle"
v = a.get_velocity()
assert (v.x ** 2 + v.y ** 2) ** 0.5 < 0.01, "vehicle is moving (probably the one being trained)"
loc = a.get_location()
print("destroying", a.id, a.type_id, round(loc.x, 1), round(loc.y, 1))
print("destroyed:", a.destroy())
