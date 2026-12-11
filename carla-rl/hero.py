HERO_ROLE = "hero"


def find_hero(world):
    """Return the car spawned by spawn_vehicle.py (role_name "hero").

    Exactly one must exist: a second hero (e.g. from a job that attached to
    another job's CARLA and spawned its own car) would stand parked in the
    world as an obstacle, so that is an error rather than a silent pick.
    """
    heroes = [v for v in world.get_actors().filter("vehicle.*")
              if v.attributes.get("role_name") == HERO_ROLE]
    if len(heroes) != 1:
        raise RuntimeError(f"expected 1 hero vehicle, found {len(heroes)} "
                           "(run spawn_vehicle.py once per CARLA server)")
    return heroes[0]
