"""Checks for sim/restart.py: python -m pytest tests/test_restart.py"""

import math
import random

from team_control.sim.restart import AROUND_THE_MIDDLE, FREE_RADIUS, free_place


def test_the_ball_goes_near_the_middle_but_not_into_a_robot():
    rng = random.Random(0)
    robots = [(0.0, 0.0, 1.0), (300.0, 200.0, 0.0), (-250.0, -300.0, 2.0), (4000.0, 0.0, 0.0)]
    places = [free_place(rng, robots) for _ in range(300)]
    assert all(abs(x) <= AROUND_THE_MIDDLE and abs(y) <= AROUND_THE_MIDDLE for x, y in places)
    assert min(math.dist(p, r[:2]) for p in places for r in robots) >= FREE_RADIUS
    assert len(set(places)) == 300  # always another place


def test_without_robots_every_place_is_free():
    assert free_place(random.Random(1), []) == free_place(random.Random(1), [(4000.0, 0.0, 0.0)])


def test_a_crowded_middle_still_gets_a_ball():
    crowd = [(x, y, 0.0) for x in range(-600, 601, 200) for y in range(-600, 601, 200)]
    x, y = free_place(random.Random(2), crowd)
    # the middle between four robots is about 141 mm away from each of them
    assert min(math.dist((x, y), r[:2]) for r in crowd) > 100.0
