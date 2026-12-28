"""Where the robots and the ball are when the play starts again in the middle of the field."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence

from team_control.sim.drills import FIELD_HALF_LENGTH, FIELD_HALF_WIDTH

AROUND_THE_MIDDLE = 500.0  # mm, in x and in y
FREE_RADIUS = 250.0  # mm between the ball and the middle of the next robot
EDGE = 100.0  # mm between the lines and the middle of a robot that comes back into the field
ROBOT_SPACE = 200.0  # mm between the middles of two robots, which are 180 mm wide


def stand_in_field(robots: Sequence[Sequence[float]]) -> list[tuple[float, float, float]]:
    """Where the robots (x, y, direction) stand when the play goes on: where they are now. Only a robot
    beyond the lines gets the nearest free place inside the field."""
    robots = [(float(x), float(y), float(direction)) for x, y, direction in robots]
    max_x, max_y = FIELD_HALF_LENGTH - EDGE, FIELD_HALF_WIDTH - EDGE

    def inside(x: float, y: float) -> bool:
        return abs(x) <= max_x and abs(y) <= max_y

    taken = [(x, y) for x, y, _ in robots if inside(x, y)]
    places = []
    for x, y, direction in robots:
        if not inside(x, y):
            edge = (min(max(x, -max_x), max_x), min(max(y, -max_y), max_y))
            around = [
                (edge[0] + 100.0 * i, edge[1] + 100.0 * j)
                for i in range(-9, 10)
                for j in range(-9, 10)
            ]
            free = [
                p
                for p in around
                if inside(*p) and all(math.dist(p, t) >= ROBOT_SPACE for t in taken)
            ]
            x, y = min(free, key=lambda place: math.dist(place, edge), default=edge)
            taken.append((x, y))
        places.append((x, y, direction))
    return places


def free_place(rng: random.Random, robots: Iterable[Sequence[float]]) -> tuple[float, float]:
    """A random place (mm) near the middle where no robot stands: grSim shoots a ball away that it
    finds inside a robot. If there is no free place, the one that is furthest from all robots."""
    robots = [(float(r[0]), float(r[1])) for r in robots]

    def space(place: tuple[float, float]) -> float:
        return min((math.dist(place, robot) for robot in robots), default=math.inf)

    best = (0.0, 0.0)
    for attempt in range(50):
        place = (
            rng.uniform(-AROUND_THE_MIDDLE, AROUND_THE_MIDDLE),
            rng.uniform(-AROUND_THE_MIDDLE, AROUND_THE_MIDDLE),
        )
        if space(place) >= FREE_RADIUS:
            return place
        if attempt == 0 or space(place) > space(best):
            best = place
    return best
