"""Where the ball goes when the play starts again in the middle of the field."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence

AROUND_THE_MIDDLE = 500.0  # mm, in x and in y
FREE_RADIUS = 250.0  # mm between the ball and the middle of the next robot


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
