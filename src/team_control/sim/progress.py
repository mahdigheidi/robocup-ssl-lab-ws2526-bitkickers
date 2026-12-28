"""Notices when a match gets stuck, like the referee of the league (rules of division B).

- "No Progress In Game" (section 8.1): the ball stays at one place for 10 s.
- "Keeper Held Ball" (section 8.4.1): the ball stays in a defence area for 10 s.

The referee would then go on with a forced start or a free kick. Here the ball goes back to the middle, or
the next drill starts (see behavior/team.py).
"""

from __future__ import annotations

import math

from team_control.sim.drills import in_defense_area

PLACE_RADIUS = 500.0  # mm, a ball that stays within this distance is still at the same place


class ProgressWatch:
    """stuck() is asked for every camera picture; restart() after the ball was put somewhere else."""

    def __init__(self, limit: float):
        self.limit = limit  # s
        self.restart()

    def restart(self) -> None:
        self._place: tuple[float, float] | None = None
        self._here_since = self._in_area_since = 0.0
        self._area = 0.0  # which defence area the ball is in: -1, 1, or 0 for none

    def stuck(self, ball, now: float) -> bool:
        """Whether the ball (mm) has been at one place, or in one defence area, for `limit` seconds."""
        x, y = float(ball[0]), float(ball[1])
        if self._place is None or math.dist(self._place, (x, y)) > PLACE_RADIUS:
            self._place, self._here_since = (x, y), now
        area = math.copysign(1.0, x) if in_defense_area(x, y) else 0.0
        if area != self._area:
            self._area, self._in_area_since = area, now
        return now - self._here_since >= self.limit or (
            self._area != 0.0 and now - self._in_area_since >= self.limit
        )
