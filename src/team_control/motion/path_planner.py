"""Shortest path for one robot around the other robots and the defense areas.

The straight line is used whenever it is free. Otherwise the path leads around the
obstacles that are in the way (a visibility graph): points around every obstacle,
joined wherever the line between two of them is free, and the shortest connection
from start to goal over these points. An obstacle only enters the graph once a path
runs into it, so a search takes about a millisecond even with all robots nearby.

All positions are robot centres in mm in the field frame, so every obstacle is grown
by the radius of our own robot.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

ROBOT_RADIUS = 88.5  # mm
CONTACT = 2 * ROBOT_RADIUS  # mm between two centres when the robots touch

FIELD_HALF_LENGTH = 4500.0  # mm, division B
FIELD_HALF_WIDTH = 3000.0
DEFENSE_DEPTH = 1000.0
DEFENSE_HALF_WIDTH = 1000.0

CLEARANCE = CONTACT + 55.0  # mm between the centres that a path keeps
MIN_CLEARANCE = CONTACT + 10.0  # mm, enough when start or goal are closer than CLEARANCE
ZONE_MARGIN = 20.0  # mm between our body and a defense area
EDGE_MARGIN = 15.0  # mm between our body and the field lines
LOOK_AHEAD = 0.25  # s, also avoid where a moving robot will be
MOVING = 300.0  # mm/s, slower robots count as standing
CORNERS = 12  # points around a robot
TURN_COST = 60.0  # mm per rad: rather keep going around the same side as before

Point = tuple[float, float]


@dataclass(frozen=True)
class Zone:
    """A defense area, grown by our radius: side * x > x0 and |y| < y0 is forbidden.

    It has no end behind the goal line, so that no path leads around behind the goal.
    """

    side: float  # +1: the area at the +x goal line, -1: at the -x goal line
    x0: float
    y0: float

    def contains(self, p) -> bool:
        return self.side * p[0] > self.x0 and abs(p[1]) < self.y0

    def distance(self, p) -> tuple[float, Point]:
        """Distance (mm) from p to the edge, negative inside, and the direction into the zone."""
        to_front = self.side * p[0] - self.x0  # how far beyond the front edge
        to_side = self.y0 - abs(p[1])  # how far beyond the edge at the side
        if to_front > 0.0 and to_side > 0.0:
            if to_front <= to_side:
                return -to_front, (self.side, 0.0)
            return -to_side, (0.0, -math.copysign(1.0, p[1]))
        dx, dy = max(-to_front, 0.0), max(-to_side, 0.0)
        d = math.hypot(dx, dy)
        if d == 0.0:
            return 0.0, (self.side, 0.0) if to_front == 0.0 else (0.0, -math.copysign(1.0, p[1]))
        return d, (self.side * dx / d, -math.copysign(dy, p[1]) / d)

    def nearest_outside(self, p) -> Point:
        """The nearest allowed point (p itself if it is allowed)."""
        if not self.contains(p):
            return float(p[0]), float(p[1])
        to_front = self.side * p[0] - self.x0
        to_side = self.y0 - abs(p[1])
        if to_front <= to_side:
            return self.side * (self.x0 - 1.0), float(p[1])
        return float(p[0]), math.copysign(self.y0 + 1.0, p[1] or 1.0)


def defense_zone(side: float, margin: float = ZONE_MARGIN) -> Zone:
    """The defense area at side +1 (+x) or -1 (-x), for a robot that has to stay outside."""
    grow = ROBOT_RADIUS + margin
    return Zone(side, FIELD_HALF_LENGTH - DEFENSE_DEPTH - grow, DEFENSE_HALF_WIDTH + grow)


def inside_field(p) -> Point:
    """The nearest position at which the whole robot is on the field."""
    grow = ROBOT_RADIUS + EDGE_MARGIN
    x_max, y_max = FIELD_HALF_LENGTH - grow, FIELD_HALF_WIDTH - grow
    return min(max(float(p[0]), -x_max), x_max), min(max(float(p[1]), -y_max), y_max)


def legal_goal(goal, robots: Sequence[Sequence[float]], zones: Sequence[Zone]) -> Point:
    """The nearest point to `goal` that is on the field, outside the zones and off the robots."""
    p = inside_field(goal)
    for _ in range(3):  # moving away from one obstacle can lead into the next one
        before = p
        for zone in zones:
            p = zone.nearest_outside(p)
        for r in robots:
            d = math.hypot(p[0] - r[0], p[1] - r[1])
            if d < MIN_CLEARANCE:
                ux, uy = ((p[0] - r[0]) / d, (p[1] - r[1]) / d) if d > 1e-6 else (1.0, 0.0)
                p = r[0] + ux * (MIN_CLEARANCE + 1.0), r[1] + uy * (MIN_CLEARANCE + 1.0)
        p = inside_field(p)
        if p == before:
            break
    return p


def _circles(start: Point, goal: Point, robots: Iterable[Sequence[float]]) -> np.ndarray:
    """(x, y, radius) of every robot now and, if it moves, where it will be soon."""
    out = []
    for r in robots:
        x, y = float(r[0]), float(r[1])
        vx, vy = (float(r[2]), float(r[3])) if len(r) > 3 else (0.0, 0.0)
        speed = math.hypot(vx, vy)
        places = [(x, y, MIN_CLEARANCE)]
        if speed > MOVING:
            ahead = speed * LOOK_AHEAD
            steps = max(1, math.ceil(ahead / CLEARANCE))
            places += [
                (x + vx * LOOK_AHEAD * k / steps, y + vy * LOOK_AHEAD * k / steps, 0.0)
                for k in range(1, steps + 1)
            ]
        for cx, cy, least in places:
            # Start or goal closer than the clearance: pass closer, but never through the robot.
            near = min(
                math.hypot(start[0] - cx, start[1] - cy), math.hypot(goal[0] - cx, goal[1] - cy)
            )
            radius = min(CLEARANCE, max(near - 1.0, least))
            # We already touch it: it must not keep us from leaving.
            radius = min(radius, math.hypot(start[0] - cx, start[1] - cy) - 1.0)
            if radius > 1.0:
                out.append((cx, cy, radius))
    return np.array(out, dtype=float).reshape(-1, 3)


def _hits_circles(p: np.ndarray, q: np.ndarray, circles: np.ndarray) -> np.ndarray:
    """[E, M] bool: segment p[e] -> q[e] passes through circle m."""
    d = q - p
    length2 = np.maximum((d**2).sum(1), 1e-9)
    rel = circles[None, :, :2] - p[:, None, :]
    t = np.clip((rel * d[:, None, :]).sum(2) / length2[:, None], 0.0, 1.0)
    miss = rel - t[:, :, None] * d[:, None, :]
    return (miss**2).sum(2) < np.maximum(circles[None, :, 2] - 0.5, 0.0) ** 2


def _hits_zone(p: np.ndarray, q: np.ndarray, zone: Zone) -> np.ndarray:
    """[E] bool: segment p[e] -> q[e] passes through the zone."""
    x0, y0 = zone.x0 + 0.5, zone.y0 - 0.5
    px, dx = zone.side * p[:, 0], zone.side * (q[:, 0] - p[:, 0])
    py, dy = p[:, 1], q[:, 1] - p[:, 1]
    lo, hi = np.zeros(len(p)), np.ones(len(p))
    # conditions a + b t > 0: beyond x0, below +y0, above -y0
    for a, b in ((px - x0, dx), (y0 - py, -dy), (py + y0, dy)):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -a / b
        lo = np.where(b > 0, np.maximum(lo, t), lo)
        hi = np.where(b < 0, np.minimum(hi, t), hi)
        hi = np.where((b == 0) & (a <= 0), -1.0, hi)
    return lo < hi


def _ring(circle) -> np.ndarray:
    """Points around a circle; the straight lines between neighbours just touch it."""
    a = np.arange(CORNERS) * (2 * math.pi / CORNERS)
    r = circle[2] / math.cos(math.pi / CORNERS) + 1.0
    return np.column_stack([circle[0] + r * np.cos(a), circle[1] + r * np.sin(a)])


def _shortest(
    start: Point,
    goal: Point,
    circles: np.ndarray,
    zones: list[Zone],
    last_heading: float | None,
) -> list[Point] | None:
    """Shortest path past the given obstacles, or None."""
    nodes = [np.array([start, goal])] + [_ring(c) for c in circles]
    nodes += [
        np.array([[z.side * (z.x0 - 1.0), y] for y in (z.y0 + 1.0, -z.y0 - 1.0)]) for z in zones
    ]
    points = np.concatenate(nodes)
    keep = (np.abs(points[:, 0]) <= FIELD_HALF_LENGTH - ROBOT_RADIUS) & (
        np.abs(points[:, 1]) <= FIELD_HALF_WIDTH - ROBOT_RADIUS
    )
    if len(circles):
        gap = np.hypot(
            points[:, None, 0] - circles[None, :, 0], points[:, None, 1] - circles[None, :, 1]
        )
        keep &= (gap >= circles[None, :, 2] - 0.5).all(1)
    for z in zones:
        keep &= ~((z.side * points[:, 0] > z.x0) & (np.abs(points[:, 1]) < z.y0))
    keep[:2] = True
    points = points[keep]

    n = len(points)
    i, j = np.triu_indices(n, 1)
    p, q = points[i], points[j]
    blocked = np.zeros(len(i), dtype=bool)
    if len(circles):
        blocked |= _hits_circles(p, q, circles).any(1)
    for z in zones:
        blocked |= _hits_zone(p, q, z)
    cost = np.full((n, n), np.inf)
    cost[i, j] = np.where(blocked, np.inf, np.hypot(*(q - p).T))
    if last_heading is not None:
        turn = np.arctan2(points[:, 1] - start[1], points[:, 0] - start[0]) - last_heading
        cost[0] += TURN_COST * np.abs((turn + math.pi) % (2 * math.pi) - math.pi)
    cost = np.minimum(cost, cost.T)

    # Dijkstra from node 0 (start) to node 1 (goal)
    best = np.full(n, np.inf)
    best[0] = 0.0
    came_from = np.full(n, -1)
    open_nodes = np.ones(n, dtype=bool)
    while True:
        k = int(np.argmin(np.where(open_nodes, best, np.inf)))
        if k == 1 or not open_nodes[k] or not math.isfinite(best[k]):
            break
        open_nodes[k] = False
        new = best[k] + cost[k]
        better = open_nodes & (new < best)
        best[better] = new[better]
        came_from[better] = k
    if not math.isfinite(best[1]):
        return None
    path = [1]
    while came_from[path[-1]] > 0:
        path.append(int(came_from[path[-1]]))
    return [(float(points[k, 0]), float(points[k, 1])) for k in reversed(path)]


def plan_path(
    start,
    goal,
    robots: Sequence[Sequence[float]] = (),
    zones: Sequence[Zone] = (),
    last_heading: float | None = None,
) -> list[Point]:
    """Waypoints from start (not included) to goal (included).

    Args:
        start, goal: robot centres (x, y) in mm. A goal inside an obstacle is moved to the
            nearest free position (see legal_goal).
        robots: the other robots, each (x, y) or (x, y, vx, vy) in mm and mm/s.
        zones: the defense areas this robot must not enter (see defense_zone).
        last_heading: direction (rad) of the first leg of the previous path. Between two
            nearly equal ways around an obstacle the robot then sticks to its choice.

    Returns:
        At least one point. Without any free path this is the goal itself.
    """
    start = (float(start[0]), float(start[1]))
    goal = legal_goal(goal, robots, zones)
    for zone in zones:
        if zone.contains(start):  # leave a forbidden area first, by the shortest way
            outside = zone.nearest_outside(start)
            return [outside, *plan_path(outside, goal, robots, zones, last_heading)]
    circles = _circles(start, goal, robots)
    zones = list(zones)

    use_circles = np.zeros(len(circles), dtype=bool)
    use_zones = [False] * len(zones)
    path = [goal]
    while True:
        corners = np.array([start, *path])
        p, q = corners[:-1], corners[1:]
        new = False
        if len(circles):
            hit = _hits_circles(p, q, circles).any(0) & ~use_circles
            new |= bool(hit.any())
            use_circles |= hit
        for k, zone in enumerate(zones):
            if not use_zones[k] and _hits_zone(p, q, zone).any():
                use_zones[k] = new = True
        if not new:
            return path
        found = _shortest(
            start,
            goal,
            circles[use_circles],
            [z for z, use in zip(zones, use_zones) if use],
            last_heading,
        )
        if found is None:
            return [goal]
        path = found
