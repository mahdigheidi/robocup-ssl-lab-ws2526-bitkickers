"""Checks for motion/path_planner.py and motion/movement.py: python -m pytest tests/test_path_planner.py"""

import math
import random
import time
from types import SimpleNamespace

import numpy as np
import pytest

from team_control.behavior.context import EntityState, RobotContext
from team_control.motion import movement as mv
from team_control.motion import path_planner as pp

BOTH = [pp.defense_zone(1.0), pp.defense_zone(-1.0)]


def gap_to_path(points, robot):
    """Smallest distance (mm) between a robot and the straight legs of a path."""
    best = math.inf
    for a, b in zip(points, points[1:]):
        a, b, r = (np.array(p[:2], float) for p in (a, b, robot))
        d = b - a
        t = np.clip((r - a) @ d / max(d @ d, 1e-9), 0, 1)
        best = min(best, float(np.linalg.norm(a + t * d - r)))
    return best


def crosses(points, zone):
    for a, b in zip(points, points[1:]):
        for t in np.linspace(0, 1, 200):
            if zone.contains((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))):
                return True
    return False


# -- planner -------------------------------------------------------------------


def test_free_way_is_a_straight_line():
    assert pp.plan_path((0, 0), (2000, 500), [(1000, 1500)], BOTH) == [(2000.0, 500.0)]


def test_goes_around_a_robot_in_the_way():
    start, goal, robot = (0.0, 0.0), (2000.0, 0.0), (1000.0, 10.0)
    path = pp.plan_path(start, goal, [robot])
    assert path[-1] == goal and len(path) > 1
    assert gap_to_path([start, *path], robot) >= pp.CLEARANCE - 1
    length = sum(math.dist(a, b) for a, b in zip([start, *path], path))
    assert length < 2080  # a small detour, not a tour
    assert path[0][1] < 0  # on the shorter side


def test_goes_around_the_defense_area():
    start, goal = (3900.0, -1400.0), (3900.0, 1400.0)
    path = pp.plan_path(start, goal, [], BOTH)
    assert not crosses([start, *path], BOTH[0])
    assert min(p[0] for p in path) < 3500  # in front of it, not behind the goal
    # the goalkeeper may drive straight through its own area
    assert pp.plan_path(start, goal, [], BOTH[1:]) == [goal]


def test_goal_in_a_forbidden_place_is_moved_to_the_nearest_legal_one():
    x, y = pp.plan_path((0, 0), (3600, 200), [], BOTH)[-1]  # in the area, near its front
    assert x == pytest.approx(3500 - 88.5 - 20, abs=2) and y == 200
    x, y = pp.plan_path((0, 2500), (4200, 950), [], BOTH)[-1]  # near its side
    assert x == 4200 and y == pytest.approx(1000 + 88.5 + 20, abs=2)
    goal = pp.plan_path((0, 0), (1000, 0), [(1050, 0)])[-1]  # on top of another robot
    assert math.dist(goal, (1050, 0)) >= pp.CONTACT
    assert pp.plan_path((0, 0), (9000, -9000))[-1] == pp.inside_field((9000, -9000))


def test_leaves_a_forbidden_area_by_the_shortest_way():
    path = pp.plan_path((3550, 300), (0, 2000), [], BOTH)
    assert not BOTH[0].contains(path[0]) and path[0][1] == 300 and path[-1] == (0.0, 2000.0)


def test_avoids_where_a_moving_robot_will_be():
    # it drives into our way from the side
    path = pp.plan_path((0, 0), (2000, 0), [(1000, 600, 0, -2400)])
    assert len(path) > 1
    assert pp.plan_path((0, 0), (2000, 0), [(1000, 600)]) == [(2000.0, 0.0)]


def test_keeps_to_the_side_it_has_chosen():
    left = pp.plan_path((0, 0), (2000, 0), [(1000, 5)], last_heading=0.3)
    right = pp.plan_path((0, 0), (2000, 0), [(1000, 5)], last_heading=-0.3)
    assert left[0][1] > 0 > right[0][1]


def test_random_situations_are_solved_without_touching_anything():
    rng = random.Random(3)
    times, detours = [], 0
    for _ in range(3000):
        robots = []
        while len(robots) < 7:
            p = (rng.uniform(-4300, 4300), rng.uniform(-2800, 2800))
            if all(math.dist(p, q) > 185 for q in robots):
                robots.append(p)
        free = [
            p
            for p in ((rng.uniform(-4300, 4300), rng.uniform(-2800, 2800)) for _ in range(60))
            if not any(z.contains(p) for z in BOTH)
            and all(math.dist(p, r) > pp.CLEARANCE + 5 for r in robots)
        ]
        start, goal = free[0], free[1]
        t = time.perf_counter()
        path = pp.plan_path(start, goal, robots, BOTH)
        times.append(time.perf_counter() - t)
        points = [start, *path]
        assert path[-1] == pytest.approx(goal, abs=110)
        assert not any(crosses(points, z) for z in BOTH)
        assert min(gap_to_path(points, r) for r in robots) >= pp.CLEARANCE - 1.5
        detours += len(path) > 1
    assert detours > 500  # the test really needed the planner
    assert np.median(times) < 0.005 and np.quantile(times, 0.99) < 0.03  # s


# -- movement ------------------------------------------------------------------


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """Every observe() is 1/60 s later. With the real time, a fast computer changes the result."""
    clock, observe = SimpleNamespace(now=0.0), mv.RobotMovement.observe

    def next_step(self, *args):
        clock.now += 1 / 60
        observe(self, *args)

    monkeypatch.setattr(mv, "time", SimpleNamespace(time=lambda: clock.now))
    monkeypatch.setattr(mv.RobotMovement, "observe", next_step)


def context(me=(0, 0, 0), ball=(3000, 2000), others=(), is_yellow=True):
    """A robot, the ball, and opponents (x, y, vx, vy)."""

    def robot(x, y, vx=0.0, vy=0.0):
        return EntityState(np.array([x, y, 0.0], float), np.array([vx, vy, 0.0], float))

    return RobotContext(
        robot_id=1,
        is_yellow=is_yellow,
        my_state=EntityState(np.array(me, float), np.zeros(3)),
        ball=EntityState(np.array(ball, float), np.zeros(2)),
        teammates={},
        opponents={i: robot(*o) for i, o in enumerate(others)},
        has_possession=False,
    )


def drive(ctx, target, stamp=1, **kwargs):
    move = mv.RobotMovement()
    move.observe(ctx, stamp)
    return move.go_to(ctx.my_state.position, target, **kwargs)


def test_robot_does_not_drive_through_another_one():
    """The planner used to fail silently, and the robot drove straight on at 5 m/s."""
    vx, vy = drive(context(others=[(600, 0)]), (2000, 0))
    assert abs(vy) > 0.2 * abs(vx)  # around it
    assert drive(context(), (2000, 0))[1] == pytest.approx(0, abs=1e-6)  # nothing there: straight


def test_brakes_in_front_of_a_robot():
    assert mv.braking_speed(0) == 0 and mv.braking_speed(-5) == 0
    for gap in (100, 500, 2000):  # reaction plus braking fits into the gap
        v = mv.braking_speed(gap)
        assert v * mv.REACTION_TIME + v * v / (2 * mv.BRAKING) == pytest.approx(gap)
    move = mv.RobotMovement()
    near = [(200.0, 0.0, 0.0, 0.0)]
    vx, vy = move._keep_distance((3000.0, 500.0), (0.0, 0.0), near)
    assert vx < 700 and vy == 500  # slower towards it, unchanged past it
    away = [(200.0, 0.0, 2000.0, 0.0)]  # it drives away: we may follow
    assert move._keep_distance((3000.0, 0.0), (0.0, 0.0), away)[0] > 2000
    coming = [(300.0, 0.0, -3000.0, 0.0)]  # it comes: we stop, but do not flee
    assert move._keep_distance((1000.0, 0.0), (0.0, 0.0), coming)[0] == 0


def arrive(target, start, goalkeeper=False, is_yellow=True, steps=400, **kwargs):
    """Drive to the target with 60 updates per second; returns all positions on the way."""
    move, pose, way = mv.RobotMovement(), np.array(start, float), []
    move.set_allow_defense(goalkeeper)
    for step in range(steps):
        move.observe(context(me=pose, is_yellow=is_yellow), step)
        v = np.array(move.go_to(pose, target, **kwargs)) * 1000
        c, s = math.cos(pose[2]), math.sin(pose[2])
        pose[:2] += np.array([v[0] * c - v[1] * s, v[0] * s + v[1] * c]) / 60
        way.append(tuple(pose[:2]))
    return way


def test_only_the_goalkeeper_enters_its_defense_area():
    body = [pp.defense_zone(1.0, margin=0.0), pp.defense_zone(-1.0, margin=0.0)]
    for start, target in (((2500, 0, 0), (4000, 0)), ((3900, -1500, 1.0), (3900, 1500))):
        way = arrive(target, start)
        assert not any(z.contains(p) for z in body for p in way)
    assert math.dist(way[-1], (3900, 1500)) < 30  # it went around the area and arrived
    assert arrive((4000, 0), (2500, 0, 0), goalkeeper=True)[-1][0] == pytest.approx(4000, abs=5)
    # each goalkeeper only its own: yellow defends +x, blue -x
    assert arrive((-4000, 0), (-2500, 0, 0), goalkeeper=True)[-1][0] > -3500
    assert arrive((4000, 0), (2500, 0, 0), goalkeeper=True, is_yellow=False)[-1][0] < 3500


def test_kicker_reaches_a_ball_next_to_the_defense_area():
    # simulate the approach: the centre stays outside, the kicker gets to the ball
    ball, pose = np.array([3440.0, 100.0]), np.array([2500.0, 100.0, 0.0])
    move = mv.RobotMovement()
    for step in range(200):
        ctx = context(me=pose, ball=ball)
        move.observe(ctx, step)
        vx, vy = move.go_to(pose, ball, kicker_to_target=True, max_speed=1500)
        pose[:2] += np.array([vx, vy]) * 1000 / 60
    assert math.dist(pose[:2], ball) < 112  # touching the kicker
    assert pose[0] + 88.5 <= 3500


def test_dribbling_stays_below_one_metre():
    pose, move = np.array([0.0, 0.0, 0.0]), mv.RobotMovement()
    for step in range(300):
        ball = pose[:2] + (105, 0)  # on the dribbler
        move.observe(context(me=pose, ball=ball), step)
        vx, vy = move.go_to(pose, (0, 2500), max_speed=1500)
        pose[:2] += np.array([vx, vy]) * 1000 / 60
    assert 600 < pose[1] < 800
    # without the ball it goes all the way
    move.observe(context(me=pose, ball=(3000, 0)), 1000)
    assert move.go_to(pose, (0, 2500))[1] > 1.0


def test_works_without_observe_for_the_demos():
    move = mv.RobotMovement()
    vx, vy = move.go_to((0, 0, 0), (2000, 0), static_obstacles=[(1000, 0)])
    assert vx > 0 and abs(vy) > 0.05
    assert move.go_to((0, 0, math.pi / 2), (2000, 0))[1] < 0  # robot frame
