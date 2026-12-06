"""Checks for sim/drills.py: python -m pytest tests/test_drills.py"""

import math
import random

import pytest

from team_control.sim import drills
from team_control.sim.drills import (
    BALL_AT_DRIBBLER,
    FIELD_HALF_LENGTH,
    GOAL_HALF_WIDTH,
    GOALIE_ID,
    in_defense_area,
    in_field,
    sample_start,
)

ROBOTS = [(is_yellow, rid) for is_yellow in (True, False) for rid in range(4)]
SEEDS = range(300)


def own_goal_x(is_yellow: bool) -> float:
    return FIELD_HALF_LENGTH if is_yellow else -FIELD_HALF_LENGTH  # yellow defends +x


@pytest.mark.parametrize("drill", drills.CHOICES)
def test_every_drill_gives_a_legal_start(drill):
    for seed in SEEDS:
        start = sample_start(random.Random(seed), drill, ROBOTS)
        assert start.drill in drills.DRILLS
        assert set(start.poses) == set(ROBOTS)
        bx, by, _, _ = start.ball
        assert in_field(bx, by, margin=0)
        for (is_yellow, rid), (x, y, _) in start.poses.items():
            assert in_field(x, y, margin=drills.ROBOT_RADIUS), (seed, rid, x, y)
            if rid == GOALIE_ID:  # a goalie stays at its own goal
                assert abs(x - own_goal_x(is_yellow)) < FIELD_HALF_LENGTH / 2
            else:  # field players never start inside a defence area
                assert not in_defense_area(x, y), (seed, drill, rid, x, y)
        # nobody starts on top of anyone else (the owner's ball in possession is the exception)
        points = [p[:2] for p in start.poses.values()]
        for i, a in enumerate(points):
            for b in points[i + 1 :]:
                assert math.dist(a, b) > 2 * drills.ROBOT_RADIUS, (seed, drill)


def test_shots_go_into_the_goal_mouth():
    for seed in SEEDS:
        start = sample_start(random.Random(seed), "shots", ROBOTS)
        bx, by, vx, vy = start.ball
        speed = math.hypot(vx, vy)
        assert drills.SHOT_SPEED[0] <= speed <= drills.SHOT_SPEED[1]
        goal_x = math.copysign(FIELD_HALF_LENGTH, vx)
        y_at_goal_line = by + (goal_x - bx) * vy / vx
        assert abs(y_at_goal_line) < GOAL_HALF_WIDTH
        assert not in_defense_area(bx, by)  # shot from outside the defence area


def test_shots_and_defense_area_alternate_between_teams():
    for drill in ("shots", "defense_area"):
        sides = set()
        for seed in range(40):
            bx = sample_start(random.Random(seed), drill, ROBOTS).ball[0]
            sides.add(bx > 0)
        assert sides == {True, False}, drill


def test_defense_area_ball_inside_and_goalie_nearby():
    for seed in SEEDS:
        start = sample_start(random.Random(seed), "defense_area", ROBOTS)
        bx, by, vx, _ = start.ball
        assert in_defense_area(bx, by)
        defending = bx > 0  # yellow defends +x
        gx, gy, _ = start.poses[(defending, GOALIE_ID)]
        assert in_defense_area(gx, gy)
        assert vx == 0 or (vx < 0) == defending  # a rolling ball rolls out, not into the goal


def test_possession_ball_is_at_a_dribbler():
    owners = set()
    for seed in SEEDS:
        start = sample_start(random.Random(seed), "possession", ROBOTS)
        bx, by, vx, vy = start.ball
        assert vx == vy == 0
        owner = [
            k
            for k, (x, y, th) in start.poses.items()
            if math.isclose(bx, x + BALL_AT_DRIBBLER * math.cos(th), abs_tol=1e-6)
            and math.isclose(by, y + BALL_AT_DRIBBLER * math.sin(th), abs_tol=1e-6)
        ]
        assert len(owner) == 1, seed
        owners.add(owner[0][1])
    assert owners == {0, 1, 2, 3}  # the goalie gets the ball too


def test_mixed_uses_every_drill_and_episode_lengths():
    seen = {sample_start(random.Random(s), "mixed", ROBOTS).drill for s in range(200)}
    assert seen == set(drills.DRILLS)
    assert sample_start(random.Random(0), "random", ROBOTS).episode_length is None
    for seed in range(50):
        start = sample_start(random.Random(seed), "mixed", ROBOTS)
        assert start.episode_length is not None


def test_one_team_only_and_seeded():
    yellow = [k for k in ROBOTS if k[0]]
    for drill in drills.CHOICES:
        start = sample_start(random.Random(1), drill, yellow)
        assert set(start.poses) == set(yellow)
    a = sample_start(random.Random(7), "mixed", ROBOTS)
    b = sample_start(random.Random(7), "mixed", ROBOTS)
    assert a == b
    with pytest.raises(ValueError):
        sample_start(random.Random(0), "penalty", ROBOTS)
