"""Start situations ("drills") for recording, so the data covers more than normal play.

    python -m team_control 127.0.0.1 --ball --record --drill mixed

At startup and after every stoppage (goal, ball out, episode timeout) all robots
and the ball are teleported into the start situation of a drill, and the scripted
teams play on from there. The drill only sets up the situation; what the robots
then do is the normal BitKickers behaviour, so every recorded command is still
expert play.

Drills (the defending or ball-owning team is picked at random each time, so
both teams get the same coverage):
- random:       everything at random, the ball rolling half of the time (normal play).
- shots:        the ball is shot at one goal from 1.3-4.5 m (3-6.5 m/s, aimed inside
                the posts), with the shooter right behind it; the goalie is in front
                of its goal. Covers saves, and what to do with the ball after a save.
- defense_area: the ball lies (or rolls slowly) inside one team's defence area,
                one opponent waits just outside it. The goalie has to get the ball
                and clear or pass it.
- possession:   one robot (the goalie included) has the ball at its dribbler,
                everyone else is spread over the field. Covers passing and shooting.
- mixed:        one of the drills above at random each episode (MIXED_WEIGHTS).
- keeper_away:  one goalie is somewhere on the field, sometimes with the ball. Covers the
                way back to its goal, which it never needs in the drills above.
- attack:       a robot has the ball in the other half, a teammate is near it, and two
                opponents stand between the ball and their goal. Covers support and passes.
- mixed_rl:     like mixed, with keeper_away and attack (MIXED_RL_WEIGHTS), for training by
                reinforcement learning.

Positions are in mm and orientations in rad (team_control's field frame); ball
velocities in m/s. Only the goalies (robot ID 0) are ever placed inside a defence area.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial

FIELD_HALF_LENGTH = 4500.0  # mm, division B
FIELD_HALF_WIDTH = 3000.0  # mm
GOAL_HALF_WIDTH = 500.0  # mm
DEFENSE_DEPTH = 1000.0  # mm, defence area: 1000 deep, 2000 wide (division B)
DEFENSE_HALF_WIDTH = 1000.0  # mm
ROBOT_RADIUS = 90.0  # mm
MARGIN = 300.0  # mm, keep everything this far inside the field lines
MIN_SEPARATION = 400.0  # mm, between robots and between a robot and the ball
GOALIE_ID = 0
MAX_TRIES = 1000

# random
ROLLING_BALL_PROBABILITY = 0.5
BALL_SPEED = (0.3, 1.5)  # m/s when rolling
GOALIE_DEPTH = (150.0, 900.0)  # mm in front of its own goal line
GOALIE_HALF_WIDTH = 800.0  # mm
# shots
SHOT_DISTANCE = (
    1300.0,
    4500.0,
)  # mm from the goal line, i.e. from outside the defence area to midfield
SHOT_HALF_WIDTH = 2500.0  # mm, |y| of the shot position
SHOT_SPEED = (3.0, 6.5)  # m/s, 6.5 is the kicker's maximum
SHOT_TARGET_HALF_WIDTH = GOAL_HALF_WIDTH - 60.0  # mm, aim inside the posts
SHOOTER_BEHIND_BALL = (150.0, 300.0)  # mm, the shooter stands behind the ball, facing the goal
SHOT_GOALIE_DEPTH = (100.0, 700.0)  # mm
SHOT_GOALIE_HALF_WIDTH = 600.0  # mm
# defense_area
BALL_IN_AREA_DEPTH = (150.0, DEFENSE_DEPTH - 100.0)  # mm from the goal line
BALL_IN_AREA_HALF_WIDTH = DEFENSE_HALF_WIDTH - 150.0  # mm
SLOW_BALL_PROBABILITY = 0.5
SLOW_BALL_SPEED = (0.2, 1.0)  # m/s, rolling away from the goal (within +-90 degrees)
GOALIE_IN_AREA_DEPTH = (100.0, DEFENSE_DEPTH - 100.0)  # mm, the goalie somewhere in its area
GOALIE_IN_AREA_HALF_WIDTH = DEFENSE_HALF_WIDTH - 100.0  # mm
ATTACKER_DEPTH = (
    DEFENSE_DEPTH + 150.0,
    DEFENSE_DEPTH + 800.0,
)  # mm, an opponent waits just outside
ATTACKER_HALF_WIDTH = 1300.0  # mm
# possession
BALL_AT_DRIBBLER = 105.0  # mm from the robot centre (possession is < 120 mm in team_control)
GOALIE_WITH_BALL_DEPTH = (250.0, 800.0)  # mm, a goalie with the ball stands inside its defence area
GOALIE_WITH_BALL_HALF_WIDTH = 700.0  # mm
# keeper_away
KEEPER_HAS_BALL_PROBABILITY = 0.4
# attack (depth: distance from the goal line that is attacked)
ATTACK_DEPTH = (2300.0, 4200.0)  # mm, the robot with the ball
ATTACK_HALF_WIDTH = 2000.0  # mm
SUPPORT_DISTANCE = (800.0, 2500.0)  # mm, from a teammate to the ball
COVER_DISTANCE = (450.0, 1800.0)  # mm, from the ball to an opponent on the way to the goal
COVER_WIDTH = 500.0  # mm, at most so far beside that way

# Seconds until an episode is restarted without a stoppage (--episode-length overrides).
# A drill's situation is over after a few seconds; normal play (random) runs until a
# goal or ball out when chosen on its own, and for MIXED_RANDOM_LENGTH inside mixed.
EPISODE_LENGTH = {
    "shots": 6.0,
    "defense_area": 8.0,
    "possession": 8.0,
    "keeper_away": 10.0,
    "attack": 8.0,
}
MIXED_RANDOM_LENGTH = 15.0
MIXED_WEIGHTS = {"random": 0.25, "shots": 0.35, "defense_area": 0.2, "possession": 0.2}
MIXED_RL_WEIGHTS = {
    "random": 0.2,
    "shots": 0.25,
    "defense_area": 0.1,
    "possession": 0.15,
    "keeper_away": 0.1,
    "attack": 0.2,
}

Pose = tuple[float, float, float]  # x (mm), y (mm), orientation (rad)
Ball = tuple[float, float, float, float]  # x (mm), y (mm), vx (m/s), vy (m/s)
Key = tuple[bool, int]  # (is_yellow, robot_id)


@dataclass(frozen=True)
class Start:
    """The start of one episode."""

    drill: str  # the drill actually used (never a mix)
    poses: dict[Key, Pose]
    ball: Ball
    episode_length: float | None  # default seconds until a restart; None = only on a stoppage


# -- geometry ------------------------------------------------------------------


def in_field(x: float, y: float, margin: float = MARGIN) -> bool:
    """Inside the field lines, at least `margin` from them."""
    return abs(x) <= FIELD_HALF_LENGTH - margin and abs(y) <= FIELD_HALF_WIDTH - margin


def in_defense_area(x: float, y: float, margin: float = 0.0) -> bool:
    """Inside either defence area, grown by `margin` (use the robot radius for a robot)."""
    return (
        abs(x) >= FIELD_HALF_LENGTH - DEFENSE_DEPTH - margin
        and abs(y) <= DEFENSE_HALF_WIDTH + margin
    )


def _goal_side(is_yellow: bool, yellow_defends_positive_x: bool) -> float:
    """+1 if this team's own goal is at +x, else -1."""
    return 1.0 if is_yellow == yellow_defends_positive_x else -1.0


def _in_front_of_goal(rng: random.Random, side: float, depth, half_width: float):
    """A random point `depth` (mm, a range) in front of the goal at x = side * FIELD_HALF_LENGTH."""
    return side * (FIELD_HALF_LENGTH - rng.uniform(*depth)), rng.uniform(-half_width, half_width)


def _facing_field(rng: random.Random, side: float, spread: float = math.pi / 3) -> float:
    """An orientation looking away from the own goal, +-spread."""
    return (0.0 if side < 0 else math.pi) + rng.uniform(-spread, spread)


def _anywhere(rng: random.Random) -> tuple[float, float]:
    """A field position outside both defence areas (where any field player may stand)."""
    for _ in range(MAX_TRIES):
        x = rng.uniform(-FIELD_HALF_LENGTH + MARGIN, FIELD_HALF_LENGTH - MARGIN)
        y = rng.uniform(-FIELD_HALF_WIDTH + MARGIN, FIELD_HALF_WIDTH - MARGIN)
        if not in_defense_area(x, y, ROBOT_RADIUS):
            return x, y
    raise RuntimeError("no free field position")


def _free(
    sample: Callable[[], tuple[float, float]], taken: list, separation: float
) -> tuple[float, float]:
    """A sampled position at least `separation` away from everything taken (best effort)."""
    for _ in range(MAX_TRIES):
        x, y = sample()
        if all(math.hypot(x - ox, y - oy) >= separation for ox, oy in taken):
            break
    return x, y


def _place_rest(
    rng: random.Random,
    robots: list[Key],
    poses: dict[Key, Pose],
    taken: list,
    yellow_defends_positive_x: bool,
) -> dict[Key, Pose]:
    """Place every robot not yet in `poses`: goalies in front of their goal, the rest anywhere."""
    for key in sorted(robots, key=lambda k: k[1] != GOALIE_ID):  # goalies first: least room
        if key in poses:
            continue
        is_yellow, rid = key
        side = _goal_side(is_yellow, yellow_defends_positive_x)
        if rid == GOALIE_ID:
            x, y = _free(
                partial(_in_front_of_goal, rng, side, GOALIE_DEPTH, GOALIE_HALF_WIDTH),
                taken,
                MIN_SEPARATION,
            )
            theta = _facing_field(rng, side)
        else:
            x, y = _free(partial(_anywhere, rng), taken, MIN_SEPARATION)
            theta = rng.uniform(-math.pi, math.pi)
        taken.append((x, y))
        poses[key] = (x, y, theta)
    return poses


def _pick_team(rng: random.Random, robots: list[Key], need_goalie: bool = False) -> bool:
    """A random team among those present (one with a goalie if possible)."""
    teams = sorted({k[0] for k in robots if not need_goalie or k[1] == GOALIE_ID})
    teams = teams or sorted({k[0] for k in robots}) or [True]
    return rng.choice(teams)


def _rolling(x: float, y: float, speed: float, heading: float) -> Ball:
    return (x, y, speed * math.cos(heading), speed * math.sin(heading))


def _field_players(robots: list[Key], is_yellow: bool) -> list[Key]:
    return sorted(k for k in robots if k[0] == is_yellow and k[1] != GOALIE_ID)


# -- drills --------------------------------------------------------------------


def _random(rng: random.Random, robots: list[Key], ydpx: bool):
    bx, by = (
        rng.uniform(-FIELD_HALF_LENGTH + MARGIN, FIELD_HALF_LENGTH - MARGIN),
        rng.uniform(-FIELD_HALF_WIDTH + MARGIN, FIELD_HALF_WIDTH - MARGIN),
    )
    ball = (bx, by, 0.0, 0.0)
    if rng.random() < ROLLING_BALL_PROBABILITY:
        ball = _rolling(bx, by, rng.uniform(*BALL_SPEED), rng.uniform(-math.pi, math.pi))
    return _place_rest(rng, robots, {}, [(bx, by)], ydpx), ball


def _shooter_pose(rng: random.Random, ball: Ball) -> Pose:
    """Right behind the ball, facing where it is going (as if it had just kicked)."""
    bx, by, vx, vy = ball
    heading, back = math.atan2(vy, vx), rng.uniform(*SHOOTER_BEHIND_BALL)
    return bx - back * math.cos(heading), by - back * math.sin(heading), heading


def _shots(rng: random.Random, robots: list[Key], ydpx: bool):
    defending = _pick_team(rng, robots, need_goalie=True)
    side = _goal_side(defending, ydpx)
    bx, by = _in_front_of_goal(rng, side, SHOT_DISTANCE, SHOT_HALF_WIDTH)
    aim = rng.uniform(-SHOT_TARGET_HALF_WIDTH, SHOT_TARGET_HALF_WIDTH)  # y on the goal line
    ball = _rolling(
        bx, by, rng.uniform(*SHOT_SPEED), math.atan2(aim - by, side * FIELD_HALF_LENGTH - bx)
    )

    poses: dict[Key, Pose] = {}
    goalie = (defending, GOALIE_ID)
    if goalie in robots:
        gx, gy = _in_front_of_goal(rng, side, SHOT_GOALIE_DEPTH, SHOT_GOALIE_HALF_WIDTH)
        poses[goalie] = (gx, gy, math.atan2(by - gy, bx - gx) + rng.uniform(-0.5, 0.5))
    shooters = _field_players(robots, not defending)
    shooter = _shooter_pose(rng, ball)
    if shooters and in_field(shooter[0], shooter[1], ROBOT_RADIUS):
        poses[rng.choice(shooters)] = shooter
    taken = [(bx, by)] + [pose[:2] for pose in poses.values()]
    return _place_rest(rng, robots, poses, taken, ydpx), ball


def _defense_area(rng: random.Random, robots: list[Key], ydpx: bool):
    defending = _pick_team(rng, robots, need_goalie=True)
    side = _goal_side(defending, ydpx)
    bx, by = _in_front_of_goal(rng, side, BALL_IN_AREA_DEPTH, BALL_IN_AREA_HALF_WIDTH)
    ball = (bx, by, 0.0, 0.0)
    if rng.random() < SLOW_BALL_PROBABILITY:  # rolling out of the area, not into the goal
        ball = _rolling(
            bx, by, rng.uniform(*SLOW_BALL_SPEED), _facing_field(rng, side, math.pi / 2)
        )

    poses: dict[Key, Pose] = {}
    taken = [(bx, by)]
    goalie = (defending, GOALIE_ID)
    if goalie in robots:
        spot = _free(
            partial(_in_front_of_goal, rng, side, GOALIE_IN_AREA_DEPTH, GOALIE_IN_AREA_HALF_WIDTH),
            taken,
            MIN_SEPARATION,
        )
        poses[goalie] = (*spot, rng.uniform(-math.pi, math.pi))
        taken.append(spot)
    attackers = _field_players(robots, not defending)
    if attackers:
        ax, ay = _free(
            partial(_in_front_of_goal, rng, side, ATTACKER_DEPTH, ATTACKER_HALF_WIDTH),
            taken,
            MIN_SEPARATION,
        )
        poses[rng.choice(attackers)] = (ax, ay, math.atan2(by - ay, bx - ax))  # facing the ball
        taken.append((ax, ay))
    return _place_rest(rng, robots, poses, taken, ydpx), ball


def _at_dribbler(pose: Pose) -> tuple[float, float]:
    x, y, theta = pose
    return x + BALL_AT_DRIBBLER * math.cos(theta), y + BALL_AT_DRIBBLER * math.sin(theta)


def _possession(rng: random.Random, robots: list[Key], ydpx: bool):
    team = _pick_team(rng, robots)
    owner = rng.choice(sorted(k for k in robots if k[0] == team) or [(team, GOALIE_ID)])
    side = _goal_side(team, ydpx)
    for _ in range(MAX_TRIES):
        if owner[1] == GOALIE_ID:
            x, y = _in_front_of_goal(rng, side, GOALIE_WITH_BALL_DEPTH, GOALIE_WITH_BALL_HALF_WIDTH)
            theta = _facing_field(rng, side)
        else:
            x, y = _anywhere(rng)
            theta = rng.uniform(-math.pi, math.pi)
        bx, by = _at_dribbler((x, y, theta))
        ball_ok = in_field(bx, by) and (owner[1] == GOALIE_ID or not in_defense_area(bx, by))
        if ball_ok:
            break
    poses: dict[Key, Pose] = {owner: (x, y, theta)} if owner in robots else {}
    return _place_rest(rng, robots, poses, [(x, y), (bx, by)], ydpx), (bx, by, 0.0, 0.0)


def _keeper_away(rng: random.Random, robots: list[Key], ydpx: bool):
    keeper = (_pick_team(rng, robots, need_goalie=True), GOALIE_ID)
    poses, ball = _random(rng, robots, ydpx)
    if keeper not in robots:
        return poses, ball
    others = {key: pose for key, pose in poses.items() if key != keeper}
    has_ball = rng.random() < KEEPER_HAS_BALL_PROBABILITY
    taken = [pose[:2] for pose in others.values()] + ([] if has_ball else [ball[:2]])
    for _ in range(MAX_TRIES):
        pose = (
            *_free(partial(_anywhere, rng), taken, MIN_SEPARATION),
            rng.uniform(-math.pi, math.pi),
        )
        bx, by = _at_dribbler(pose)
        if not has_ball or (in_field(bx, by) and not in_defense_area(bx, by)):
            break
    return {**others, keeper: pose}, ((bx, by, 0.0, 0.0) if has_ball else ball)


def _attack(rng: random.Random, robots: list[Key], ydpx: bool):
    team = _pick_team(rng, robots)
    side = -_goal_side(team, ydpx)  # the goal that is attacked is at x = side * FIELD_HALF_LENGTH
    goal = (side * FIELD_HALF_LENGTH, 0.0)
    attackers, defenders = _field_players(robots, team), _field_players(robots, not team)
    rng.shuffle(attackers)
    rng.shuffle(defenders)
    for _ in range(MAX_TRIES):
        x, y = _in_front_of_goal(rng, side, ATTACK_DEPTH, ATTACK_HALF_WIDTH)
        theta = math.atan2(goal[1] - y, goal[0] - x) + rng.uniform(-math.pi / 3, math.pi / 3)
        bx, by = _at_dribbler((x, y, theta))
        if in_field(bx, by) and not in_defense_area(bx, by, ROBOT_RADIUS):
            break
    to_goal = math.atan2(goal[1] - by, goal[0] - bx)
    poses: dict[Key, Pose] = {attackers[0]: (x, y, theta)} if attackers else {}
    taken = [(x, y), (bx, by)]

    def near_ball() -> tuple[float, float]:
        for _ in range(MAX_TRIES):
            distance, angle = rng.uniform(*SUPPORT_DISTANCE), rng.uniform(-math.pi, math.pi)
            px, py = bx + distance * math.cos(angle), by + distance * math.sin(angle)
            if in_field(px, py) and not in_defense_area(px, py, ROBOT_RADIUS):
                return px, py
        return _anywhere(rng)

    def in_the_way() -> tuple[float, float]:
        for _ in range(MAX_TRIES):
            distance, beside = rng.uniform(*COVER_DISTANCE), rng.uniform(-COVER_WIDTH, COVER_WIDTH)
            px = bx + distance * math.cos(to_goal) - beside * math.sin(to_goal)
            py = by + distance * math.sin(to_goal) + beside * math.cos(to_goal)
            if in_field(px, py) and not in_defense_area(px, py, ROBOT_RADIUS):
                return px, py
        return _anywhere(rng)

    for key, sample in [(k, near_ball) for k in attackers[1:2]] + [
        (k, in_the_way) for k in defenders[:2]
    ]:
        px, py = _free(sample, taken, MIN_SEPARATION)
        taken.append((px, py))
        poses[key] = (px, py, math.atan2(by - py, bx - px))  # facing the ball
    return _place_rest(rng, robots, poses, taken, ydpx), (bx, by, 0.0, 0.0)


DRILLS: dict[str, Callable] = {
    "random": _random,
    "shots": _shots,
    "defense_area": _defense_area,
    "possession": _possession,
    "keeper_away": _keeper_away,
    "attack": _attack,
}
MIXES = {"mixed": MIXED_WEIGHTS, "mixed_rl": MIXED_RL_WEIGHTS}
CHOICES = (*DRILLS, *MIXES)


def sample_start(
    rng: random.Random,
    drill: str,
    robots: Iterable[Key],
    yellow_defends_positive_x: bool = True,
) -> Start:
    """Poses for the given (is_yellow, robot_id) robots and the ball, for one episode of `drill`."""
    robots = sorted(set(robots))
    name = drill
    if drill in MIXES:
        name = rng.choices(list(MIXES[drill]), weights=list(MIXES[drill].values()))[0]
    elif drill not in DRILLS:
        raise ValueError(f"unknown drill {drill!r}, choose from {CHOICES}")
    poses, ball = DRILLS[name](rng, robots, yellow_defends_positive_x)
    if name == "random":
        length = MIXED_RANDOM_LENGTH if drill in MIXES else None
    else:
        length = EPISODE_LENGTH[name]
    return Start(name, poses, ball, length)
