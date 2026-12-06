"""Checks for behavior/phases/goalie_distribution.py: python -m pytest tests/test_goalie_distribution.py"""

import numpy as np
import pytest

from team_control.behavior.context import EntityState, RobotContext
from team_control.behavior.phases import goalie_distribution as gd

YELLOW_GOAL_X = 4500.0  # yellow defends +x
GOALIE = (4000.0, 0.0)


def test_lane_margin_blocks_opponents_on_the_lane_only():
    start, end = (4000, 0), (1000, 0)
    assert gd.lane_margin(start, end, []) == float("inf")
    assert gd.lane_margin(start, end, [(2500, 0)]) < 0  # on the lane
    assert gd.lane_margin(start, end, [(2500, 1500)]) > 0  # well off it
    assert gd.lane_margin(start, end, [(4500, 0)]) == float("inf")  # behind the passer
    # the clearance needed grows along the lane: same offset, blocked far out, open close by
    assert gd.lane_margin(start, end, [(3700, 300)]) > 0
    assert gd.lane_margin(start, end, [(1500, 300)]) < 0


def test_pass_options_prefer_open_forward_teammates():
    teammates = {
        1: (2900, 2100),  # defender outlet, open
        2: (500, -1300),  # midfielder, lane blocked
        3: (4300, -800),  # behind the goalie: never
        4: (3600, 200),  # too close
    }
    opponents = [(2200, -750), (-2000, 0)]
    options = gd.pass_options(GOALIE, teammates, opponents, YELLOW_GOAL_X)
    assert [o.robot_id for o in options] == [1, 2]
    assert options[0].open and not options[1].open
    assert gd.choose_option(options, None).robot_id == 1


def test_marked_receiver_is_not_open():
    # the opponent stands right behind the receiver: lane clear, receiver marked
    options = gd.pass_options(GOALIE, {1: (3000, 1500)}, [(2778, 1833)], YELLOW_GOAL_X)
    assert options[0].lane_margin > 0
    assert options[0].receiver_space < gd.MIN_RECEIVER_SPACE and not options[0].open


def test_choose_option_keeps_the_current_target_unless_clearly_worse():
    options = gd.pass_options(GOALIE, {1: (2900, 2100), 2: (2900, -2100)}, [], YELLOW_GOAL_X)
    first = gd.choose_option(options, None).robot_id
    other = 2 if first == 1 else 1
    assert gd.choose_option(options, other).robot_id == other  # equal scores: no switch
    # an open option always wins over a blocked current target
    blocked = gd.pass_options(
        GOALIE, {1: (2900, 2100), 2: (2900, -2100)}, [(3450, 1050)], YELLOW_GOAL_X
    )
    assert gd.choose_option(blocked, 1).robot_id == 2


def test_blue_goalie_mirrors():
    options = gd.pass_options((-4000, 0), {1: (-2900, 2100), 3: (-4300, 500)}, [], -YELLOW_GOAL_X)
    assert [o.robot_id for o in options] == [1]


def test_clearance_goes_to_the_open_wing_at_midfield():
    target = gd.clearance_target(GOALIE, [(1500, 1500), (0, 2000), (0, 500)], YELLOW_GOAL_X)
    assert target[0] == pytest.approx(0.0)
    assert target[1] < -1000  # away from the opponents on the +y side


def test_pass_speed_grows_with_distance_and_stays_legal():
    speeds = [gd.pass_speed(d) for d in (500, 2000, 4000, 8000, 30000)]
    assert speeds == sorted(speeds)
    assert gd.PASS_SPEED[0] <= min(speeds) and max(speeds) <= 6.5
    assert gd.aim_tolerance(5000) < gd.aim_tolerance(1000)


def make_context(me, opponents=(), ball=(0, 0), is_yellow=True):
    def entity(xy):
        return EntityState(position=np.array([*xy, 0.0][:3], dtype=float), velocity=np.zeros(3))

    return RobotContext(
        robot_id=1,
        is_yellow=is_yellow,
        my_state=entity(me),
        ball=EntityState(position=np.array(ball, dtype=float), velocity=np.zeros(2)),
        teammates={},
        opponents={i: entity(o) for i, o in enumerate(opponents)},
        has_possession=False,
    )


def test_outlet_spot_takes_the_side_with_space_with_hysteresis():
    spot = gd.DEFENDER_OUTLET
    context = make_context(me=(2500, 1000), opponents=[(2900, 1800)])
    target, side = gd.outlet_spot(context, spot, current_side=0.0)
    assert side == -1.0 and target == pytest.approx([4500 - spot[0], -spot[1]])
    # only a little more space on the other side: stay
    context = make_context(me=(2500, 1000), opponents=[(2900, 2100 - 100), (2900, -2100 + 50)])
    assert gd.outlet_spot(context, spot, current_side=-1.0)[1] == -1.0
    # blue mirrors in x
    context = make_context(me=(-2500, 1000), is_yellow=False)
    assert gd.outlet_spot(context, spot, current_side=1.0)[0][0] == pytest.approx(-4500 + spot[0])


def test_own_goalie_has_ball():
    assert gd.own_goalie_has_ball(make_context(me=(2000, 0), ball=(4000, 0)))
    assert not gd.own_goalie_has_ball(make_context(me=(2000, 0), ball=(-4000, 0)))  # other area
    assert not gd.own_goalie_has_ball(
        make_context(me=(2000, 0), ball=(4000, 0), opponents=[(4050, 0)])
    )
