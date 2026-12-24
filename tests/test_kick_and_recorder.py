"""Checks for the kick (robot_command, ssl_sockets) and the recorder: python -m pytest tests/test_kick_and_recorder.py"""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from team_control.behavior.context import EntityState, RobotContext, ball_at_kicker
from team_control.behavior.phases import goalie_distribution as gd
from team_control.behavior.phases.ball_handling import PassingStateMachine, ShootingStateMachine
from team_control.behavior.phases.basic import KickToGoalStateMachine
from team_control.data.recorder import DatasetRecorder
from team_control.motion.movement import RobotMovement
from team_control.network import ssl_sockets
from team_control.network.proto2 import grSim_Packet_pb2
from team_control.network.robot_command import MAX_KICK_SPEED, RobotCommand

SPAWNER = SimpleNamespace(
    goal_line_x=4500.0,
    goal_width=1000.0,
    field_x_min=-4500.0,
    field_x_max=4500.0,
    field_y_min=-3000.0,
    field_y_max=3000.0,
)


def sender_and_packets(monkeypatch):
    """A sender whose packets are kept instead of sent, and a clock to turn."""
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(ssl_sockets.time, "monotonic", lambda: clock.now)
    sender = ssl_sockets.GrSimSender()
    packets = []
    sender.sock = SimpleNamespace(
        sendto=lambda data, _: packets.append(
            grSim_Packet_pb2.grSim_Packet.FromString(data).commands.robot_commands[0]
        ),
        close=lambda: None,
    )
    return sender, packets, clock


# -- kick ------------------------------------------------------------------------


def test_no_command_is_faster_than_the_rules_allow():
    assert 6.0 < MAX_KICK_SPEED < 6.5  # a ball that rolls towards the robot leaves a bit faster
    assert RobotCommand(1, kick=10).kick == MAX_KICK_SPEED
    assert RobotCommand(1, kick=4.9).kick == 4.9
    assert RobotCommand(1).kick == 0.0


def test_a_kick_is_sent_once_with_its_exact_speed(monkeypatch):
    sender, packets, clock = sender_and_packets(monkeypatch)
    for _ in range(5):  # the main loop repeats the command many times per frame
        sender.send_command(RobotCommand(1, vx=0.3, kick=5.7))
        clock.now += 0.004
    assert [round(p.kickspeedx, 3) for p in packets] == [5.7, 0, 0, 0, 0]
    assert all(p.veltangent == pytest.approx(0.3) for p in packets)  # the movement goes on
    sender.send_command(RobotCommand(2, kick=6))  # another robot has its own kick
    assert packets[-1].kickspeedx == 6
    clock.now += ssl_sockets.KICK_REPEAT  # the ball is still there: try again
    sender.send_command(RobotCommand(1, kick=5.7))
    assert packets[-1].kickspeedx == pytest.approx(5.7)


# -- possession --------------------------------------------------------------------


def test_possession_needs_the_ball_in_front_of_the_kicker():
    robot = np.array([0.0, 0.0, 0.0])
    assert ball_at_kicker(robot, np.array([105.0, 0.0]))
    assert ball_at_kicker(robot, np.array([105.0, 38.0]))
    assert not ball_at_kicker(robot, np.array([-31.0, 103.0]))  # at its side
    assert not ball_at_kicker(robot, np.array([-110.0, 0.0]))  # behind it
    assert not ball_at_kicker(robot, np.array([130.0, 0.0]))
    assert ball_at_kicker(np.array([0.0, 0.0, math.pi / 2]), np.array([0.0, 105.0]))


# -- recorder ----------------------------------------------------------------------


def context(me, ball, teammates=None, robot_id=1):
    """Yellow robot (attacks -x) at `me` = (x, y, theta) with the ball."""

    def entity(xy, n):
        return EntityState(np.array([*xy, 0.0][:n], float), np.zeros(n))

    me = np.array(me, float)
    return RobotContext(
        robot_id=robot_id,
        is_yellow=True,
        my_state=EntityState(me, np.zeros(3)),
        ball=entity(ball, 2),
        teammates={i: entity(p, 3) for i, p in (teammates or {}).items()},
        opponents={},
        has_possession=ball_at_kicker(me, np.array(ball, float)),
        preferred_teammate=next(iter(teammates or {}), None),
    )


def record_one_frame(tmp_path, machine, ctx, runs=4):
    """Run a behavior several times on the same vision frame, as the main loop does."""
    recorder = DatasetRecorder(tmp_path)
    sent = []

    class Sender:
        def send_command(self, command):
            recorder.record_command(True, command)
            sent.append(command.kick)

    movement = RobotMovement()
    world = SimpleNamespace(robots={}, ball=ctx.ball, frame_number=1)
    recorder.begin_tick(world, 0.0)
    for _ in range(runs):
        movement.observe(ctx, 1)
        machine.execute(ctx, sender=Sender(), movement=movement, spawner=SPAWNER)
    recorder.begin_tick(SimpleNamespace(robots={}, ball=ctx.ball, frame_number=6), 0.1)
    recorder.close()
    rows = [json.loads(line) for line in recorder.path.read_text().splitlines()]
    assert [r["frame_id"] for r in rows] == [1, 6]
    return sent, rows[0]["commands"]["yellow"][str(ctx.robot_id)]


@pytest.mark.parametrize(
    "machine, me, ball, teammates",
    [
        (PassingStateMachine, (0, 0, math.pi), (-105, 0), {3: (-2500, 0)}),
        (ShootingStateMachine, (0, 0, math.pi), (-105, 0), {3: (-2500, 2000)}),
        (KickToGoalStateMachine, (-2500, 0, math.pi), (-2605, 0), {1: (2500, 0)}),
    ],
)
def test_every_kick_is_recorded_in_the_frame_in_which_it_happens(
    tmp_path, machine, me, ball, teammates
):
    """The recorder used to keep only the first run per frame and missed most kicks."""
    sent, recorded = record_one_frame(tmp_path, machine(), context(me, ball, teammates))
    assert max(sent) > 0
    assert recorded["kick"] == pytest.approx(max(sent), abs=1e-3)


def test_goalkeeper_pass_is_recorded_and_ends_with_the_ball(tmp_path):
    ctx = context((4000, 0, math.pi), (3895, 0), {2: (1000, 0)}, robot_id=0)
    machine = gd.GoalieDistributionStateMachine()
    machine.plan.start = 1.0  # (time.time()) it has had the ball for a while
    sent, recorded = record_one_frame(tmp_path, machine, ctx)
    assert recorded["kick"] == pytest.approx(max(sent), abs=1e-3) and recorded["kick"] > 3
    # next frame: the ball is on its way, so there is nothing left to kick
    gone = context((4000, 0, math.pi), (3500, 0), {2: (1000, 0)}, robot_id=0)
    sent, recorded = record_one_frame(tmp_path, machine, gone)
    assert max(sent) == 0 and recorded["kick"] == 0


def test_a_kick_is_not_overwritten_but_other_commands_are(tmp_path):
    recorder = DatasetRecorder(tmp_path)
    world = SimpleNamespace(robots={}, ball=EntityState(np.zeros(2), np.zeros(2)), frame_number=1)
    recorder.record_command(True, RobotCommand(1, vx=9))  # no row is open yet
    recorder.begin_tick(world, 0.0)
    recorder.record_command(True, RobotCommand(1, vx=1.0))
    recorder.record_command(True, RobotCommand(1, vx=0.3, kick=6))
    recorder.record_command(True, RobotCommand(1, vx=2.0))
    recorder.record_command(False, RobotCommand(1, vx=1.0))
    recorder.record_command(False, RobotCommand(1, vx=2.0))
    recorder.close()
    row = json.loads(recorder.path.read_text())
    assert (row["commands"]["yellow"]["1"]["kick"], row["commands"]["yellow"]["1"]["vx"]) == (
        6.0,
        0.3,
    )
    assert row["commands"]["blue"]["1"]["vx"] == 2.0  # the last one: grSim applies it for longest
