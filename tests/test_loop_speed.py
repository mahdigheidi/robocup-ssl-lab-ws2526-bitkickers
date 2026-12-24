"""Checks for what keeps the robots moving when the computer is busy: python -m pytest tests/test_loop_speed.py"""

import math
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from team_control.behavior.context import EntityState
from team_control.behavior.phases.basic import DT, STEPS, interception_point
from team_control.motion.movement import time_to_reach
from team_control.motion.obstacles.helpers import is_safe_from_robots
from team_control.network import ssl_sockets
from team_control.network.proto2 import grSim_Packet_pb2
from team_control.network.robot_command import RobotCommand
from team_control.vision.frame import Frame
from team_control.world.model_runner import wm_runner

# -- interception ----------------------------------------------------------------


def slow_interception_point(context):
    """The search as it was before, one point after the other."""
    (rx, ry), (bx, by), (vx, vy) = (
        context.my_state.position[:2],
        context.ball.position,
        context.ball.velocity,
    )
    best, best_diff = None, float("inf")
    for k in range(1, STEPS + 1):
        x, y = bx + vx * k * DT, by + vy * k * DT
        if not is_safe_from_robots(x, y, [o.position for o in context.opponents.values()]):
            continue
        diff = abs(time_to_reach(math.hypot(x - rx, y - ry)) - k * DT)
        if diff < best_diff:
            best, best_diff = (x, y), diff
    return best or (bx, by)


def test_the_interception_point_is_the_one_of_the_slow_search():
    rng = np.random.default_rng(0)
    for _ in range(300):
        robots = rng.uniform([-4500, -3000, -3], [4500, 3000, 3], (5, 3))
        context = SimpleNamespace(
            my_state=EntityState(position=robots[0], velocity=np.zeros(3)),
            opponents={
                i: EntityState(position=robots[i], velocity=np.zeros(3)) for i in range(1, 5)
            },
            ball=EntityState(
                position=rng.uniform([-4500, -3000], [4500, 3000]),
                velocity=rng.uniform(-6000, 6000, 2),
            ),
        )
        assert interception_point(context) == pytest.approx(slow_interception_point(context))


def test_a_ball_between_the_opponents_is_its_own_interception_point():
    context = SimpleNamespace(
        my_state=EntityState(position=np.array([2000.0, 0.0, 0.0]), velocity=np.zeros(3)),
        opponents={1: EntityState(position=np.array([100.0, 0.0, 0.0]), velocity=np.zeros(3))},
        ball=EntityState(position=np.zeros(2), velocity=np.array([1.0, 0.0])),
    )
    assert interception_point(context) == (0.0, 0.0)


def test_time_to_reach_takes_numbers_and_arrays():
    near, far = 1000.0, 9000.0  # with and without reaching the top speed
    assert time_to_reach(near) == pytest.approx(2 * math.sqrt(near / 1700))
    assert time_to_reach(far) == pytest.approx(far / 3000 + 3000 / 1700)
    assert time_to_reach(np.array([near, far])) == pytest.approx(
        [time_to_reach(near), time_to_reach(far)]
    )


# -- commands at a steady rate ----------------------------------------------------


def fake_sender(keep_alive, is_yellow=True):
    sender = ssl_sockets.GrSimSender(is_yellow=is_yellow)
    sender.keep_alive = keep_alive
    sent = []

    def sendto(data, _):
        commands = grSim_Packet_pb2.grSim_Packet.FromString(data).commands
        sent.append((commands.isteamyellow, commands.robot_commands[0]))

    sender.sock = SimpleNamespace(sendto=sendto, close=lambda: None)
    return sender, sent


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(ssl_sockets.time, "monotonic", lambda: clock.now)
    return clock


def test_the_last_command_is_repeated_without_its_kick(clock):
    keep_alive = ssl_sockets.KeepAlive()
    sender, sent = fake_sender(keep_alive)
    sender.send_command(RobotCommand(1, vx=2.0, vy=0.5, w=1.0, kick=5.0, dribble=1))
    keep_alive.repeat()
    assert len(sent) == 1  # just sent, nothing to repeat
    clock.now += 0.006
    keep_alive.repeat()
    keep_alive.repeat()
    assert [c.kickspeedx for _, c in sent] == [5.0, 0.0]
    team, again = sent[-1]
    assert team and again.id == 1 and again.spinner
    assert (again.veltangent, again.velnormal, again.velangular) == (2.0, 0.5, 1.0)


def test_an_old_command_is_not_repeated(clock):
    keep_alive = ssl_sockets.KeepAlive()
    sender, sent = fake_sender(keep_alive)
    sender.send_command(RobotCommand(1, vx=2.0))
    for _ in range(100):
        clock.now += 0.01
        keep_alive.repeat()
    assert 20 <= len(sent) - 1 <= 25  # for 0.25 s


def test_only_the_newest_command_of_a_robot_is_repeated(clock):
    """In DAgger the scripted team and the network drive the same robot in turn."""
    keep_alive = ssl_sockets.KeepAlive()
    scripted, sent_scripted = fake_sender(keep_alive)
    network, sent_network = fake_sender(keep_alive)
    other_team, sent_other = fake_sender(keep_alive, is_yellow=False)
    scripted.send_command(RobotCommand(1, vx=1.0))
    network.send_command(RobotCommand(1, vx=-1.0))
    other_team.send_command(RobotCommand(1, vx=0.5))
    clock.now += 0.01
    keep_alive.repeat()
    assert [c.veltangent for _, c in sent_scripted] == [1.0]
    assert [c.veltangent for _, c in sent_network] == [-1.0, -1.0]
    assert [(team, c.veltangent) for team, c in sent_other] == [(False, 0.5)] * 2


def test_commands_go_on_while_the_main_loop_calculates():
    keep_alive = ssl_sockets.KeepAlive()
    keep_alive.start()
    sender, _ = fake_sender(keep_alive)
    times = []
    sender.sock.sendto = lambda data, _: times.append(time.perf_counter())
    sender.send_command(RobotCommand(1, vx=2.0))
    end = time.perf_counter() + 0.2
    while time.perf_counter() < end:  # a slow behavior in pure Python
        sum(range(1000))
    assert len(times) > 0.2 * 60  # more than one packet per simulation step


# -- world model process -----------------------------------------------------------


class _Stop(BaseException):
    pass


def test_the_world_model_process_sleeps_between_frames():
    frames = queue.Queue()
    got = []

    def add_new_frame(frame):
        got.append((frame, time.perf_counter()))
        if len(got) == 3:
            raise _Stop

    wm = SimpleNamespace(add_new_frame=add_new_frame)
    sent = []

    def feed():
        for _ in range(3):
            time.sleep(0.1)
            frame = object.__new__(Frame)
            sent.append(time.perf_counter())
            frames.put(frame)

    threading.Thread(target=feed, daemon=True).start()
    cpu = time.process_time()
    with pytest.raises(_Stop):
        wm_runner(wm, frames, queue.Queue())
    assert time.process_time() - cpu < 0.1  # of 0.3 s
    assert all(arrived - put < 0.02 for (_, arrived), put in zip(got, sent))  # and no delay
