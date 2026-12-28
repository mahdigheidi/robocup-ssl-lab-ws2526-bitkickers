"""Checks for data/action_noise.py and the sender hooks: python -m pytest tests/test_action_noise.py"""

import math
import random

import pytest

from team_control.data.action_noise import MAX_SPEED, ActionNoise, DaggerMixer, NoiseConfig
from team_control.network.robot_command import RobotCommand
from team_control.network.ssl_sockets import GrSimSender


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_noise_is_held_then_redrawn():
    clock = Clock()
    noise = ActionNoise(NoiseConfig(hold=(0.5, 0.5)), random.Random(0), clock)
    cmd = RobotCommand(1, 1.0, 0.0, 0.0, kick=0, dribble=0)
    first = noise.perturb(True, cmd)
    clock.t = 0.4
    held = noise.perturb(True, cmd)
    assert (held.vx, held.vy, held.w) == (first.vx, first.vy, first.w)
    clock.t = 0.6
    redrawn = noise.perturb(True, cmd)
    assert (redrawn.vx, redrawn.vy) != (first.vx, first.vy)
    # robots and teams have their own noise
    assert (
        noise.perturb(False, cmd).vx != redrawn.vx
        or noise.perturb(True, RobotCommand(2, 1.0, 0, 0)).vx != redrawn.vx
    )


def test_noise_statistics_and_limits():
    clock = Clock()
    config = NoiseConfig()
    noise = ActionNoise(config, random.Random(1), clock)
    scales, offsets = [], []
    for i in range(4000):
        clock.t = i * 1.0  # every call a new draw
        out = noise.perturb(True, RobotCommand(0, 0.0, 0.0, 0.0, kick=4.5, dribble=1))
        offsets.append(out.vx)
        assert out.kick == 4.5 and out.dribble == 1  # kicks and dribbler untouched
        scaled = noise.perturb(True, RobotCommand(0, 4.0, 0.0, 0.0))
        scales.append(scaled)
        assert math.hypot(scaled.vx, scaled.vy) <= MAX_SPEED + 1e-9
    std = (sum(v * v for v in offsets) / len(offsets)) ** 0.5
    assert std == pytest.approx(config.speed_std, rel=0.1)


def test_slowdowns_happen_about_half_the_time():
    clock = Clock()
    noise = ActionNoise(NoiseConfig(speed_std=0.0, turn_std=0.0), random.Random(2), clock)
    factors = []
    for i in range(2000):
        clock.t = i * 1.0
        factors.append(noise.perturb(True, RobotCommand(0, 2.0, 0.0, 0.0)).vx / 2.0)
    slowed = [f for f in factors if f < 0.999]
    assert 0.45 < len(slowed) / len(factors) < 0.55
    assert min(slowed) >= 0.4 and max(factors) == pytest.approx(1.0)


class FakeRecorder:
    def __init__(self):
        self.commands = []

    def record_command(self, is_yellow, command):
        self.commands.append((is_yellow, command))


def make_sender(is_yellow=True):
    sender = GrSimSender(is_yellow=is_yellow)
    sent = []
    sender.gsc.convert = lambda robot_command, use_team_color: sent.append(robot_command) or b""
    sender.gsc.encode = lambda packet: b""
    sender.send = lambda msg: None
    return sender, sent


def test_sender_records_clean_and_executes_perturbed():
    sender, sent = make_sender()
    sender.recorder = FakeRecorder()
    sender.perturb = lambda is_yellow, c: RobotCommand(c.robot_id, c.vx * 0.5, c.vy, c.w)
    sender.send_command(RobotCommand(3, 2.0, 0.0, 0.0))
    assert sender.recorder.commands[0][1].vx == 2.0  # label: clean
    assert sent[0].vx == 1.0  # executed: perturbed


def test_sender_records_without_sending_when_not_driving():
    sender, sent = make_sender(is_yellow=False)
    sender.recorder = FakeRecorder()
    sender.should_send = lambda is_yellow, robot_id: robot_id != 2
    sender.send_command(RobotCommand(2, 1.0, 0.0, 0.0))
    sender.send_command(RobotCommand(1, 1.0, 0.0, 0.0))
    assert [c.robot_id for _, c in sender.recorder.commands] == [2, 1]  # both labelled
    assert [c.robot_id for c in sent] == [1]  # only robot 1 executed
    assert sender.recorder.commands[0][0] is False


def test_dagger_mixer_shares_and_switching():
    clock = Clock()
    assert not DaggerMixer(0.0, random.Random(0), clock=clock).scripted_drives(True, 1)
    assert DaggerMixer(1.0, random.Random(0), clock=clock).scripted_drives(True, 1)
    mixer = DaggerMixer(0.5, random.Random(3), switch_period=1.0, clock=clock)
    first = mixer.scripted_drives(True, 1)
    clock.t = 0.2
    assert mixer.scripted_drives(True, 1) == first  # held within the period
    shares = []
    for i in range(1, 2001):
        clock.t = i * 2.0  # past every switch
        shares.append(mixer.scripted_drives(True, 1))
        assert mixer.policy_drives(True, 1) != shares[-1]
    assert 0.45 < sum(shares) / len(shares) < 0.55
    with pytest.raises(ValueError):
        DaggerMixer(1.5)


def test_dagger_can_drive_only_one_team():
    mixer = DaggerMixer(0.0, random.Random(0), clock=Clock(), teams={True})
    assert mixer.policy_drives(True, 1) and not mixer.scripted_drives(True, 1)
    assert mixer.scripted_drives(False, 1) and not mixer.policy_drives(False, 1)
