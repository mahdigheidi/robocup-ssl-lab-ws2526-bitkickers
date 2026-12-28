"""Noise on the executed commands while recording (DART), and the DAgger driver mix.

DART (Laskey et al., 2017): the scripted robots execute a perturbed command, but
the recorder stores the clean one. Robots therefore drift off the path the
scripted team intended, and the data shows what it does to recover; a clone
trained on it learns to correct its own mistakes instead of only copying a
perfect run. The noise imitates the learner's errors: velocity offsets plus
slowdowns, each held for a while (white noise at 60 Hz would just average out
in the robot's dynamics).

    python -m team_control 127.0.0.1 --ball --record --drill mixed --action-noise

DAgger (Ross et al., 2011): a trained policy drives, and the scripted team only
computes what it would do in the same situation; that command is recorded as
the label. DaggerMixer decides per robot who actually drives (the scripted
team with probability beta), switching about once a second. If the policy
drives only one team, the scripted roles always drive the other one.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Collection
from dataclasses import asdict, dataclass

from team_control.network.robot_command import RobotCommand

MAX_SPEED = 5.0  # m/s, keep perturbed commands within what the robots can do
MAX_TURN = 10.0  # rad/s


@dataclass(frozen=True)
class NoiseConfig:
    """How the executed commands are perturbed (the recorded commands stay clean)."""

    speed_std: float = 0.4  # m/s, offset added to vx and vy
    turn_std: float = 0.5  # rad/s, offset added to w
    slowdown_probability: float = 0.5  # share of hold periods in which the robot is slowed down
    slowdown: tuple[float, float] = (0.4, 1.0)  # speed factor during a slowdown
    hold: tuple[float, float] = (0.3, 0.8)  # s, how long one draw of the noise lasts

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Draw:
    expires: float
    dvx: float
    dvy: float
    dw: float
    scale: float


class ActionNoise:
    """Per-robot noise process; perturb() returns the command to execute."""

    def __init__(
        self,
        config: NoiseConfig | None = None,
        rng: random.Random | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.config = config or NoiseConfig()
        self.rng = rng or random.Random()
        self.clock = clock
        self._draws: dict[tuple[bool, int], _Draw] = {}

    def _draw(self, now: float) -> _Draw:
        c, rng = self.config, self.rng
        slowed = rng.random() < c.slowdown_probability
        return _Draw(
            expires=now + rng.uniform(*c.hold),
            dvx=rng.gauss(0.0, c.speed_std),
            dvy=rng.gauss(0.0, c.speed_std),
            dw=rng.gauss(0.0, c.turn_std),
            scale=rng.uniform(*c.slowdown) if slowed else 1.0,
        )

    def perturb(self, is_yellow: bool, command: RobotCommand) -> RobotCommand:
        now = self.clock()
        key = (is_yellow, command.robot_id)
        draw = self._draws.get(key)
        if draw is None or now >= draw.expires:
            draw = self._draws[key] = self._draw(now)
        vx = draw.scale * command.vx + draw.dvx
        vy = draw.scale * command.vy + draw.dvy
        speed = math.hypot(vx, vy)
        if speed > MAX_SPEED:
            vx, vy = vx * MAX_SPEED / speed, vy * MAX_SPEED / speed
        w = max(-MAX_TURN, min(MAX_TURN, draw.scale * command.w + draw.dw))
        return RobotCommand(command.robot_id, vx, vy, w, kick=command.kick, dribble=command.dribble)


class DaggerMixer:
    """Who drives each robot while recording DAgger data: the scripted team or the policy."""

    def __init__(
        self,
        beta: float,
        rng: random.Random | None = None,
        switch_period: float = 1.0,
        clock: Callable[[], float] = time.time,
        teams: Collection[bool] = (True, False),
    ):
        if not 0.0 <= beta <= 1.0:
            raise ValueError(f"beta must be in [0, 1], got {beta}")
        self.teams = teams  # is_yellow of the teams that the policy drives
        self.beta = beta
        self.rng = rng or random.Random()
        self.switch_period = switch_period
        self.clock = clock
        self._state: dict[
            tuple[bool, int], tuple[float, bool]
        ] = {}  # key -> (next switch, scripted?)

    def scripted_drives(self, is_yellow: bool, robot_id: int) -> bool:
        if is_yellow not in self.teams:
            return True
        now = self.clock()
        key = (is_yellow, robot_id)
        state = self._state.get(key)
        if state is None or now >= state[0]:
            period = self.switch_period * self.rng.uniform(0.5, 1.5)
            state = self._state[key] = (now + period, self.rng.random() < self.beta)
        return state[1]

    def policy_drives(self, is_yellow: bool, robot_id: int) -> bool:
        return not self.scripted_drives(is_yellow, robot_id)
