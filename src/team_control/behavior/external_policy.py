"""Drive a team with an external policy (e.g. a trained network) instead of the scripted roles.

team_control never imports the policy's framework itself: the policy is loaded by
name, only when asked for, e.g.

    python -m team_control 127.0.0.1 --ball --blue-policy /path/to/best.pt

calls `load_policy("/path/to/best.pt", "blue")` from the module named by
--policy-loader (default: ssl_learning.deploy.policy:load_policy).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from team_control.behavior.context import WorldState
    from team_control.network.robot_command import RobotCommand

DEFAULT_LOADER = "ssl_learning.deploy.policy:load_policy"


class ExternalPolicy(Protocol):
    def act(self, world_state: WorldState) -> dict[int, RobotCommand]:
        """Commands for this team's robots, keyed by robot ID. Called once per new world state."""
        ...

    # Optional: `def reset(self) -> None`, called after robots or ball are teleported
    # (stoppage restarts), e.g. to clear a frame history.
    # Optional: `def stoppage(self, why: str) -> None`, called before that, with why = goal_blue,
    # goal_yellow, ball_out, episode_timeout, no_progress or wants_restart.
    # Optional: `wants_restart: bool`; while True (with --ball), team_control starts a new
    # episode right after this world state, e.g. when a learning policy has paused to train.
    # Optional: `waiting: bool`; while True, the robots of a scripted team stand still as well.


def load_external_policy(loader: str, checkpoint: str, team: str) -> ExternalPolicy:
    """Import `module:function` and call function(checkpoint, team)."""
    module_name, _, attr = loader.partition(":")
    if not attr:
        raise ValueError(f"--policy-loader must look like module:function, got {loader!r}")
    try:
        factory = getattr(importlib.import_module(module_name), attr)
    except ImportError as e:
        raise SystemExit(
            f"Cannot import {module_name!r} for the {team} policy ({e}). Run team_control from an "
            "environment where it is installed, e.g. the thesis venv with team_control installed into it."
        ) from e
    return factory(checkpoint, team)
