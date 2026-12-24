"""Record (frame_id, world_state, commands) rows for behaviour cloning.

One row per control tick: the world state the team acted on, and the command
each robot was sent while acting on it. Rows are written as JSON Lines (one
JSON object per line), so a crash loses at most the rows not yet flushed and a
file can be read while it is still being written.

Row layout (units in the session's .meta.json):

    {"frame_id": 411,
     "world_state": {"t": 1796480000.05,
                     "ball":   {"pos": [x, y]},
                     "yellow": {"0": {"pos": [x, y, theta]}, ...},
                     "blue":   {"0": {...}, ...},
                     "score":  {"yellow": 0, "blue": 0},
                     "events": []},
     "commands": {"yellow": {"0": {"vx": .., "vy": .., "w": .., "kick": .., "dribble": .., "t": ..}, ...},
                  "blue":   {...}}}

Tick semantics: begin_tick() opens a row when the world model has a new frame, and
the row stays open until the next one. The team runs its behaviors many times per
frame, and a robot often changes its state in the first of these runs: it notices
that it is aligned, and kicks only in the second run. So the row takes every command
of the frame. The last one per robot wins (grSim applies it for longest), except
that a kick is never overwritten: it happens the moment it is sent.

Only vision positions are stored, no velocities: models get motion from a stack
of consecutive rows. The vision frames between two rows are frame_id[i+1] -
frame_id[i] (fixed-rate in grSim), which is a more exact time step than the
wall-clock world_state.t.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from team_control.behavior.context import WorldState
    from team_control.network.robot_command import RobotCommand

SCHEMA_VERSION = 1
DECIMALS = 4

UNITS = {
    "world_state.t": "s (wall clock, time.time())",
    "pos": "mm, mm, rad (global field frame; ball has no angle)",
    "commands.vx/vy": "m/s, robot frame (vx forward, vy left)",
    "commands.w": "rad/s",
    "commands.kick": "kick speed in m/s, 0 = no kick (no chip kicker)",
    "commands.dribble": "0 = off, 1 = on",
    "commands.t": "s, time the RobotCommand was created",
}


def _r(values) -> list[float]:
    return [round(float(v), DECIMALS) for v in values]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


class DatasetRecorder:
    """Writes one JSON line per control tick to <out_dir>/session_<time>.jsonl."""

    def __init__(
        self,
        out_dir: str | Path = "learning_data",
        metadata: dict[str, Any] | None = None,
        flush_every: int = 50,
    ):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = f"session_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
        self.path = out / f"{stem}.jsonl"
        self.meta_path = out / f"{stem}.meta.json"
        self._file = self.path.open("w", encoding="utf-8")
        self._flush_every = flush_every
        self._row: dict[str, Any] | None = None
        self._score = {"yellow": 0, "blue": 0}
        self.rows_written = 0

        meta = {
            "schema_version": SCHEMA_VERSION,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "git": _git_commit(),
            "row_format": "JSON Lines: frame_id, world_state, commands",
            "units": UNITS,
            **(metadata or {}),
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # -- per tick ---------------------------------------------------------
    def begin_tick(self, world_state: WorldState, timestamp: float) -> None:
        """Open a row for the world state the team is about to act on."""
        if self._row is not None:
            self.end_tick()
        teams: dict[str, dict[str, Any]] = {"yellow": {}, "blue": {}}
        for (is_yellow, robot_id), state in sorted(world_state.robots.items()):
            teams["yellow" if is_yellow else "blue"][str(robot_id)] = {"pos": _r(state.position)}
        ball = world_state.ball
        self._row = {
            "frame_id": int(world_state.frame_number),
            "world_state": {
                "t": round(timestamp, 6),
                "ball": {"pos": _r(ball.position)},
                **teams,
                "score": dict(self._score),
                "events": [],
            },
            "commands": {"yellow": {}, "blue": {}},
        }

    def record_command(self, is_yellow: bool, command: RobotCommand) -> None:
        """Store a command for the open row (ignored when no row is open)."""
        if self._row is None:
            return
        team = self._row["commands"]["yellow" if is_yellow else "blue"]
        earlier = team.get(str(command.robot_id))
        if earlier is not None and earlier["kick"] > 0 and command.kick <= 0:
            return  # it has already kicked in this row
        team[str(command.robot_id)] = {
            "vx": round(float(command.vx), DECIMALS),
            "vy": round(float(command.vy), DECIMALS),
            "w": round(float(command.w), DECIMALS),
            "kick": round(float(command.kick), DECIMALS),
            "dribble": int(command.dribble),
            "t": round(command.time_set, 6),
        }

    def add_event(self, name: str) -> None:
        """Attach a game event (e.g. "goal_yellow", "ball_reset") to the open row."""
        if name == "goal_yellow":
            self._score["yellow"] += 1
        elif name == "goal_blue":
            self._score["blue"] += 1
        if self._row is not None:
            self._row["world_state"]["events"].append(name)

    def end_tick(self) -> None:
        """Write the open row, if any (begin_tick does it before it opens the next one)."""
        if self._row is None:
            return
        self._file.write(json.dumps(self._row, separators=(",", ":")) + "\n")
        self._row = None
        self.rows_written += 1
        if self.rows_written % self._flush_every == 0:
            self._file.flush()

    def close(self) -> None:
        self.end_tick()
        self._file.close()
