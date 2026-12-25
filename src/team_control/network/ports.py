"""The UDP ports of a match, so that several matches can run on one computer at the same time.

Every match has a number. Match 0 uses the usual ports of grSim. Every further match uses ports
that are 10 higher than those of the match before:

    match          0      1      2
    vision     10020  10030  10040
    commands   20011  20021  20031

`python -m team_control --match 2` only talks to the grSim of match 2. That grSim needs the same
ports in its settings; scripts/run_ppo.py of the thesis repo starts both together.

The number is kept in an environment variable, because it then also reaches the processes that
team_control starts.
"""

from __future__ import annotations

import os
from argparse import ArgumentParser, ArgumentTypeError
from dataclasses import dataclass, fields

MATCH_VARIABLE = "TEAM_CONTROL_MATCH"
STEP = 10
MAX_MATCH = 27  # the vision port of match 28 would be the control port of match 0


@dataclass(frozen=True)
class Ports:
    """The ports of one match; the default values are those of grSim."""

    vision: int = 10020  # grSim sends the camera data to it
    command: int = 20011  # grSim gets robot commands and teleports on it
    sim_control: int = 10300  # the others are not used by us, but no two grSims can share them
    blue_control: int = 10301
    yellow_control: int = 10302
    blue_status: int = 30011
    yellow_status: int = 30012


def match_number() -> int:
    """The match that this process belongs to."""
    return int(os.environ.get(MATCH_VARIABLE, "0"))


def use_match(number: int) -> None:
    """Make this process, and all processes it starts from now on, part of match `number`."""
    match_ports(number)  # complains about a wrong number
    os.environ[MATCH_VARIABLE] = str(number)


def match_ports(number: int | None = None) -> Ports:
    """The ports of match `number` (default: of the match that this process belongs to)."""
    number = match_number() if number is None else number
    if not 0 <= number <= MAX_MATCH:
        raise ValueError(f"the number of a match is 0 to {MAX_MATCH}, not {number}")
    return Ports(*(field.default + STEP * number for field in fields(Ports)))


def match_label() -> str | None:
    """Part of the names of log files: two matches can start in the same second."""
    return f"match{match_number()}" if match_number() else None


def _match_argument(text: str) -> int:
    try:
        number = int(text)
        match_ports(number)
    except ValueError as error:
        raise ArgumentTypeError(str(error)) from None
    return number


def add_match_argument(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--match",
        type=_match_argument,
        default=match_number(),
        metavar="N",
        help="Number of this match if several run on one computer (0 to "
        f"{MAX_MATCH}, default 0). Each number has its own ports, see network/ports.py",
    )
