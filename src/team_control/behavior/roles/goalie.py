"""Goalkeeper role."""

import logging
import time
from enum import Enum, auto

import numpy as np

from team_control.behavior.context import RobotContext, RoleArea
from team_control.behavior.phases import GoalieStateMachine
from team_control.behavior.phases.ball_handling import ChasingBallStateMachine
from team_control.behavior.phases.goalie_distribution import (
    LOST_GRACE,
    GoalieDistributionStateMachine,
)
from team_control.behavior.role import Role
from team_control.motion.obstacles.helpers import ball_in_defense_area
from team_control.utils.state_machine import StateMachine

logger = logging.getLogger(__name__)

GOALIE_AREA = RoleArea(
    x_min=3150.0,
    x_max=4500.0,
    y_min=-1200.0,
    y_max=1200.0,
)

ROLE_AREA = GOALIE_AREA
CONTROLLED_BALL_SPEED = 1000.0  # mm/s, slower than this the ball at the goalie is its ball


class Goalkeeper(Role):
    """Keeps goal; gets a ball inside its defence area and distributes it.

    ACTIVE: position between ball and goal. CHASING: ball inside our defence area,
    go and get it. DISTRIBUTING: the goalie has the ball; hold it, turn with it and
    pass to an open teammate, or clear into open space if nobody gets free (see
    behavior/phases/goalie_distribution.py).
    """

    class Phase(Enum):
        ACTIVE = auto()
        CHASING = auto()
        DISTRIBUTING = auto()

    def __init__(self):
        super().__init__()
        self._possession_start = None
        self._lost_since = None

    def get_initial_phase(self):
        return self.Phase.ACTIVE

    def create_phase_machine(self, phase: Phase) -> StateMachine[RobotContext]:
        if phase == self.Phase.ACTIVE:
            return GoalieStateMachine(ROLE_AREA)
        if phase == self.Phase.CHASING:
            return ChasingBallStateMachine(ROLE_AREA, is_goalie=True)
        if phase == self.Phase.DISTRIBUTING:
            return GoalieDistributionStateMachine(ROLE_AREA)
        raise ValueError(f"Unknown phase: {phase}")

    def _yields_ball_to_teammate(self, context: RobotContext) -> bool:
        """Conflict resolution: after 1.5 s at the ball together, the higher ID backs off."""
        my_dist = np.linalg.norm(context.my_state.position[:2] - context.ball.position[:2])
        if my_dist >= 100.0:
            if not context.has_possession:
                self._possession_start = None
            return False
        if self._possession_start is None:
            self._possession_start = time.time()
        conflicting = [
            t_id
            for t_id, t in context.teammates.items()
            if np.linalg.norm(t.position[:2] - context.ball.position[:2]) < 100.0
        ]
        return (
            bool(conflicting)
            and time.time() - self._possession_start > 1.5
            and any(t_id < context.robot_id for t_id in conflicting)
        )

    def update_phase(self, robot, context: RobotContext):
        """Choose the phase from the ball (in our defence area?) and possession."""
        y_defense = ball_in_defense_area(context, context.ball.position)
        if self._yields_ball_to_teammate(context):
            robot.switch_phase(self.Phase.ACTIVE)
            return

        # With the ball under control: distribute it, whichever phase we came from
        # (a shot flying past within the possession distance is not under control)
        controlled = np.linalg.norm(context.ball.velocity) < CONTROLLED_BALL_SPEED
        if context.has_possession and (
            controlled or robot.current_phase == self.Phase.DISTRIBUTING
        ):
            self._lost_since = None
            if robot.current_phase != self.Phase.DISTRIBUTING:
                robot.switch_phase(self.Phase.DISTRIBUTING)
            return

        if robot.current_phase == self.Phase.DISTRIBUTING:
            # Ball gone (passed, or slipped off): give it up after a short grace period,
            # so a flicker of the possession distance does not restart the distribution
            if self._lost_since is None:
                self._lost_since = time.time()
            if time.time() - self._lost_since < LOST_GRACE:
                return
            robot.switch_phase(self.Phase.CHASING if y_defense else self.Phase.ACTIVE)
            return

        # ACTIVE <-> CHASING: go for a ball inside our defence area
        if robot.current_phase == self.Phase.ACTIVE and y_defense:
            robot.switch_phase(self.Phase.CHASING)
        elif robot.current_phase == self.Phase.CHASING and not y_defense:
            robot.switch_phase(self.Phase.ACTIVE)
