"""Robot class - encapsulates a single robot with its role and phase-based behavior."""

import logging
from enum import Enum
from typing import Generic, TypeVar

import numpy as np

from team_control.behavior.context import RobotContext, WorldState
from team_control.behavior.role import Role
from team_control.behavior.roles.goalie import Goalkeeper
from team_control.motion.movement import RobotMovement
from team_control.network.ssl_sockets import GrSimSender
from team_control.sim.spawn_robot import send_robot_to_grsim
from team_control.utils.state_machine import StateMachine

R = TypeVar("R", bound=Role)

logger = logging.getLogger(__name__)


class Robot(Generic[R]):
    """
    A robot with autonomous behavior based on roles and phases.

    Generic over role type R for type safety (e.g., Robot[Attacker], Robot[Goalkeeper]).
    """

    def __init__(self, robot_id: int, is_yellow: bool, role: R):
        """
        Initialize a robot with a strategic role.

        Args:
            robot_id: Robot ID (0-15)
            is_yellow: True if yellow team, False if blue team
            role: Role instance defining strategic behavior
        """
        self.robot_id = robot_id
        self.is_yellow = is_yellow
        self.movement = RobotMovement()
        self.role = role
        self.movement.allow_defense_area = isinstance(role, Goalkeeper)

        # Current state
        self.position: np.ndarray = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.current_phase: Enum = role.get_initial_phase()
        self._phase_machine: StateMachine[RobotContext] = role.create_phase_machine(
            self.current_phase
        )
        self.file_writer = open(
            f'learning_data/{'yellow' if is_yellow else 'blue'}_{robot_id}.txt',
            'w+',
            encoding='utf-8'
        )

    def spawn(self, x: float, y: float, orientation: float = 0.0):
        """
        Spawn robot in simulator at given position.

        Args:
            x: X position in mm
            y: Y position in mm
            orientation: Orientation in radians
        """
        send_robot_to_grsim(
            team_yellow=self.is_yellow, robot_id=self.robot_id, x=x, y=y, orientation=orientation
        )

    def update_position(self, position: np.ndarray):
        """Update robot's current position from world model."""
        self.position = position

    def switch_phase(self, new_phase: Enum):
        """
        Switch to a new tactical phase.

        Args:
            new_phase: Phase enum value from the role's Phase enum
        """
        if new_phase != self.current_phase:
            old_phase = self.current_phase
            self.current_phase = new_phase
            self._phase_machine = self.role.create_phase_machine(new_phase)
            logger.debug(
                "R%s[%s] PHASE: %s -> %s",
                self.robot_id,
                type(self.role).__name__,
                getattr(old_phase, "name", old_phase),
                getattr(new_phase, "name", new_phase),
            )

    @property
    def current_state_name(self) -> str:
        """Get the name of the current state in the active phase machine."""
        return self._phase_machine.get_current_state().__class__.__name__

    def execute_behavior(
        self,
        world_state: WorldState,
        sender: GrSimSender,
        **kwargs,
    ):
        """
        Execute the robot's current phase behavior.

        Args:
            world_state: WorldState instance containing current world state
            sender: grSim command sender
            **kwargs: Additional parameters needed by state machines (e.g., spawner, passing_min_distance)
        """
        # Build context for this robot from world state

        context = world_state.get_robot_context(self.robot_id, self.is_yellow)

        # ROLE decides phase transitions
        if hasattr(self.role, "update_phase"):
            self.role.update_phase(self, context)

        kwargs["file_writer"] = self.file_writer
        kwargs["frame_number"] = world_state.frame_number

        # Execute current phase's state machine
        self._phase_machine.execute(context, sender=sender, movement=self.movement, **kwargs)
