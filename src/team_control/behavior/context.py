"""Robot context and world state - shared data structures for robot state machines."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from shapely.geometry import Point, Polygon

from team_control.motion.path_planner import (
    FIELD_HALF_LENGTH,
    FIELD_HALF_WIDTH,
    ROBOT_RADIUS,
    defense_zone,
)

if TYPE_CHECKING:
    from team_control.world.model import WorldModel
# Configuration Constants

POSSESSION_THRESHOLD = 120  # mm - distance threshold for ball possession
KICKER_HALF_WIDTH = 45  # mm - the ball has to be this close to the middle of the kicker


def ball_at_kicker(robot: np.ndarray, ball: np.ndarray) -> bool:
    """The robot has the ball: it is close and in front of the kicker.

    A ball that touches the side or the back of the robot is just as close, but the robot can
    neither turn with it nor kick it.
    """
    dx, dy = float(ball[0] - robot[0]), float(ball[1] - robot[1])
    c, s = math.cos(robot[2]), math.sin(robot[2])
    in_front, sideways = dx * c + dy * s, abs(dy * c - dx * s)
    close = math.hypot(dx, dy) < POSSESSION_THRESHOLD
    return close and in_front > 0 and sideways < KICKER_HALF_WIDTH


@dataclass(slots=True, frozen=True)
class EntityState:
    """Position and velocity of an entity (robot or ball).

    For robots: position is [x, y, orientation], velocity is [vx, vy, vw]
    For ball: position is [x, y], velocity is [vx, vy]
    """

    position: np.ndarray
    velocity: np.ndarray

    def __post_init__(self):
        """Validate array shapes."""
        if self.position.shape[0] not in (2, 3):
            raise ValueError(f"position must have shape (2,) or (3,), got {self.position.shape}")
        if self.velocity.shape[0] not in (2, 3):
            raise ValueError(f"velocity must have shape (2,) or (3,), got {self.velocity.shape}")


@dataclass(slots=True)
class RobotContext:
    """Context object containing all information needed for robot state transitions.

    This is an immutable snapshot of world state at a single point in time.
    Passed to all state machines during execution.
    """

    robot_id: int
    is_yellow: bool
    my_state: EntityState  # My position and velocity
    ball: EntityState  # Ball position and velocity
    teammates: dict[int, EntityState]  # Other robots on my team (excluding self)
    opponents: dict[int, EntityState]  # All robots on opposing team
    has_possession: bool
    preferred_teammate: int | None = None

    def __post_init__(self):
        """Validate shapes and constraints."""
        # Robot positions should be [x, y, orientation]
        if self.my_state.position.shape != (3,):
            raise ValueError(
                f"my_state.position must have shape (3,), got {self.my_state.position.shape}"
            )

        # Ball position should be [x, y]
        if self.ball.position.shape != (2,):
            raise ValueError(f"ball.position must have shape (2,), got {self.ball.position.shape}")


# Role area definitions for each robot ID (excluding goalie=0 who has special rules)
# These must match the areas defined in each role file
_ROLE_AREAS_BY_ID: dict[int, RoleArea] = {}  # Populated after RoleArea is defined


def _init_role_areas():
    """Initialize role area mappings after RoleArea class is defined."""
    global _ROLE_AREAS_BY_ID
    _ROLE_AREAS_BY_ID = {
        1: RoleArea(x_min=1500.0, x_max=4500.0, y_min=-3000.0, y_max=3000.0),  # Defender
        2: RoleArea(x_min=-1500.0, x_max=1500.0, y_min=-3000.0, y_max=3000.0),  # Midfielder
        3: RoleArea(x_min=-4500.0, x_max=-1500.0, y_min=-3000.0, y_max=3000.0),  # Striker
    }


def teammate_can_chase_ball(
    teammate_id: int, ball_x: float, ball_y: float, is_yellow: bool
) -> bool:
    """
    Check if a teammate's role area contains the ball position.
    Used to filter "closest" checks - only compare against teammates who could actually chase.

    Args:
        teammate_id: Robot ID of the teammate
        ball_x, ball_y: Ball position
        is_yellow: True if yellow team

    Returns:
        True if the teammate's zone contains the ball (and thus they could chase it)
    """
    if teammate_id == 0:  # Goalie never chases
        return False
    if teammate_id not in _ROLE_AREAS_BY_ID:
        return False

    area = _ROLE_AREAS_BY_ID[teammate_id].for_team(is_yellow)

    # Simple bounds check (don't need full is_point_legal with defense area checks)
    return area.x_min <= ball_x <= area.x_max and area.y_min <= ball_y <= area.y_max


@dataclass(frozen=True)
class RoleArea:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    defense_x: float | None = None
    defense_y_half: float | None = None

    def for_team(self, is_yellow: bool) -> RoleArea:
        if is_yellow:
            return self

        xmin = -self.x_max
        xmax = -self.x_min

        return RoleArea(
            x_min=min(xmin, xmax),
            x_max=max(xmin, xmax),
            y_min=self.y_min,
            y_max=self.y_max,
            defense_x=(-self.defense_x if self.defense_x is not None else None),
            defense_y_half=self.defense_y_half,
        )

    def is_point_legal(
        self, context: RobotContext, x: float, y: float, is_goalie: bool = False
    ) -> bool:
        from team_control.motion.obstacles.helpers import (
            defense_area_polygon_for_team,
        )

        area = self.for_team(context.is_yellow)

        # 1) Rectangle bounds
        if not (area.x_min <= x <= area.x_max and area.y_min <= y <= area.y_max):
            return False

        # 2) Defense exclusion (unless goalie)
        if not is_goalie:
            # Own defense area
            own_poly = Polygon(defense_area_polygon_for_team(context.is_yellow))
            if Point(x, y).within(own_poly):
                return False

            # Opponent defense area
            opp_poly = Polygon(defense_area_polygon_for_team(not context.is_yellow))
            if Point(x, y).within(opp_poly):
                return False

        return True

    def project_to_legal_area(
        self,
        context: RobotContext,
        x: float,
        y: float,
        is_goalie: bool = False,
        for_kicker: bool = False,
    ) -> np.ndarray:
        """
        Projects (x, y) into the nearest legal point inside the role area and within field.

        (x, y) is a position for the robot's centre, so its whole body stays legal. With
        for_kicker it is where the kicker should go (the ball): that point only has to be
        legal itself, and RobotMovement.go_to keeps the body legal. Otherwise a ball right
        next to a line or a defense area could never be reached.
        """
        area = self.for_team(context.is_yellow)
        margin = 0.0 if for_kicker else ROBOT_RADIUS + 10.0  # extra 10mm margin

        # 1) Clamp to the field, then to the role area rectangle
        cx = float(np.clip(x, -FIELD_HALF_LENGTH + margin, FIELD_HALF_LENGTH - margin))
        cy = float(np.clip(y, -FIELD_HALF_WIDTH + margin, FIELD_HALF_WIDTH - margin))
        cx = float(np.clip(cx, area.x_min, area.x_max))
        cy = float(np.clip(cy, area.y_min, area.y_max))

        # 2) If inside a defense area and not allowed, leave it by the shortest way
        if not is_goalie:
            for side in (1.0, -1.0):
                cx, cy = defense_zone(side, margin - ROBOT_RADIUS).nearest_outside((cx, cy))

        return np.array([cx, cy], dtype=float)


# Initialize role area mappings now that RoleArea is defined
_init_role_areas()


class WorldState:
    """Single source of truth for world state across all robots.

    Tracks state history to compute velocities. Updated once per frame in the main process.
    Provides RobotContext views for individual robots.
    """

    def __init__(self):
        """Initialize world state with empty data."""
        # Current state
        self._ball: EntityState = EntityState(
            position=np.zeros(2, dtype=np.float32), velocity=np.zeros(2, dtype=np.float32)
        )
        # (is_yellow: bool, robot_id: int) -> EntityState
        self._robots: dict[tuple[bool, int], EntityState] = {}

        # History for velocity computation
        self._prev_ball_pos: np.ndarray | None = None
        self._prev_robot_positions: dict[tuple[bool, int], np.ndarray] = {}
        self._prev_timestamp: float | None = None
        self.frame_number: int = -1

    def update(self, wm: WorldModel, timestamp: float) -> None:
        """Update world state from world model.

        Args:
            wm: WorldModel instance with latest vision data
            timestamp: Current timestamp in seconds
        """
        # Compute time delta
        dt = (timestamp - self._prev_timestamp) if self._prev_timestamp is not None else 0.0

        # Update ball
        ball_pos = wm.get_latest_frame().ball.position
        if self._prev_ball_pos is not None and dt > 0:
            ball_vel = (ball_pos - self._prev_ball_pos) / dt
        else:
            ball_vel = np.zeros(2, dtype=np.float32)
        self._ball = EntityState(position=ball_pos, velocity=ball_vel)

        # Update robots - collect all visible robots from world model
        new_robots: dict[tuple[bool, int], EntityState] = {}

        # Helper to process robots for a team
        for is_yellow in [True, False]:
            for robot_id in range(16):  # SSL allows robot IDs 0-15
                try:
                    robot = wm.get_yellow_robots(is_yellow=is_yellow, robot_id=robot_id)
                    if robot is None:
                        continue
                    robot_pos: np.ndarray = robot.position  # type: ignore
                    robot_key = (is_yellow, robot_id)

                    # Compute velocity
                    if robot_key in self._prev_robot_positions and dt > 0:
                        delta = robot_pos - self._prev_robot_positions[robot_key]
                        # orientation wraps at +-pi: take the short way round
                        delta[2] = (delta[2] + np.pi) % (2 * np.pi) - np.pi
                        robot_vel = delta / dt
                    else:
                        robot_vel = np.zeros(3, dtype=np.float32)

                    new_robots[robot_key] = EntityState(position=robot_pos, velocity=robot_vel)
                    self._prev_robot_positions[robot_key] = robot_pos.copy()
                except Exception:
                    # Robot not visible
                    pass

        self._robots = new_robots

        # Store for next frame
        self._prev_ball_pos = ball_pos.copy()
        self._prev_timestamp = timestamp
        self.frame_number = wm.get_latest_frame().frame_number

    def get_robot_context(self, robot_id: int, is_yellow: bool) -> RobotContext:
        """Build RobotContext for a specific robot.

        Args:
            robot_id: Robot ID (0-15)
            is_yellow: True for yellow team, False for blue team

        Returns:
            RobotContext containing world view for this robot
        """
        my_key = (is_yellow, robot_id)
        my_state = self._robots.get(my_key)

        if my_state is None:
            raise ValueError(
                f"Robot {robot_id} ({'yellow' if is_yellow else 'blue'}) not found in world state"
            )

        # Build teammates dict (same team, excluding self)
        teammates = {
            rid: state
            for (team_is_yellow, rid), state in self._robots.items()
            if team_is_yellow == is_yellow and rid != robot_id
        }

        # Build opponents dict (opposite team)
        opponents = {
            rid: state
            for (team_is_yellow, rid), state in self._robots.items()
            if team_is_yellow != is_yellow
        }

        # Check possession
        has_possession = ball_at_kicker(my_state.position, self._ball.position)

        return RobotContext(
            robot_id=robot_id,
            is_yellow=is_yellow,
            my_state=my_state,
            ball=self._ball,
            teammates=teammates,
            opponents=opponents,
            has_possession=has_possession,
        )

    @property
    def ball(self) -> EntityState:
        """Get current ball state."""
        return self._ball

    @property
    def robots(self) -> dict[tuple[bool, int], EntityState]:
        """All visible robots, keyed by (is_yellow, robot_id)."""
        return dict(self._robots)

    def get_robot_state(self, robot_id: int, is_yellow: bool) -> EntityState | None:
        """Get state of a specific robot, or None if not visible."""
        return self._robots.get((is_yellow, robot_id))
