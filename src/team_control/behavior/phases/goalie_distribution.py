"""Goalie distribution: what the goalie does with the ball, and where teammates offer themselves.

The goalie keeps the ball on its dribbler, turns with it towards the best open
teammate and passes with a speed matched to the distance. A teammate is open
when no opponent can reach the passing lane before the ball (the clearance an
opponent needs grows along the lane) and nobody stands right next to it. While
nobody is open, the goalie waits with the ball and keeps facing the most
promising teammate, so the defender and midfielder (which move to outlet
positions, see OutletStateMachine) have time to get free. Only after
HOLD_LIMIT seconds does it clear the ball into the most open space upfield,
never just at the opponent goal.

The goalie barely moves while it has the ball (an SSL robot must not dribble the
ball further than 1 m), and opponents cannot enter the defence area, so holding
the ball there is safe.

Positions are in mm, the team_control field frame (yellow defends +x); kick
speeds in m/s, at most 6.5 (the SSL limit).
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from team_control.behavior.context import RobotContext, RoleArea
from team_control.behavior.phases.ball_handling import (
    KICK_PUSH,
    InterceptingState,
    PositioningState,
    calculate_receiver_position,
    is_path_blocked,
    should_intercept,
)
from team_control.motion.obstacles.helpers import ball_in_defense_area, check_possession
from team_control.network.robot_command import MAX_KICK_SPEED, RobotCommand
from team_control.utils.state_machine import State, StateMachine

logger = logging.getLogger(__name__)

FIELD_HALF_LENGTH = 4500.0  # mm, division B
FIELD_HALF_WIDTH = 3000.0  # mm

# Pass options
MIN_PASS_DISTANCE = 900.0  # mm, closer than this is no real pass
MAX_PASS_DISTANCE = 6500.0  # mm
MAX_BACKWARD = (
    200.0  # mm, a receiver may be at most this much closer to our goal line than the goalie
)
LANE_CLEARANCE = (
    220.0  # mm, an opponent this close to the lane blocks it (robot + ball radius + margin)
)
LANE_CLEARANCE_SLOPE = (
    0.25  # extra clearance per mm along the lane: opponents move while the ball rolls
)
MIN_RECEIVER_SPACE = 450.0  # mm, an opponent closer than this to the receiver marks it
RECEIVER_READY_SPEED = 400.0  # mm/s, only pass to a teammate that has (almost) stopped moving
SWITCH_MARGIN = 0.15  # score a new target needs over the current one before the goalie turns away
W_PROGRESS, W_LANE, W_SPACE = 1.0, 0.6, 0.4  # score weights

# Timing
SETTLE_TIME = 0.3  # s with the ball before the first kick, so it sits on the dribbler
HOLD_LIMIT = 4.0  # s without an open teammate before clearing
LOST_GRACE = 0.3  # s without possession before the goalie gives up the ball (see Goalkeeper)

# Turning with the ball and kicking
TURN_SPEED = 2.5  # rad/s, faster turns lose the ball from the dribbler
TURN_ACCELERATION = 4.0  # rad/s^2
MAX_KICK_TURN_RATE = 1.0  # rad/s, only kick when (almost) no longer turning
AIM_ERROR_AT_RECEIVER = 200.0  # mm, allowed miss at the receiver, sets the alignment tolerance
AIM_TOLERANCE = (0.04, 0.15)  # rad
ROLLING_DECELERATION = 0.7  # m/s^2, measured in grSim
KICK_EFFICIENCY = 0.71  # the ball slides first and then rolls at 5/7 of the speed of the kick
ARRIVAL_SPEED = 2.8  # m/s, ball speed when it reaches the receiver (faster balls bounce off)
PASS_SPEED = (3.0, MAX_KICK_SPEED)  # m/s, speed of the kick
CLEAR_DEPTH = 4500.0  # mm from our goal line (midfield): where a clearance is aimed
CLEAR_ARRIVAL_SPEED = 3.0  # m/s

# Outlets (defender and midfielder positions while our goalie has the ball)
DEFENDER_OUTLET = (1600.0, 2100.0)  # (depth from our goal line, |y|) in mm
MIDFIELDER_OUTLET = (4000.0, 1300.0)
SIDE_HYSTERESIS = 400.0  # mm of extra space the other side needs before switching
OUTLET_MAX_SPEED = 2500.0  # mm/s


@dataclass(frozen=True)
class PassOption:
    """One teammate as a pass target."""

    robot_id: int
    target: np.ndarray  # where to pass (the receiver's position), mm
    distance: float  # mm
    lane_margin: float  # mm by which the lane is clear (negative: blocked)
    receiver_space: float  # mm to the receiver's nearest opponent
    score: float

    @property
    def open(self) -> bool:
        """Lane clear and receiver unmarked."""
        return self.lane_margin > 0 and self.receiver_space > MIN_RECEIVER_SPACE


@dataclass(frozen=True)
class Kick:
    """A decided kick."""

    target: np.ndarray  # mm
    speed: float  # m/s
    tolerance: float  # rad
    reason: str


@dataclass
class DistributionPlan:
    """Shared by the distribution states: chosen target, and since when the goalie has the ball."""

    start: float | None = None
    target_id: int | None = None
    aim: np.ndarray | None = None
    kick: Kick | None = None


# -- geometry (pure functions, unit tested) -----------------------------------


def depth(own_goal_x: float, xy) -> float:
    """Distance (mm) of a point in front of our goal line, along the field."""
    return math.copysign(1.0, own_goal_x) * (own_goal_x - xy[0])


def lane_margin(start, end, opponents: Iterable) -> float:
    """By how much (mm) the lane start -> end is clear of opponents (negative: blocked).

    An opponent at distance s along the lane needs to be further than
    LANE_CLEARANCE + LANE_CLEARANCE_SLOPE * s from it, as it can move while the ball rolls.
    """
    start, end = np.asarray(start[:2], float), np.asarray(end[:2], float)
    lane = end - start
    length = float(np.linalg.norm(lane))
    if length < 1.0:
        return float("inf")
    direction = lane / length
    margin = float("inf")
    for opponent in opponents:
        rel = np.asarray(opponent[:2], float) - start
        along = float(rel @ direction)
        if along < 0.0 or along > length + LANE_CLEARANCE:
            continue  # behind the passer or beyond the receiver
        across = abs(float(rel[0] * direction[1] - rel[1] * direction[0]))
        margin = min(margin, across - (LANE_CLEARANCE + LANE_CLEARANCE_SLOPE * min(along, length)))
    return margin


def pass_options(
    passer, teammates: dict[int, Any], opponents: list, own_goal_x: float
) -> list[PassOption]:
    """All teammates worth passing to, best first."""
    passer = np.asarray(passer[:2], float)
    options = []
    for robot_id, position in teammates.items():
        target = np.asarray(position[:2], float)
        distance = float(np.linalg.norm(target - passer))
        if not MIN_PASS_DISTANCE <= distance <= MAX_PASS_DISTANCE:
            continue
        if depth(own_goal_x, target) < depth(own_goal_x, passer) - MAX_BACKWARD:
            continue  # never back towards our own goal line
        margin = lane_margin(passer, target, opponents)
        space = min(
            (float(np.linalg.norm(np.asarray(o[:2]) - target)) for o in opponents), default=1e9
        )
        score = (
            W_PROGRESS * depth(own_goal_x, target) / (2 * FIELD_HALF_LENGTH)
            + W_LANE * float(np.clip(margin / 1000.0, -1.0, 1.0))
            + W_SPACE * float(np.clip(space / 1500.0, 0.0, 1.0))
        )
        options.append(PassOption(robot_id, target, distance, margin, space, score))
    return sorted(options, key=lambda o: -o.score)


def choose_option(options: list[PassOption], current_id: int | None) -> PassOption | None:
    """The best option, but stay with the current target unless another one is clearly better."""
    if not options:
        return None
    best = next((o for o in options if o.open), options[0])
    current = next((o for o in options if o.robot_id == current_id), None)
    if (
        current is not None
        and current.open == best.open
        and current.score > best.score - SWITCH_MARGIN
    ):
        return current
    return best


def clearance_target(passer, opponents: list, own_goal_x: float) -> np.ndarray:
    """The most open point at midfield depth (ties go to the wings, away from the middle)."""
    side = math.copysign(1.0, own_goal_x)
    x = own_goal_x - side * CLEAR_DEPTH
    candidates = [
        np.array([x, y]) for y in np.linspace(-FIELD_HALF_WIDTH + 400, FIELD_HALF_WIDTH - 400, 23)
    ]
    return max(
        candidates, key=lambda c: (min(lane_margin(passer, c, opponents), 3000.0), abs(c[1]))
    )


def pass_speed(distance_mm: float, arrival: float = ARRIVAL_SPEED) -> float:
    """Kick speed to command (m/s) so the ball still rolls at `arrival` m/s after distance_mm."""
    ball_speed = math.sqrt(arrival**2 + 2.0 * ROLLING_DECELERATION * distance_mm / 1000.0)
    return float(np.clip(ball_speed / KICK_EFFICIENCY, *PASS_SPEED))


def aim_tolerance(distance_mm: float) -> float:
    """Allowed heading error (rad) for a kick over distance_mm."""
    return float(np.clip(math.atan2(AIM_ERROR_AT_RECEIVER, distance_mm), *AIM_TOLERANCE))


def heading_error(context: RobotContext, target) -> float:
    """Angle (rad) from the robot's heading to the target, in [-pi, pi]."""
    x, y, theta = context.my_state.position
    error = math.atan2(target[1] - y, target[0] - x) - theta
    return math.atan2(math.sin(error), math.cos(error))


def goal_line_x(context: RobotContext) -> float:
    """x of our own goal line."""
    return FIELD_HALF_LENGTH if context.is_yellow else -FIELD_HALF_LENGTH


def own_goalie_has_ball(context: RobotContext) -> bool:
    """The ball is in our defence area: our goalie has it or is about to get it."""
    return bool(ball_in_defense_area(context, context.ball.position)) and not any(
        check_possession(context.ball.position, o.position) for o in context.opponents.values()
    )


# -- goalie states --------------------------------------------------------------


class HoldAndAimState(State[RobotContext]):
    """Keep the ball, turn with it towards the chosen teammate, decide when to kick."""

    def __init__(self, plan: DistributionPlan, role_area: RoleArea | None = None):
        self.plan = plan
        self.role_area = role_area

    def handle_transition(self, context: RobotContext) -> type[State[RobotContext]] | None:
        if not context.has_possession:
            return None  # the role gives the ball up after LOST_GRACE
        kick = self._update_plan(context)
        turning = abs(float(context.my_state.velocity[2]))
        if (
            kick
            and abs(heading_error(context, kick.target)) < kick.tolerance
            and turning < MAX_KICK_TURN_RATE
        ):
            logger.debug("R%s goalie: %s at %.1f m/s", context.robot_id, kick.reason, kick.speed)
            return DistributionKickState
        return None

    def _update_plan(self, context: RobotContext) -> Kick | None:
        plan = self.plan
        now = time.time()
        plan.start = plan.start or now
        held = now - plan.start
        me = context.my_state.position
        goal_x = goal_line_x(context)
        opponents = [o.position for o in context.opponents.values()]
        teammates = {i: t.position for i, t in context.teammates.items()}
        best = choose_option(pass_options(me, teammates, opponents, goal_x), plan.target_id)
        plan.target_id = best.robot_id if best else None
        ready = best is not None and (
            float(np.linalg.norm(context.teammates[best.robot_id].velocity[:2]))
            < RECEIVER_READY_SPEED
        )

        if best is not None and best.open and ready and held >= SETTLE_TIME:
            plan.kick = Kick(
                best.target,
                pass_speed(best.distance),
                aim_tolerance(best.distance),
                f"pass to {best.robot_id}",
            )
        elif held > HOLD_LIMIT:
            target = clearance_target(me, opponents, goal_x)
            distance = float(np.linalg.norm(target - me[:2]))
            plan.kick = Kick(
                target, pass_speed(distance, CLEAR_ARRIVAL_SPEED), aim_tolerance(distance), "clear"
            )
        else:
            plan.kick = None
        upfield = np.array([goal_x - math.copysign(CLEAR_DEPTH, goal_x), 0.0])
        plan.aim = plan.kick.target if plan.kick else (best.target if best else upfield)
        return plan.kick

    def execute(self, context: RobotContext, **kwargs: Any) -> None:
        sender = kwargs["sender"]
        movement = kwargs["movement"]
        me = context.my_state.position
        if not context.has_possession:  # ball slipped off the dribbler: get it back gently
            vx, vy = movement.go_to(
                me, context.ball.position[:2], kicker_to_target=True, max_speed=800
            )
            w = movement.face_towards(me, context.ball.position)
            sender.send_command(RobotCommand(context.robot_id, vx, vy, w, kick=0, dribble=1))
            return
        aim = self.plan.aim if self.plan.aim is not None else context.ball.position
        w = movement.face_towards(
            me, aim, max_angular_speed=TURN_SPEED, max_angular_acceleration=TURN_ACCELERATION
        )
        vx, vy = 0.0, 0.0
        if self.role_area is not None:  # only move to get back inside the goalie's area
            legal = self.role_area.project_to_legal_area(context, me[0], me[1], is_goalie=True)
            if np.linalg.norm(legal - me[:2]) > 20.0:
                vx, vy = movement.go_to(me, legal, max_speed=300)
        sender.send_command(RobotCommand(context.robot_id, vx, vy, w, kick=0, dribble=1))


class DistributionKickState(State[RobotContext]):
    """Kick along the current heading (the role leaves the phase once the ball is gone)."""

    def __init__(self, plan: DistributionPlan):
        self.plan = plan

    def handle_transition(self, context: RobotContext) -> type[State[RobotContext]] | None:
        kick = self.plan.kick
        if kick is None or (
            context.has_possession and abs(heading_error(context, kick.target)) > 2 * kick.tolerance
        ):
            return HoldAndAimState  # turned away before the kick happened
        return None

    def execute(self, context: RobotContext, **kwargs: Any) -> None:
        # Once the ball is gone, only wait: a kick command without a ball means nothing.
        kicking = self.plan.kick is not None and context.has_possession
        speed = self.plan.kick.speed if kicking else 0.0
        push = KICK_PUSH if kicking else 0.0
        kwargs["sender"].send_command(
            RobotCommand(context.robot_id, push, 0.0, 0.0, kick=speed, dribble=0)
        )


class GoalieDistributionStateMachine(StateMachine[RobotContext]):
    """Goalie with the ball: hold and aim, then pass (or clear after HOLD_LIMIT)."""

    def __init__(self, role_area: RoleArea | None = None):
        self.plan = DistributionPlan()
        super().__init__(initial_state=HoldAndAimState(self.plan, role_area))
        self.register_state(DistributionKickState(self.plan))


# -- outlets for the field players ------------------------------------------------


def outlet_spot(
    context: RobotContext, spot: tuple[float, float], current_side: float
) -> tuple[np.ndarray, float]:
    """An outlet at (depth, |y|) on the side with more space; returns (position, side)."""
    goal_x = goal_line_x(context)
    x = goal_x - math.copysign(spot[0], goal_x)

    def space(side: float) -> float:
        point = np.array([x, side * spot[1]])
        return min(
            (float(np.linalg.norm(o.position[:2] - point)) for o in context.opponents.values()),
            default=1e9,
        )

    side = current_side or math.copysign(1.0, context.my_state.position[1] or 1.0)
    if space(-side) > space(side) + SIDE_HYSTERESIS:
        side = -side
    return np.array([x, side * spot[1]]), side


class OutletPositioningState(State[RobotContext]):
    """Go to an outlet position facing the ball, sidestepping out of blocked lanes."""

    def __init__(self, role_area: RoleArea, spot: tuple[float, float]):
        self.role_area = role_area
        self.spot = spot
        self.side = 0.0

    def handle_transition(self, context: RobotContext) -> type[State[RobotContext]] | None:
        if should_intercept(
            context.ball.position, context.ball.velocity, context.my_state.position
        ):
            return OutletInterceptingState
        return None

    def execute(self, context: RobotContext, **kwargs: Any) -> None:
        sender, movement, spawner = kwargs["sender"], kwargs["movement"], kwargs["spawner"]
        target, self.side = outlet_spot(context, self.spot, self.side)
        passer = context.ball.position[:2]
        blocker = next(
            (o for o in context.opponents.values() if is_path_blocked(passer, target, o.position)),
            None,
        )
        if blocker is not None:
            shifted = calculate_receiver_position(
                target,
                passer,
                blocker,
                spawner.field_x_min,
                spawner.field_x_max,
                spawner.field_y_min,
                spawner.field_y_max,
            )
            if shifted is not None:
                target = shifted
        tx, ty = self.role_area.project_to_legal_area(context, target[0], target[1])
        obstacles = [
            tuple(r.position[:2])
            for r in [*context.opponents.values(), *context.teammates.values()]
        ]
        vx, vy = movement.go_to(
            context.my_state.position,
            (tx, ty),
            max_speed=OUTLET_MAX_SPEED,
            static_obstacles=obstacles,
        )
        w = movement.face_towards(context.my_state.position, context.ball.position)
        sender.send_command(RobotCommand(context.robot_id, vx, vy, w, kick=0, dribble=0))


class OutletInterceptingState(InterceptingState):
    """Receive the pass; afterwards back to the outlet."""

    def handle_transition(self, context: RobotContext) -> type[State[RobotContext]] | None:
        nxt = super().handle_transition(context)
        return OutletPositioningState if nxt is PositioningState else nxt


class OutletStateMachine(StateMachine[RobotContext]):
    """Field player while our goalie has (or is getting) the ball: offer an open passing lane."""

    def __init__(self, role_area: RoleArea, spot: tuple[float, float]):
        super().__init__(initial_state=OutletPositioningState(role_area, spot))
        self.register_state(OutletInterceptingState(role_area))
