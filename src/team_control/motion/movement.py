"""Movement control: path around the other robots, speed along it, and rotation."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from team_control.behavior.context import POSSESSION_THRESHOLD
from team_control.motion.path_planner import CONTACT, Zone, defense_zone, plan_path

if TYPE_CHECKING:
    from team_control.behavior.context import EntityState, RobotContext

# Keeping distance (SSL rules: no crash at more than 1.5 m/s, no field player in a defense area)
BRAKING = 3000.0  # mm/s^2 we plan with; the wheels grip up to about 4200 (measured in grSim)
REACTION_TIME = 0.2  # s until a new command has its effect (12 updates per second, delay, grip)
COMMAND_DELAY = 0.075  # s from the world state to the middle of the time its command is valid
KEEP_OFF = 5.0  # mm that always stay free
BRAKE_STEP = 700.0  # mm/s, how far a braking command lies from the current velocity
TOO_FAST = 100.0  # mm/s above the limit from which the robot brakes
MISS = 60.0  # mm between two robots that pass each other safely, plus 5 % of their distance
SIGHT = 5000.0  # mm, robots further away do not matter
WAY_OUT = 5.0  # 1/s: a robot 20 mm inside a defense area leaves it with 100 mm/s at least
MAX_ROBOT_SPEED = 6000.0  # mm/s, a faster "robot" was just teleported

# Dribbling (SSL rules: the ball may move at most 1 m; turning with it adds up to 0.2 m)
MAX_DRIBBLE = 700.0  # mm
DRIBBLE_END = POSSESSION_THRESHOLD + 30.0  # mm between robot and ball: no longer dribbling


def braking_speed(gap: float) -> float:
    """Highest speed (mm/s) from which the robot can still stop within `gap` mm."""
    if gap <= 0.0:
        return 0.0
    lost = BRAKING * REACTION_TIME
    return math.sqrt(lost * lost + 2.0 * BRAKING * gap) - lost


def velocity_of(robot: EntityState) -> tuple[float, float]:
    """Velocity (vx, vy) in mm/s, zero if the robot was just teleported."""
    vx, vy = float(robot.velocity[0]), float(robot.velocity[1])
    return (0.0, 0.0) if math.hypot(vx, vy) > MAX_ROBOT_SPEED else (vx, vy)


def meets(way, velocity, radius: float) -> bool:
    """Does something that moves with `velocity` come closer than `radius` to the point `way`?"""
    speed = math.hypot(*velocity)
    if speed < 1.0 or velocity[0] * way[0] + velocity[1] * way[1] <= 0.0:
        return False  # it stands or moves away
    return abs(velocity[0] * way[1] - velocity[1] * way[0]) / speed < radius


def slow_down(velocity, limits) -> tuple[float, float]:
    """The velocity without the parts that are too fast.

    Args:
        velocity: (vx, vy) in mm/s.
        limits: (nx, ny, highest speed in this direction) for every obstacle.
    """
    vx, vy = velocity
    for _ in range(2):  # slowing down for one obstacle can turn us towards another
        for nx, ny, limit in limits:
            excess = vx * nx + vy * ny - limit
            if excess > 0.0:
                vx, vy = vx - excess * nx, vy - excess * ny
    return vx, vy


class PDController:
    """PD controller with trapezoidal velocity profile feed-forward."""

    def __init__(self) -> None:
        self.prev_error: float = 0.0
        self.prev_derivative: float = 0.0
        self.prev_time: float = time.time()

    def compute(
        self,
        error: float,
        max_output: float,
        max_acceleration: float,
        p_gain: float,
        d_gain: float,
        stop_threshold: float,
        d_low_pass: float = 0.5,
    ) -> float:
        """
        Compute control output using PD control with trapezoidal velocity profile.

        Args:
            error: Current error (distance or angle)
            max_output: Maximum output velocity
            max_acceleration: Maximum acceleration for trapezoidal profile
            p_gain: Proportional gain
            d_gain: Derivative gain
            stop_threshold: Error threshold below which output is zero
            d_low_pass: Low-pass filter coefficient for derivative (0-1)

        Returns:
            Control output (velocity)
        """
        delta_time = time.time() - self.prev_time
        self.prev_time = time.time()

        # Prevent division by zero
        if delta_time < 1e-6:
            delta_time = 1e-6

        # Trapezoidal velocity profile feed-forward
        decel_distance = (max_output * max_output) / (2 * max_acceleration)

        if error < 2 * decel_distance:
            v_peak = math.sqrt(2 * max_acceleration * error)
            v_ff = min(v_peak, max_output)
        else:
            v_ff = max_output

        # Derivative with low-pass filter
        derivative = (error - self.prev_error) / delta_time
        derivative = d_low_pass * derivative + (1 - d_low_pass) * self.prev_derivative

        # PD control + feed forward
        output = p_gain * error + d_gain * derivative + v_ff

        # Clamp to max output
        output = max(min(output, max_output), -max_output)

        # Stop if close enough
        if error < stop_threshold:
            output = 0.0

        self.prev_error = error
        self.prev_derivative = derivative

        return output


class RobotMovement:
    """Provides basic movement control utilities for robots."""

    def __init__(self) -> None:
        self.position_controller = PDController()
        self.rotation_controller = PDController()
        self.allow_defense_area = False  # only the goalkeeper may enter its own defense area
        self.is_yellow = True
        # Surroundings, set by observe(). None: go_to() only knows the obstacles it is given.
        self._others: list[tuple[float, float, float, float]] | None = None
        self._stamp: int | None = None
        self._velocity: tuple[float, float] | None = None  # our own, now
        self._mean_velocity = (0.0, 0.0)  # our own, over the time since the last world state
        self._turn_rate = 0.0  # our own, rad/s
        # While the robot has the ball: where it got it, and where the ball is relative to us
        self._dribble_start: tuple[float, float] | None = None
        self._ball_offset = (0.0, 0.0)
        # Path of the current world state
        self._path: list[tuple[float, float]] = []
        self._path_key: tuple | None = None
        self._heading: float | None = None

    def set_allow_defense(self, allow: bool):
        self.allow_defense_area = allow

    def observe(self, context: RobotContext, stamp: int) -> None:
        """Tell the movement what is around the robot; call it before the behavior runs.

        Args:
            context: the robot's view of the world.
            stamp: number of the vision frame. The path is only planned again for a new frame.
        """
        self.is_yellow = context.is_yellow
        if stamp != self._stamp or self._velocity is None:
            mean = velocity_of(context.my_state)
            ax, ay = mean[0] - self._mean_velocity[0], mean[1] - self._mean_velocity[1]
            if math.hypot(ax, ay) > 1000.0:  # no robot changes that fast: it was teleported
                ax = ay = 0.0
            # The mean belongs to the middle of the last interval, so half a change is missing
            self._velocity = (mean[0] + ax / 2, mean[1] + ay / 2)
            self._mean_velocity = mean
            self._turn_rate = min(max(float(context.my_state.velocity[2]), -5.0), 5.0)
        self._stamp = stamp
        self._others = []
        for robot in [*context.opponents.values(), *context.teammates.values()]:
            self._others.append(
                (float(robot.position[0]), float(robot.position[1]), *velocity_of(robot))
            )

        dx, dy = (float(b - m) for b, m in zip(context.ball.position, context.my_state.position))
        gap = math.hypot(dx, dy)
        self._ball_offset = (dx, dy)
        if gap > DRIBBLE_END:
            self._dribble_start = None
        elif gap < POSSESSION_THRESHOLD and self._dribble_start is None:
            self._dribble_start = (float(context.ball.position[0]), float(context.ball.position[1]))

    def _forbidden_zones(self, margin: float | None = None) -> list[Zone]:
        """The defense areas this robot must stay out of."""
        own = 1.0 if self.is_yellow else -1.0
        sides = (-own,) if self.allow_defense_area else (own, -own)
        return [defense_zone(s) if margin is None else defense_zone(s, margin) for s in sides]

    def _limit_dribbling(self, goal: tuple[float, float]) -> tuple[float, float]:
        """With the ball: stop before it has moved further than the rules allow."""
        if self._dribble_start is None:
            return goal
        sx, sy = self._dribble_start
        ox, oy = self._ball_offset
        dx, dy = goal[0] + ox - sx, goal[1] + oy - sy
        distance = math.hypot(dx, dy)
        if distance <= MAX_DRIBBLE:
            return goal
        return sx + dx * MAX_DRIBBLE / distance - ox, sy + dy * MAX_DRIBBLE / distance - oy

    def _plan(self, start, goal, obstacles) -> list[tuple[float, float]]:
        """Path to the goal, planned once per vision frame."""
        key = (self._stamp, round(goal[0]), round(goal[1]))
        if self._stamp is None or key != self._path_key or not self._path:
            self._path = plan_path(
                start, goal, obstacles, self._forbidden_zones(), last_heading=self._heading
            )
            self._path_key = key
            leg = self._path[0]
            self._heading = math.atan2(leg[1] - start[1], leg[0] - start[0])
        return self._path

    def _limits(self, wanted, centre, obstacles) -> list[tuple[float, float, float]]:
        """(nx, ny, highest speed in this direction) for every robot and defense area.

        Towards another robot, we may be as fast as we can still brake, plus the speed at which
        it moves away. A robot never pushes us back, and one that we pass sets no limit.
        """
        limits = []
        for ox, oy, ovx, ovy in obstacles:
            dx, dy = ox - centre[0], oy - centre[1]
            d = math.hypot(dx, dy)
            if not 1e-6 < d < SIGHT:
                continue
            gap = d - CONTACT - KEEP_OFF
            ours = [wanted] if self._velocity is None else [wanted, self._velocity]
            if gap > MISS and not any(
                meets((dx, dy), (vx - ovx, vy - ovy), CONTACT + MISS + 0.05 * d) for vx, vy in ours
            ):
                continue
            nx, ny = dx / d, dy / d
            speed = braking_speed(gap) + ovx * nx + ovy * ny
            limits.append((nx, ny, max(0.0, speed)))
        for zone in self._forbidden_zones(margin=KEEP_OFF):
            d, (nx, ny) = zone.distance(centre)
            limits.append((nx, ny, braking_speed(d) if d > 0.0 else WAY_OUT * d))
        return limits

    def _keep_distance(self, wanted, centre, obstacles) -> tuple[float, float]:
        """The wanted velocity without a crash and without entering a defense area.

        If the robot itself is already too fast, it brakes first and steers with what is left.
        grSim lowers the speed of a robot only step by step, but takes over the direction of a
        command at once, and the wheels only grip up to a certain force. The command "slower,
        and in another direction" therefore changes the direction first, and the robot goes on
        towards the obstacle at full speed. A command close to the current velocity avoids it.
        """
        limits = self._limits(wanted, centre, obstacles)
        wx, wy = slow_down(wanted, limits)
        if self._velocity is None:
            return wx, wy
        cx, cy = self._velocity
        sx, sy = slow_down(self._velocity, limits)
        brake = math.hypot(sx - cx, sy - cy)
        if brake < TOO_FAST:
            return wx, wy
        if brake >= BRAKE_STEP:
            part = BRAKE_STEP / brake
            return cx + (sx - cx) * part, cy + (sy - cy) * part
        steer = math.hypot(wx - sx, wy - sy)
        part = min(1.0, (BRAKE_STEP - brake) / steer) if steer > 0.0 else 0.0
        return sx + (wx - sx) * part, sy + (wy - sy) * part

    def go_to(
        self,
        robot_pos: tuple[float, float, float] | np.ndarray,
        target: tuple[float, float] | np.ndarray,
        kicker_to_target: bool = False,
        max_speed: float = 5000,  # mm/s
        max_acceleration: float = 1700,  # mm/s^2
        kicker_offset: float = 102.0,  # mm
        proportional_gain: float = 0.05,
        differential_gain: float = 0.01,
        differential_low_pass: float = 0.5,
        stop_threshold: float = 1.0,  # mm
        static_obstacles: Sequence[tuple[float, float]] | None = None,
        dynamic_obstacles: Sequence[tuple[tuple[float, float], tuple[float, float]]] | None = None,
    ) -> tuple[float, float]:
        """
        Velocity (vx, vy) in m/s in the robot's frame that brings the robot to the target.

        The robot drives around the other robots and, unless it is the goalkeeper, around both
        defense areas. After observe() it knows all other robots by itself; the obstacle
        arguments are only used without it (positions, or (start, goal) of moving robots).
        With kicker_to_target the kicker arrives at the target instead of the robot's centre.
        """
        x, y, theta = (float(v) for v in robot_pos)
        c, s = math.cos(theta), math.sin(theta)
        if self._others is not None:
            obstacles = self._others
        else:
            points = [
                *(static_obstacles or []),
                *(p for pair in dynamic_obstacles or [] for p in pair),
            ]
            obstacles = [(float(p[0]), float(p[1]), 0.0, 0.0) for p in points]

        goal = (float(target[0]), float(target[1]))
        if kicker_to_target:
            goal = (goal[0] - kicker_offset * c, goal[1] - kicker_offset * s)
        path = self._plan((x, y), self._limit_dribbling(goal), obstacles)

        # Speed from the whole way that is left, direction towards the next corner
        corners = [(x, y), *path]
        distance = sum(math.dist(a, b) for a, b in zip(corners, corners[1:]))
        desired_v = self.position_controller.compute(
            error=distance,
            max_output=max_speed,
            max_acceleration=max_acceleration,
            p_gain=proportional_gain,
            d_gain=differential_gain,
            d_low_pass=differential_low_pass,
            stop_threshold=stop_threshold,
        )
        corner = next((p for p in path if math.dist((x, y), p) > 40.0), path[-1])
        dx, dy = corner[0] - x, corner[1] - y
        leg = math.hypot(dx, dy)
        if leg < 1e-6:
            return 0.0, 0.0
        vx, vy = self._keep_distance(
            (dx / leg * desired_v, dy / leg * desired_v), (x, y), obstacles
        )
        # field frame -> robot frame, mm/s -> m/s. The command is valid until the next world state,
        # and a turning robot takes its direction along: use the heading it has on average by then.
        heading = theta + self._turn_rate * COMMAND_DELAY
        c, s = math.cos(heading), math.sin(heading)
        return (vx * c + vy * s) / 1000, (-vx * s + vy * c) / 1000

    def face_towards(
        self,
        robot_pos: tuple[float, float, float] | np.ndarray,
        target: tuple[float, float] | np.ndarray,
        max_angular_speed: float = 4.0,  # radians/s
        max_angular_acceleration: float = 5.0,  # rad/s^2
        angular_proportional_gain: float = 0.5,
        angular_differential_gain: float = 0.15,
        angular_differential_low_pass: float = 0.3,
        stop_threshold: float = 0.05,  # radians
    ) -> float:
        """
        Calculate the angular velocity (w) for the robot to face towards a target point.

        Args:
            robot_pos (tuple[float, float, float]): Robot's current position (x, y, theta) in world coordinates.
            target (tuple[float, float]): Target point to face towards in world coordinates.
            max_angular_speed: Maximum angular speed in rad/s
            max_angular_acceleration: Maximum angular acceleration in rad/s^2
            angular_proportional_gain: P gain for rotation control
            angular_differential_gain: D gain for rotation control
            angular_differential_low_pass: Low-pass filter for rotation derivative
            stop_threshold: Angle threshold below which robot stops rotating (radians)

        Returns:
            float: Angular velocity (w) in rad/s.
        """
        x, y, theta = robot_pos

        # Calculate target angle
        target_angle = math.atan2(target[1] - y, target[0] - x)
        theta_error = (target_angle - theta + math.pi) % (2 * math.pi) - math.pi

        # Use rotation controller to get desired angular speed
        w_cmd = self.rotation_controller.compute(
            error=abs(theta_error),
            max_output=max_angular_speed,
            max_acceleration=max_angular_acceleration,
            p_gain=angular_proportional_gain,
            d_gain=angular_differential_gain,
            d_low_pass=angular_differential_low_pass,
            stop_threshold=stop_threshold,
        )

        # Apply correct sign to angular velocity
        w_cmd = w_cmd if theta_error > 0 else -w_cmd

        return w_cmd


def time_to_reach(
    d_mm: float | np.ndarray, v_max: float = 3000.0, a_max: float = 1700.0
) -> float | np.ndarray:
    """
    Analytic time estimate for the robot to reach a target distance.

    Uses a trapezoidal (or triangular) velocity profile consistent
    with the movement controller.

    Args:
        d_mm: Distance to target in millimeters, one or an array of them
        v_max: Maximum linear speed (mm/s)
        a_max: Maximum linear acceleration (mm/s^2)

    Returns:
        Estimated time in seconds, for every distance
    """
    d_switch = (v_max * v_max) / a_max
    d = np.asarray(d_mm, dtype=float)
    return np.where(d <= d_switch, 2.0 * np.sqrt(d / a_max), d / v_max + v_max / a_max)[()]
