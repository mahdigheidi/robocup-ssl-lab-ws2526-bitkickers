"""Eight robots drive around at full speed with the real movement code: python -m pytest tests/test_driving.py

The simulator is replaced by a small model of a robot in grSim. It was fitted to recorded games:
half a second ahead it is off by 2 cm (median).
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from team_control.behavior.context import EntityState
from team_control.motion import movement
from team_control.motion.path_planner import CONTACT, ROBOT_RADIUS

STEP = 1 / 60  # s, one step of grSim
FRAME = 5  # steps from one world state to the next
DELAY = 2  # steps until a command has arrived
GRIP = 0.070  # m/s per step (4.2 m/s^2): the wheels cannot change the velocity faster
RESPONSE = 0.60  # share of the difference to the wheel speeds that a step makes up for


def grsim_step(velocity, command):
    """The velocity one step later, both in m/s in the field frame."""
    speed, now = math.hypot(*command), math.hypot(*velocity)
    most = 2 * 4 * STEP  # grSim changes the amount of the speed by at most this ...
    if abs(speed - now) <= most:
        wheels = command
    elif speed > 0:  # ... but takes the direction of the command at once
        wheels = command * (now + math.copysign(most, speed - now)) / speed
    else:
        wheels = velocity * max(now - most, 0.0) / now
    change = RESPONSE * (wheels - velocity)
    size = math.hypot(*change)
    return velocity + change * min(1.0, GRIP / size) if size > 0 else velocity


def free_place(rng, taken=()):
    while True:
        p = rng.uniform([-4300, -2800], [4300, 2800])
        in_area = abs(p[0]) > 3350 and abs(p[1]) < 1150
        if not in_area and all(math.dist(p, q) > 400 for q in taken):
            return p


def drive(monkeypatch, seconds, seed):
    """Returns the closing speeds (m/s) of all contacts, the deepest entry (mm), the mean speed."""
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(movement, "time", SimpleNamespace(time=lambda: clock.now))
    rng = np.random.default_rng(seed)
    n = 8
    yellow = [i < 4 for i in range(n)]
    pos = np.zeros((n, 2))
    for i in range(n):
        pos[i] = free_place(rng, pos[:i])
    vel, turn = np.zeros((n, 2)), np.zeros(n)
    heading = rng.uniform(-3, 3, n)
    goals = np.array([free_place(rng) for _ in range(n)])
    views = np.array([free_place(rng) for _ in range(n)])
    robots = [movement.RobotMovement() for _ in range(n)]
    before, heading_before = pos.copy(), heading.copy()
    commands, waiting = np.zeros((n, 3)), []
    touching, contacts, deepest, way = set(), [], 0.0, 0.0

    for step in range(int(seconds / STEP)):
        if step % FRAME == 0:
            mean = (pos - before) / (FRAME * STEP)
            turned = (heading - heading_before + math.pi) % (2 * math.pi) - math.pi
            state = [
                EntityState(
                    position=np.array([*pos[i], heading[i]]),
                    velocity=np.array([*mean[i], turned[i] / (FRAME * STEP)]),
                )
                for i in range(n)
            ]
            before, heading_before = pos.copy(), heading.copy()
            new = np.zeros((n, 3))
            for i in range(n):
                if rng.random() < 0.06 or math.dist(goals[i], pos[i]) < 80:  # a new idea
                    goals[i], views[i] = free_place(rng), free_place(rng)
                others = [j for j in range(n) if j != i]
                context = SimpleNamespace(
                    is_yellow=yellow[i],
                    my_state=state[i],
                    opponents={j: state[j] for j in others if yellow[j] != yellow[i]},
                    teammates={j: state[j] for j in others if yellow[j] == yellow[i]},
                    ball=EntityState(position=np.array([9e3, 9e3]), velocity=np.zeros(2)),
                )
                robots[i].observe(context, step)
                for late in (0.005, 0.05):  # the main loop runs more than once per world state
                    clock.now = step * STEP + late
                    vx, vy = robots[i].go_to(state[i].position, goals[i], max_speed=3000)
                    w = robots[i].face_towards(state[i].position, views[i])
                new[i] = vx, vy, w
            waiting.append((step + DELAY, new))
        if waiting and waiting[0][0] <= step:
            commands = waiting.pop(0)[1]

        for i in range(n):
            c, s = math.cos(heading[i]), math.sin(heading[i])
            vx, vy, w = commands[i]
            vel[i] = grsim_step(vel[i], np.array([vx * c - vy * s, vx * s + vy * c]))
            turn[i] += np.clip(w - turn[i], -0.8, 0.8)
        pos = pos + vel * 1000 * STEP
        heading = heading + turn * STEP
        way += np.hypot(*vel.T).mean() * STEP

        for i in range(n):
            for j in range(i + 1, n):
                between = pos[j] - pos[i]
                d = math.hypot(*between)
                if d > CONTACT + 20:
                    touching.discard((i, j))
                elif d < CONTACT:
                    direction = between / d
                    closing = float((vel[i] - vel[j]) @ direction)
                    if (i, j) not in touching:
                        contacts.append(closing)
                        touching.add((i, j))
                    if closing > 0:
                        vel[i] -= 0.5 * closing * direction
                        vel[j] += 0.5 * closing * direction
                    pos[i] -= direction * (CONTACT - d) / 2
                    pos[j] += direction * (CONTACT - d) / 2
            x, y = abs(pos[i])
            deepest = max(deepest, min(x - (3500 - ROBOT_RADIUS), 1000 + ROBOT_RADIUS - y))
    return contacts, deepest, way / seconds


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_crash_and_no_robot_in_a_defense_area(monkeypatch, seed):
    contacts, deepest, speed = drive(monkeypatch, seconds=20, seed=seed)
    assert max(contacts, default=0.0) < 1.5  # m/s, the limit of the rules
    assert deepest < 50  # mm: a robot may graze the line, but it does not drive in
    assert speed > 1.2  # m/s: and it is not slow because of that
