"""Checks for sim/restart.py: python -m pytest tests/test_restart.py"""

import math
import random

from team_control.network.proto2 import grSim_Packet_pb2
from team_control.sim import spawn_robot
from team_control.sim.restart import (
    AROUND_THE_MIDDLE,
    FREE_RADIUS,
    ROBOT_SPACE,
    free_place,
    stand_in_field,
)


def test_the_ball_goes_near_the_middle_but_not_into_a_robot():
    rng = random.Random(0)
    robots = [(0.0, 0.0, 1.0), (300.0, 200.0, 0.0), (-250.0, -300.0, 2.0), (4000.0, 0.0, 0.0)]
    places = [free_place(rng, robots) for _ in range(300)]
    assert all(abs(x) <= AROUND_THE_MIDDLE and abs(y) <= AROUND_THE_MIDDLE for x, y in places)
    assert min(math.dist(p, r[:2]) for p in places for r in robots) >= FREE_RADIUS
    assert len(set(places)) == 300  # always another place


def test_without_robots_every_place_is_free():
    assert free_place(random.Random(1), []) == free_place(random.Random(1), [(4000.0, 0.0, 0.0)])


def test_a_crowded_middle_still_gets_a_ball():
    crowd = [(x, y, 0.0) for x in range(-600, 601, 200) for y in range(-600, 601, 200)]
    x, y = free_place(random.Random(2), crowd)
    # the middle between four robots is about 141 mm away from each of them
    assert min(math.dist((x, y), r[:2]) for r in crowd) > 100.0


def test_robots_in_the_field_stay_where_they_are():
    touching = [(0.0, 0.0, 1.0), (180.0, 0.0, -2.0)]
    robots = [*touching, (-4390.0, 2890.0, 3.0)]
    assert stand_in_field(robots) == robots


def test_lost_robots_come_back_to_the_nearest_free_place():
    lost = [
        (-5076.0, 3640.0, 0.5),
        (-4938.0, 56.0, 1.0),
        (4703.0, -3162.0, 2.0),
        (4690.0, -2990.0, 2.5),
    ]
    standing = (4400.0, -2900.0, 0.0)  # exactly where the third one would go
    *places, untouched = stand_in_field([*lost, standing])
    assert untouched == standing and [p[2] for p in places] == [r[2] for r in lost]
    assert places[0][:2] == (-4400.0, 2900.0) and places[1][:2] == (-4400.0, 56.0)
    assert all(abs(x) <= 4400.0 and abs(y) <= 2900.0 for x, y, _ in places)
    assert all(math.dist(p[:2], standing[:2]) < 500.0 for p in places[2:])
    everybody = [p[:2] for p in [*places, untouched]]
    assert min(math.dist(p, q) for p in everybody for q in everybody if p != q) >= ROBOT_SPACE
    assert len(set(everybody)) == 5


def test_all_robots_are_put_in_place_with_one_packet(monkeypatch):
    sent = []

    class Socket:
        def __init__(self, *_):
            pass

        def sendto(self, data, address):
            sent.append((grSim_Packet_pb2.grSim_Packet.FromString(data), address))

        def close(self):
            pass

    monkeypatch.setattr(spawn_robot.socket, "socket", Socket)
    spawn_robot.send_robots_to_grsim(
        {(True, 2): (1000.0, -500.0, math.pi), (False, 0): (-4400.0, 0.0, 0.0)}, port=7
    )
    spawn_robot.send_robot_to_grsim(
        team_yellow=False, robot_id=3, x=250.0, y=0.0, orientation=math.pi / 2, port=7
    )
    (both, address), (one, _) = sent
    robots = [(r.yellowteam, r.id, r.x, r.y, r.dir) for r in both.replacement.robots]
    assert robots == [(True, 2, 1.0, -0.5, 180.0), (False, 0, -4.4, 0.0, 0.0)] and address == (
        "127.0.0.1",
        7,
    )
    (r,) = one.replacement.robots
    assert (r.yellowteam, r.id, r.x, r.y, r.dir) == (False, 3, 0.25, 0.0, 90.0)
