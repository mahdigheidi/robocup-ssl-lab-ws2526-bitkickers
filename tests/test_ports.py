"""Checks that several matches on one computer do not disturb each other: python -m pytest tests/test_ports.py"""

import multiprocessing
import socket
from argparse import ArgumentParser
from dataclasses import astuple

import pytest

from team_control.network.ports import (
    MATCH_VARIABLE,
    MAX_MATCH,
    Ports,
    add_match_argument,
    match_label,
    match_number,
    match_ports,
    use_match,
)
from team_control.network.proto2 import grSim_Packet_pb2, ssl_vision_wrapper_pb2
from team_control.network.ssl_sockets import Vision
from team_control.sim.send_ball_grsim import send_ball_to_grsim
from team_control.sim.spawn_robot import send_robot_to_grsim


@pytest.fixture(autouse=True)
def match_0(monkeypatch):
    monkeypatch.setenv(MATCH_VARIABLE, "0")  # and what a test sets is undone after it


def test_match_0_uses_the_usual_ports_of_grsim():
    assert match_ports() == Ports(10020, 20011, 10300, 10301, 10302, 30011, 30012)
    assert match_label() is None  # the names of the log files stay as they were


def test_no_two_matches_share_a_port():
    used = [port for match in range(MAX_MATCH + 1) for port in astuple(match_ports(match))]
    assert len(used) == len(set(used))
    assert not {10003, 10006, 10010} & set(used)  # referee, real cameras, tracker


@pytest.mark.parametrize("number", [-1, MAX_MATCH + 1])
def test_a_wrong_number_is_refused(number):
    with pytest.raises(ValueError):
        use_match(number)
    assert match_number() == 0


def test_the_match_is_found_between_the_other_arguments():
    parser = ArgumentParser(add_help=False, allow_abbrev=False)
    add_match_argument(parser)
    arguments = ["127.0.0.1", "--ball", "--match", "3", "--record", "--seed", "4"]
    assert parser.parse_known_args(arguments)[0].match == 3
    assert parser.parse_known_args(["127.0.0.1", "--ball"])[0].match == 0
    with pytest.raises(SystemExit):
        parser.parse_known_args(["--match", str(MAX_MATCH + 1)])


def _report(queue):
    queue.put((match_number(), match_ports().command, match_label()))


def test_the_processes_of_a_match_know_its_number():
    use_match(3)
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_report, args=(queue,))
    process.start()
    assert queue.get(timeout=30) == (3, 20041, "match3")
    process.join()


def _listen(port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", port))
    sock.settimeout(1.0)
    return sock


def test_ball_and_robots_are_teleported_in_the_own_match_only():
    with (
        _listen(match_ports(MAX_MATCH).command) as own,
        _listen(match_ports(MAX_MATCH - 1).command) as other,
    ):
        use_match(MAX_MATCH)
        send_ball_to_grsim(1.0, 0.5, 0.0, 0.0)
        send_robot_to_grsim(team_yellow=True, robot_id=2, x=1000, y=0)
        ball, robot = (grSim_Packet_pb2.grSim_Packet.FromString(own.recv(6000)) for _ in range(2))
        assert ball.replacement.ball.x == 1.0
        assert robot.replacement.robots[0].id == 2
        other.settimeout(0.1)
        with pytest.raises(socket.timeout):
            other.recv(6000)


def test_the_camera_data_of_another_match_does_not_arrive():
    """The grSims of matches 1, 2, ... send to 127.0.0.1, so the data never leaves the computer."""
    own, other = (Vision(port=match_ports(match).vision) for match in (MAX_MATCH, MAX_MATCH - 1))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as grsim:
        for match in (MAX_MATCH, MAX_MATCH - 1):
            packet = ssl_vision_wrapper_pb2.SSL_WrapperPacket()
            packet.detection.frame_number = match
            packet.detection.t_capture = packet.detection.t_sent = 0.0
            packet.detection.camera_id = 0
            grsim.sendto(packet.SerializeToString(), ("127.0.0.1", match_ports(match).vision))
    assert own.listen().detection.frame_number == MAX_MATCH
    assert other.listen().detection.frame_number == MAX_MATCH - 1
    for receiver in (own, other):
        receiver.sock.settimeout(0.1)
        with pytest.raises(socket.timeout):
            receiver.sock.recv(6000)  # exactly one packet each
        receiver.sock.close()
