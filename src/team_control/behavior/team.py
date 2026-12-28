# ======================
# TEAM CONTROL MAIN FILE
# ======================

import random
import time
from argparse import ArgumentParser

import numpy as np

from team_control.behavior import enable_logging
from team_control.behavior.context import WorldState
from team_control.behavior.external_policy import (
    DEFAULT_LOADER,
    ExternalPolicy,
    load_external_policy,
)
from team_control.behavior.robot import Robot
from team_control.behavior.roles.defender import Defender
from team_control.behavior.roles.goalie import Goalkeeper
from team_control.behavior.roles.midfielder import Midfielder
from team_control.behavior.roles.striker import Striker
from team_control.data.action_noise import ActionNoise, DaggerMixer, NoiseConfig
from team_control.data.recorder import DatasetRecorder
from team_control.network.ports import add_match_argument, match_ports
from team_control.network.robot_command import RobotCommand
from team_control.network.ssl_sockets import GrSimSender, KeepAlive
from team_control.sim.ball_spawner import BallSpawner
from team_control.sim.drills import CHOICES as DRILL_CHOICES
from team_control.sim.drills import Start, sample_start
from team_control.sim.progress import ProgressWatch
from team_control.sim.restart import free_place, stand_in_field
from team_control.sim.send_ball_grsim import send_ball_to_grsim
from team_control.sim.spawn_robot import send_robots_to_grsim
from team_control.world.model import WorldModel

SIM_IP = "127.0.0.1"
DIVISION = "B"


YELLOW_GOAL = np.array([4500.0, 0.0])

BLUE_GOAL = np.array([-4500.0, 0.0])
POLICY_RESEND_PERIOD = 1 / 60  # s, resend a policy team's last commands between world states
RELEASE_TIME = 0.05  # s until all robots have let go of the ball (three steps of grSim)


def restart_in_the_middle(rng: random.Random, world_state: WorldState):
    """Stop all robots where they are and put the ball near the middle.

    Without this, robots get lost for good: one that tips over at the wall is put back on its wheels
    outside of it by grSim, and after a tussle for the ball a robot can spin at 17 rad/s until it is
    put in place again. In matches of many hours, more and more robots dropped out like this.
    """
    robots = world_state.robots
    places = stand_in_field([robot.position for robot in robots.values()])
    send_robots_to_grsim(dict(zip(robots, places, strict=True)))
    x, y = free_place(rng, places)
    send_ball_to_grsim(x / 1000, y / 1000, 0, 0)
    time.sleep(0.1)


def place_for_drill(rng: random.Random, drill: str, teams: list[dict[int, Robot]]) -> Start:
    """Teleport the given robots and the ball into the start of a drill (see sim/drills.py)."""
    team_robots = [robot for team in teams for robot in team.values()]
    start = sample_start(rng, drill, [(r.is_yellow, r.robot_id) for r in team_robots])
    for robot in team_robots:
        x, y, orientation = start.poses[(robot.is_yellow, robot.robot_id)]
        robot.spawn(x, y, orientation)
        time.sleep(0.01)
    bx, by, bvx, bvy = start.ball
    send_ball_to_grsim(bx / 1000, by / 1000, bvx, bvy)  # ball position in m
    time.sleep(0.1)
    return start


# MAIN TEAM PROCESS


def team_control_process(wm: WorldModel):
    enable_logging()

    # Determine which teams to run from command line arguments
    # Default is both teams if neither or both are specified
    run_yellow = True
    run_blue = True

    parser = ArgumentParser()
    parser.add_argument("ip", type=str, nargs="?", default="192.168.178.2", help="grSim IP address")
    add_match_argument(parser)  # already used in __main__, before this process started
    parser.add_argument("--yellow", action="store_true", help="Control only yellow team")
    parser.add_argument("--blue", action="store_true", help="Control only blue team")
    parser.add_argument(
        "--ball", action="store_true", help="Send ball commands (do not enable in competition!)"
    )
    parser.add_argument(
        "--record",
        nargs="?",
        const="learning_data",
        default=None,
        metavar="DIR",
        help="Record (frame_id, world_state, commands) per tick to DIR (default learning_data)",
    )
    parser.add_argument(
        "--drill",
        choices=DRILL_CHOICES,
        default=None,
        help="With --ball: start every episode (at startup and after each stoppage) in this "
        "situation: random positions, shots at a goal, the ball in a defence area, a robot "
        "with the ball, or a mix of all (see sim/drills.py)",
    )
    parser.add_argument(
        "--random-start",
        action="store_const",
        dest="drill",
        const="random",
        help="Same as --drill random",
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed for --drill")
    parser.add_argument(
        "--episode-length",
        type=float,
        default=None,
        metavar="SECONDS",
        help="With --ball: restart (as after a stoppage) every SECONDS even without a goal or "
        "ball out (default: per drill, 6-8 s; none for normal play)",
    )
    parser.add_argument(
        "--no-progress",
        type=float,
        default=None,
        metavar="SECONDS",
        help="With --ball: restart (as after a stoppage) when the ball stays at one place or in one "
        "defence area for SECONDS. The rules of division B allow 10 (default: never)",
    )
    parser.add_argument(
        "--yellow-policy",
        metavar="CHECKPOINT",
        help="Drive yellow with a trained policy, not the scripted roles",
    )
    parser.add_argument(
        "--blue-policy",
        metavar="CHECKPOINT",
        help="Drive blue with a trained policy, not the scripted roles",
    )
    parser.add_argument(
        "--action-noise",
        nargs="?",
        type=float,
        const=NoiseConfig.speed_std,
        default=None,
        metavar="SPEED_STD",
        help="DART recording: scripted robots execute perturbed commands (velocity offsets of "
        f"SPEED_STD m/s, default {NoiseConfig.speed_std}, plus slowdowns, held ~0.5 s); the "
        "recorded commands stay clean",
    )
    parser.add_argument(
        "--dagger-policy",
        default=None,
        metavar="CHECKPOINT",
        help="DAgger recording: this policy drives both teams while the scripted roles only "
        "compute their commands, which are recorded as labels (use with --record)",
    )
    parser.add_argument(
        "--dagger-team",
        choices=("yellow", "blue", "both"),
        default="both",
        help="With --dagger-policy: the team that the policy drives (default both). The other one "
        "is driven by its scripted roles, whose commands are recorded as always",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.0,
        help="With --dagger-policy: share of time the scripted roles drive instead of the "
        "policy, per robot, switching about once a second (default 0)",
    )
    parser.add_argument(
        "--policy-loader",
        default=DEFAULT_LOADER,
        metavar="MODULE:FUNC",
        help=f"Loader called as FUNC(checkpoint, team) (default {DEFAULT_LOADER})",
    )

    parsed_args = parser.parse_args()

    # Override SIM_IP if provided
    if parsed_args.ip:
        global SIM_IP
        SIM_IP = parsed_args.ip

    # Determine which teams to run based on parsed arguments
    # a team driven by a policy always runs (its robots are spawned as usual)
    run_blue = not parsed_args.yellow or bool(parsed_args.blue_policy)
    run_yellow = not parsed_args.blue or bool(parsed_args.yellow_policy)
    run_ball = parsed_args.ball
    record_dir = parsed_args.record
    drill = parsed_args.drill
    if drill and not run_ball:
        parser.error("--drill/--random-start needs --ball (the ball is reset for every episode)")
    dagger = parsed_args.dagger_policy
    any_policy = bool(parsed_args.yellow_policy or parsed_args.blue_policy)
    if dagger and any_policy:
        parser.error("--dagger-policy drives both teams; leave out --yellow-policy/--blue-policy")
    if parsed_args.action_noise is not None and (dagger or any_policy):
        parser.error(
            "--action-noise perturbs the scripted team; it cannot be combined with policies"
        )
    if not 0.0 <= parsed_args.beta <= 1.0:
        parser.error("--beta must be between 0 and 1")
    rng = random.Random(parsed_args.seed)
    noise = (
        NoiseConfig(speed_std=parsed_args.action_noise)
        if parsed_args.action_noise is not None
        else None
    )

    if run_yellow:
        print(f"Starting YELLOW team ({parsed_args.yellow_policy or 'scripted'})...")
    if run_blue:
        print(f"Starting BLUE team ({parsed_args.blue_policy or 'scripted'})...")
    command_port = match_ports().command
    print(f"Sim IP: {SIM_IP}, command port {command_port}")

    print("------------------------------------")

    # Initialize match standing
    goal_count_blue = 0
    goal_count_yellow = 0

    sender = GrSimSender(
        ip=SIM_IP,
        port=command_port,
        is_yellow=True,
    )
    blue_sender = GrSimSender(
        ip=SIM_IP,
        port=command_port,
        is_yellow=False,
    )
    keep_alive = KeepAlive()  # grSim needs commands at a steady rate, however long a round takes
    keep_alive.start()
    sender.keep_alive = blue_sender.keep_alive = keep_alive

    spawner = BallSpawner(division=DIVISION)

    recorder: DatasetRecorder | None = None
    if record_dir:
        recorder = DatasetRecorder(
            record_dir,
            metadata={
                "sim_ip": SIM_IP,
                "division": DIVISION,
                "teams": [t for t, on in (("yellow", run_yellow), ("blue", run_blue)) if on],
                "ball_respawn": run_ball,
                "drill": drill,
                "episode_length": parsed_args.episode_length,
                "no_progress": parsed_args.no_progress,
                "seed": parsed_args.seed,
                # a session with a policy-driven team is NOT expert data for cloning
                "yellow_policy": parsed_args.yellow_policy,
                "blue_policy": parsed_args.blue_policy,
                # DART: executed commands were perturbed, the recorded ones are clean
                "action_noise": noise.as_dict() if noise else None,
                # DAgger: the policy drove (the scripted team with probability beta),
                # the recorded commands are the scripted team's labels
                "dagger_policy": dagger,
                "dagger_team": parsed_args.dagger_team if dagger else None,
                "beta": parsed_args.beta if dagger else None,
            },
        )
        sender.recorder = recorder
        blue_sender.recorder = recorder
        print(f"Recording to {recorder.path}")

    # Teams driven by an external policy: is_yellow -> (policy, sender)
    policies: dict[bool, tuple[ExternalPolicy, GrSimSender]] = {}
    for is_yellow, ckpt, team_sender in (
        (True, parsed_args.yellow_policy, sender),
        (False, parsed_args.blue_policy, blue_sender),
    ):
        if ckpt:
            team = "yellow" if is_yellow else "blue"
            policies[is_yellow] = (
                load_external_policy(parsed_args.policy_loader, ckpt, team),
                team_sender,
            )
    if noise is not None:
        action_noise = ActionNoise(noise, random.Random(rng.random()))
        sender.perturb = blue_sender.perturb = action_noise.perturb
        print(f"DART: perturbing the executed commands ({noise.as_dict()})")
    mixer: DaggerMixer | None = None
    if dagger:
        # The scripted senders record their commands (the labels) but only execute them
        # while the scripted team drives; the policy's senders record nothing.
        dagger_teams = [t for t in ("yellow", "blue") if parsed_args.dagger_team in (t, "both")]
        mixer = DaggerMixer(
            parsed_args.beta,
            random.Random(rng.random()),
            teams={t == "yellow" for t in dagger_teams},
        )
        sender.should_send = blue_sender.should_send = mixer.scripted_drives
        for team in dagger_teams:
            is_yellow = team == "yellow"
            policy_sender = GrSimSender(ip=SIM_IP, port=command_port, is_yellow=is_yellow)
            policy_sender.should_send = mixer.policy_drives
            policy_sender.keep_alive = keep_alive
            policies[is_yellow] = (
                load_external_policy(parsed_args.policy_loader, dagger, team),
                policy_sender,
            )
        print(
            f"DAgger: {dagger} drives {' and '.join(dagger_teams)}, scripted roles label "
            f"(beta {parsed_args.beta})"
        )
    policy_commands: dict[bool, dict] = {is_yellow: {} for is_yellow in policies}
    last_policy_send = 0.0

    # Create yellow robots
    robots: dict[int, Robot] = {}
    if run_yellow:
        goalie = Robot(robot_id=0, is_yellow=True, role=Goalkeeper())
        defender = Robot(robot_id=1, is_yellow=True, role=Defender(home=(2200.0, -1000.0)))
        midfielder = Robot(robot_id=2, is_yellow=True, role=Midfielder())
        striker = Robot(robot_id=3, is_yellow=True, role=Striker(blue_goal=BLUE_GOAL))

        robots = {
            0: goalie,
            1: defender,
            2: midfielder,
            3: striker,
        }

        # Spawn robots
        goalie.spawn(x=4500, y=0, orientation=np.pi)
        time.sleep(0.05)
        defender.spawn(x=3000, y=0, orientation=0.0)
        time.sleep(0.05)
        midfielder.spawn(x=1000, y=0, orientation=0.0)
        time.sleep(0.05)
        striker.spawn(x=-2500, y=0, orientation=0.0)
        time.sleep(0.05)

        # Initial phases
        striker.switch_phase(Striker.Phase.RECEIVING)
        goalie.switch_phase(Goalkeeper.Phase.ACTIVE)
        defender.switch_phase(Defender.Phase.CHASING)
        midfielder.switch_phase(Midfielder.Phase.CHASING)

    blue_robots: dict[int, Robot] = {}
    if run_blue:
        # Create blue robots
        try:
            blue_goalie = Robot(robot_id=0, is_yellow=False, role=Goalkeeper())
            blue_defender = Robot(robot_id=1, is_yellow=False, role=Defender())
            blue_midfielder = Robot(robot_id=2, is_yellow=False, role=Midfielder())
            blue_striker = Robot(robot_id=3, is_yellow=False, role=Striker())

            blue_goalie.spawn(x=-4500, y=0, orientation=0.0)
            time.sleep(0.05)
            blue_defender.spawn(x=-3000, y=0, orientation=0.0)
            time.sleep(0.05)
            blue_midfielder.spawn(x=-2000, y=0, orientation=0.0)
            time.sleep(0.05)
            blue_striker.spawn(x=2500, y=0, orientation=0.0)
            time.sleep(0.05)

            blue_robots = {0: blue_goalie, 1: blue_defender, 2: blue_midfielder, 3: blue_striker}

            # Initial phases
            blue_striker.switch_phase(Striker.Phase.RECEIVING)
            blue_goalie.switch_phase(Goalkeeper.Phase.ACTIVE)
            blue_defender.switch_phase(Defender.Phase.CHASING)
            blue_midfielder.switch_phase(Midfielder.Phase.CHASING)

        except Exception as e:
            print("Blue team spawn failed:", e)

    # Episode bookkeeping: when it started, when it times out, and the drill to record
    episode_start = time.time()
    episode_length = parsed_args.episode_length
    start_event: str | None = None  # recorded on the first row of the next episode
    progress = ProgressWatch(parsed_args.no_progress) if parsed_args.no_progress else None

    def release_ball() -> None:
        """Stop all robots, also their dribblers. grSim ties a dribbled ball to the robot. Put somewhere
        else like that, it would shoot away with up to 100 m/s, sometimes even through a goal."""
        for is_yellow, team, team_sender in (
            (True, robots, sender),
            (False, blue_robots, blue_sender),
        ):
            for rid in team:
                keep_alive.send(team_sender, is_yellow, RobotCommand(rid), use_team_color=True)
        time.sleep(RELEASE_TIME)

    def start_episode() -> None:
        """Teleport into the next drill (or just reset the ball) and restart the clock."""
        nonlocal episode_start, episode_length, start_event
        release_ball()
        if drill:
            start = place_for_drill(rng, drill, [robots, blue_robots])
            episode_length = parsed_args.episode_length or start.episode_length
            start_event = f"start_{start.drill}"
        elif run_ball:
            restart_in_the_middle(rng, world_state)
        episode_start = time.time()
        if progress:
            progress.restart()

    def restart_after_stoppage(why: str) -> None:
        """New episode after a goal, ball out, timeout, no progress or a policy's request."""
        for policy, _ in policies.values():
            if hasattr(policy, "stoppage"):  # a learning policy wants to know why
                policy.stoppage(why)
        start_episode()
        for policy, _ in policies.values():
            if hasattr(policy, "reset"):
                policy.reset()  # its frame history must not span the teleport

    if run_ball and not drill:
        send_ball_to_grsim(0.0, 0.0, 0.0, 0.0)

    # World state
    world_state = WorldState()
    version = 0
    time.sleep(2)  # let the spawned robots arrive

    # Act only once vision is flowing: without frames the world state is empty.
    if wm.get_version() == 0:
        print("Waiting for vision from grSim (is grSim running and sending vision?) ...")
        while wm.get_version() == 0:
            time.sleep(0.05)
        print("Vision received, starting.")
    if drill:
        start_episode()  # only now: a drill's ball may already be rolling

    # MAIN LOOP
    ball_was_in_goal = False

    while True:
        new_tick = False
        if version < wm.get_version():
            version = wm.get_version()
            now = time.time()
            new_tick = True

            world_state.update(wm, now)
            if recorder:
                recorder.begin_tick(world_state, now)
                if start_event:
                    recorder.add_event(start_event)
                    start_event = None

            for is_yellow, (policy, team_sender) in policies.items():
                policy_commands[is_yellow] = policy.act(world_state)
                for command in policy_commands[is_yellow].values():
                    team_sender.send_command(command)
            last_policy_send = now
            # A learning policy (ssl_learning.rl) asks for a fresh episode after a training update
            if run_ball and any(getattr(p, "wants_restart", False) for p, _ in policies.values()):
                restart_after_stoppage("wants_restart")

            for rid, robo in robots.items():
                try:
                    st = world_state.get_robot_state(rid, is_yellow=True)
                except Exception:
                    continue

                if st:
                    robo.update_position(st.position)

            for rid, robo in blue_robots.items():
                bt = world_state.get_robot_state(rid, is_yellow=False)
                if bt:
                    robo.update_position(bt.position)

        # Execute behaviors

        # While a learning policy waits for its next update (ssl_learning.rl), its robots stand
        # still. The whole game waits then, or the other team would play against nobody.
        waiting = any(getattr(p, "waiting", False) for p, _ in policies.values())
        for is_yellow, team, team_sender in (
            (True, robots, sender),
            (False, blue_robots, blue_sender),
        ):
            if is_yellow in policies and mixer is None:
                continue
            for rid, robo in team.items():
                # A robot missing from vision right now (off the field, occluded, frame not
                # merged yet) gets no command this time instead of crashing the team.
                if world_state.get_robot_state(rid, is_yellow=is_yellow) is None:
                    continue
                if not waiting:
                    robo.execute_behavior(
                        world_state=world_state,
                        sender=team_sender,
                        spawner=spawner,
                    )
                elif new_tick:
                    team_sender.send_command(RobotCommand(rid))
        # policy teams act once per world state; keep their last commands alive in between
        if policies and time.time() - last_policy_send > POLICY_RESEND_PERIOD:
            for is_yellow, (_, team_sender) in policies.items():
                for command in policy_commands[is_yellow].values():
                    team_sender.send_command(command)
            last_policy_send = time.time()

        # ------------   CHECK FOR GOAL (DO NOT CHANGE)  ------------
        # Only on a new world state, and a goal counts once, when the ball enters the
        # goal: the loop runs many times per frame, and without --ball the ball stays in.
        if new_tick:
            ball_pos = world_state.ball.position
            goal_y_min = -spawner.goal_width / 2
            goal_y_max = spawner.goal_width / 2
            in_goal_mouth = goal_y_min <= ball_pos[1] <= goal_y_max
            blue_scored = ball_pos[0] >= spawner.goal_line_x and in_goal_mouth
            yellow_scored = ball_pos[0] <= -spawner.goal_line_x and in_goal_mouth
            new_goal = (blue_scored or yellow_scored) and not ball_was_in_goal
            ball_was_in_goal = blue_scored or yellow_scored

            if new_goal and blue_scored:
                goal_count_blue += 1
                print("Blue Team scored a GOAL !!!!!")
                print(f"Blue Team Goals: {goal_count_blue}")
                print(f"Yellow Team Goals: {goal_count_yellow}")
                if recorder:
                    recorder.add_event("goal_blue")
                if run_ball:
                    restart_after_stoppage("goal_blue")

            elif new_goal and yellow_scored:
                goal_count_yellow += 1
                print("Yellow Team scored a GOAL !!!!!")
                print(f"Yellow Team Goals: {goal_count_yellow}")
                print(f"Blue Team Goals: {goal_count_blue}")
                if recorder:
                    recorder.add_event("goal_yellow")
                if run_ball:
                    restart_after_stoppage("goal_yellow")

            elif not ball_was_in_goal and not spawner.is_ball_in_field(ball_pos):
                if recorder:
                    recorder.add_event("ball_out")
                if run_ball:
                    restart_after_stoppage("ball_out")

            elif run_ball and episode_length and now - episode_start > episode_length:
                if recorder:
                    recorder.add_event("episode_timeout")
                restart_after_stoppage("episode_timeout")

            elif run_ball and progress and progress.stuck(ball_pos, now):
                if recorder:
                    recorder.add_event("no_progress")
                restart_after_stoppage("no_progress")
