"""Checks for sim/progress.py: python -m pytest tests/test_progress.py"""

from team_control.sim.progress import PLACE_RADIUS, ProgressWatch


def when_stuck(ball_at, limit=10.0, seconds=60.0):
    """The first time (s) at which a ball that is at ball_at(t) counts as stuck."""
    watch = ProgressWatch(limit)
    t = 0.0
    while t < seconds:
        if watch.stuck(ball_at(t), t):
            return t
        t += 0.1
    return None


def test_a_ball_at_one_place_is_stuck_after_the_limit():
    assert abs(when_stuck(lambda t: (1000.0, 500.0)) - 10.0) < 0.2
    # small movements around the place do not help
    assert abs(when_stuck(lambda t: (1000.0 + 200.0 * (int(t) % 2), 500.0)) - 10.0) < 0.2


def test_a_moving_ball_is_not_stuck():
    assert (
        when_stuck(lambda t: (-3000.0 + 100.0 * t, 0.0)) is None
    )  # 0.1 m/s, outside the defence areas
    # it stops after 20 s: 10 s later it is stuck
    stopped = when_stuck(lambda t: (min(100.0 * t, 2000.0) - 2000.0, 0.0))
    assert 20.0 < stopped <= 30.1


def test_a_ball_that_is_carried_around_in_a_defence_area_is_stuck():
    def in_area(t):  # up and down, always further than PLACE_RADIUS
        return 4000.0, (-1 if int(t / 3) % 2 else 1) * (PLACE_RADIUS + 200.0)

    assert abs(when_stuck(in_area) - 10.0) < 0.2
    assert (
        when_stuck(lambda t: (in_area(t)[0] - 2000.0, in_area(t)[1])) is None
    )  # the same in the middle


def test_restart_starts_the_clock_again():
    watch = ProgressWatch(10.0)
    assert not watch.stuck((4000.0, 0.0), 0.0)
    assert not watch.stuck((4000.0, 0.0), 9.0)
    watch.restart()
    assert not watch.stuck((4000.0, 0.0), 10.5)
    assert watch.stuck((4000.0, 0.0), 20.6)
