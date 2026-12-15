"""Sleep/wake behaviour: timing, state transitions, and that the animations play out in physics."""
import mujoco
import numpy as np
import pytest

from jerry.behavior.sleep import (POSE_ACTIVE, POSE_ASLEEP, SleepController, State, ease, falling_asleep,
                                 waking_fast, waking_slow)
from jerry.sim.lamp import JOINTS, MOTORS, load_model

DT = 0.02
STILL = np.array([0.6, 0.0, 0.4])


def run(ctl, t0, t1, target=STILL, q=POSE_ACTIVE):
    t, cmd = t0, None
    while t < t1 - 1e-9:
        cmd = ctl.update(t, q, target)
        t += DT
    return cmd


def test_easing_starts_and_ends_still():
    assert ease(0) == 0 and ease(1) == 1 and ease(0.5) == pytest.approx(0.5)
    assert ease(0.01) < 0.001 and 1 - ease(0.99) < 0.001


def test_durations_match_the_design():
    assert 8.0 <= falling_asleep(POSE_ACTIVE, 1.0).duration <= 10.0
    assert waking_slow(POSE_ASLEEP, 0.0).duration == pytest.approx(5.0)
    assert waking_fast(POSE_ACTIVE, 0.5).duration == pytest.approx(0.7)


def test_sleep_key_then_asleep_with_light_off():
    c = SleepController(); c.reset(0.0, STILL)
    c.press("sleep")
    assert run(c, 0.0, 0.1).state == State.FALLING_ASLEEP
    cmd = run(c, 0.1, 9.9)
    assert cmd.state == State.ASLEEP and cmd.light == 0.0
    np.testing.assert_allclose(cmd.q[1:], POSE_ASLEEP[1:], atol=1e-6)


def test_idle_for_thirty_seconds_falls_asleep():
    c = SleepController(); c.reset(0.0, STILL)
    assert run(c, 0.0, 29.9).state == State.AWAKE
    assert run(c, 29.9, 30.1).state == State.FALLING_ASLEEP and c.auto


def test_movement_resets_the_idle_timer():
    c = SleepController(); c.reset(0.0, STILL)
    run(c, 0.0, 25.0)
    run(c, 25.0, 25.1, target=STILL + [0, 0.05, 0])     # user moves 5 cm
    assert run(c, 25.1, 54.0, target=STILL + [0, 0.05, 0]).state == State.AWAKE
    c.note_activity(54.0)                                # e.g. camera moved: also resets the timer
    assert run(c, 54.0, 83.0, target=STILL + [0, 0.05, 0]).state == State.AWAKE


def test_touching_a_control_wakes_it_even_while_falling_asleep():
    for start_at in (2.0, 6.0, 9.0):                    # head drooping, arm folding, nearly asleep
        c = SleepController(); c.reset(0.0, STILL)
        c.press("sleep"); run(c, 0.0, start_at)
        assert c.state == State.FALLING_ASLEEP
        c.note_activity(start_at, wake=True)
        assert run(c, start_at, start_at + 0.1).state == State.WAKING_FAST
        assert run(c, start_at + 0.1, start_at + 1.0).state == State.AWAKE


def test_touching_a_control_wakes_it_from_sleep_slowly():
    c = SleepController(); c.reset(0.0, STILL)
    c.press("sleep"); run(c, 0.0, 10.0)                  # manual sleep (F8)
    assert c.state == State.ASLEEP
    c.note_activity(10.0, wake=True)
    assert run(c, 10.0, 10.1).state == State.WAKING_SLOW
    c2 = SleepController(); c2.reset(0.0, STILL)
    c2.note_activity(1.0)                                # plain activity never wakes or sleeps it
    assert run(c2, 1.0, 2.0).state == State.AWAKE


def test_wake_key_while_falling_asleep_is_fast():
    c = SleepController(); c.reset(0.0, STILL)
    c.press("sleep"); run(c, 0.0, 1.5)
    c.press("wake")
    assert run(c, 1.5, 1.6).state == State.WAKING_FAST
    assert run(c, 1.6, 2.4).state == State.AWAKE


def test_wake_key_when_asleep_is_slow():
    c = SleepController(); c.reset(0.0, STILL)
    c.press("sleep"); run(c, 0.0, 10.0)
    c.press("wake")
    assert run(c, 10.0, 10.5).state == State.WAKING_SLOW
    assert run(c, 10.5, 14.9).state == State.WAKING_SLOW        # still waking (5 s)
    assert run(c, 14.9, 15.2).state == State.AWAKE


def test_moving_wakes_it_only_after_an_automatic_sleep():
    c = SleepController(); c.reset(0.0, STILL)
    run(c, 0.0, 40.0)                                        # idle -> asleep by ~39.7 s
    assert c.state == State.ASLEEP
    assert run(c, 40.0, 40.1, target=STILL + [0, 0.05, 0]).state == State.WAKING_SLOW
    m = SleepController(); m.reset(0.0, STILL)
    m.press("sleep"); run(m, 0.0, 10.0)                      # manual sleep
    assert run(m, 10.0, 10.5, target=STILL + [0, 0.05, 0]).state == State.ASLEEP


def test_animations_play_out_in_physics_without_collisions():
    m, d = load_model()
    qadr = [m.joint(j).qposadr[0] for j in JOINTS]
    act = [m.actuator(a).id for a in MOTORS]
    d.qpos[qadr] = POSE_ACTIVE; d.ctrl[act] = POSE_ACTIVE
    mujoco.mj_forward(m, d)
    c = SleepController(); c.reset(0.0, STILL)
    c.press("sleep")
    t, contacts = 0.0, 0
    min_clear = 1.0
    shade, desk = m.geom("shade_shell").id, m.geom("desk").id
    while t < 10.5:
        cmd = c.update(t, d.qpos[qadr].copy(), STILL)
        if not cmd.policy:
            d.ctrl[act] = cmd.q
        for _ in range(10):
            mujoco.mj_step(m, d)
            contacts = max(contacts, d.ncon)
        min_clear = min(min_clear, mujoco.mj_geomDistance(m, d, shade, desk, 0.5, None))
        t += DT
    assert c.state == State.ASLEEP and contacts == 0 and min_clear > 0.005
    assert np.degrees(np.abs(d.qpos[qadr][1:] - POSE_ASLEEP[1:])).max() < 3.0
    c.press("wake")
    while t < 16.2:
        cmd = c.update(t, d.qpos[qadr].copy(), STILL)
        if not cmd.policy:
            d.ctrl[act] = cmd.q
        for _ in range(10):
            mujoco.mj_step(m, d)
            contacts = max(contacts, d.ncon)
        t += DT
    assert c.state == State.AWAKE and contacts == 0
    assert np.degrees(np.abs(d.qpos[qadr][1:] - POSE_ACTIVE[1:])).max() < 3.0


def test_falling_asleep_droops_four_times_then_folds_upper_then_lower_arm():
    a = falling_asleep(POSE_ACTIVE, 1.0)
    ts = np.arange(0, a.duration, 0.02)
    q = np.array([a.sample(t)[0] for t in ts])
    dq4 = np.diff(q[:, 3])
    droops = np.sum((dq4[1:] < 0) & (dq4[:-1] >= 0)) + (dq4[0] < 0)
    assert droops >= 4                                       # head goes down at least four separate times
    t_elbow = ts[np.argmax(q[:, 2] > POSE_ACTIVE[2] + 0.3)]  # upper arm starts coming down
    t_shoulder = ts[np.argmax(q[:, 1] < POSE_ACTIVE[1] - 0.2)]   # lower arm starts going back
    t_last_droop = ts[np.argmax(q[:, 3] <= 0.16)]
    assert t_last_droop < t_elbow < t_shoulder
