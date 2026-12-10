"""Unit tests for scripts/auto_poweroff.py power-off supervisor state machine."""

from __future__ import annotations

from scripts.auto_poweroff import AutoPoweroffStateMachine


def test_ssh_keeps_pi_on_then_5min_idle_after_disconnect() -> None:
    sm = AutoPoweroffStateMachine(post_disarm_timeout_s=60.0, no_ssh_idle_timeout_s=300.0)

    # Active SSH session keeps Pi on even after 15 minutes
    for t in (0.0, 300.0, 900.0):
        dec = sm.step(now_s=t, ssh_connected=True, fc_connected=False, armed=False)
        assert not dec.should_poweroff
        assert dec.reason == "SSH_CONNECTED"

    # SSH disconnects at t=905 -> starts fresh 5-minute (300s) timer
    dec = sm.step(now_s=905.0, ssh_connected=False, fc_connected=False, armed=False)
    assert not dec.should_poweroff
    assert dec.reason == "NO_SSH_IDLE_WAIT"
    assert dec.countdown_s == 300.0

    # Still alive at 4m59s (t=1204)
    dec = sm.step(now_s=1204.0, ssh_connected=False, fc_connected=False, armed=False)
    assert not dec.should_poweroff

    # Triggers cleanly at 5m (t=1205)
    dec = sm.step(now_s=1205.0, ssh_connected=False, fc_connected=False, armed=False)
    assert dec.should_poweroff
    assert dec.reason == "NO_SSH_IDLE_TIMEOUT"


def test_post_flight_disarm_1min_poweroff_and_rearm_cancel() -> None:
    sm = AutoPoweroffStateMachine(post_disarm_timeout_s=60.0, no_ssh_idle_timeout_s=300.0)

    # No SSH on field startup, drone arms at t=120
    assert not sm.step(0.0, ssh_connected=False, fc_connected=True, armed=False).should_poweroff
    dec = sm.step(120.0, ssh_connected=False, fc_connected=True, armed=True)
    assert not dec.should_poweroff
    assert dec.reason == "FC_ARMED"

    # Flies 15 minutes -> stays ON
    dec = sm.step(1020.0, ssh_connected=False, fc_connected=True, armed=True)
    assert not dec.should_poweroff

    # Lands and disarms at t=1025 -> starts 60s timer
    dec = sm.step(1025.0, ssh_connected=False, fc_connected=True, armed=False)
    assert not dec.should_poweroff
    assert dec.reason == "POST_FLIGHT_DISARM_WAIT"
    assert dec.countdown_s == 60.0

    # Re-arms at t=1070 (45s later) -> cancels shutdown timer!
    dec = sm.step(1070.0, ssh_connected=False, fc_connected=True, armed=True)
    assert not dec.should_poweroff
    assert dec.reason == "FC_ARMED"

    # Lands and disarms again at t=1200
    assert not sm.step(1200.0, ssh_connected=False, fc_connected=True, armed=False).should_poweroff
    assert not sm.step(1259.0, ssh_connected=False, fc_connected=True, armed=False).should_poweroff
    dec = sm.step(1260.0, ssh_connected=False, fc_connected=True, armed=False)
    assert dec.should_poweroff
    assert dec.reason == "POST_FLIGHT_DISARM_TIMEOUT"


def test_ssh_prevents_post_flight_shutdown_while_connected() -> None:
    sm = AutoPoweroffStateMachine(post_disarm_timeout_s=60.0, no_ssh_idle_timeout_s=300.0)
    sm.step(10.0, ssh_connected=True, fc_connected=True, armed=True)
    sm.step(20.0, ssh_connected=True, fc_connected=True, armed=False)
    dec = sm.step(200.0, ssh_connected=True, fc_connected=True, armed=False)
    assert not dec.should_poweroff
    assert dec.reason == "SSH_CONNECTED"
    # Even after SSH disconnects at t=205, wait full 60s grace period before powering off
    dec = sm.step(205.0, ssh_connected=False, fc_connected=True, armed=False)
    assert not dec.should_poweroff
    assert dec.reason == "POST_FLIGHT_DISARM_WAIT"
    assert not sm.step(259.0, ssh_connected=False, fc_connected=True, armed=False).should_poweroff
    dec = sm.step(260.0, ssh_connected=False, fc_connected=True, armed=False)
    assert dec.should_poweroff
    assert dec.reason == "POST_FLIGHT_DISARM_TIMEOUT"


def test_mid_flight_usb_drop_does_not_trigger_60s_poweroff() -> None:
    sm = AutoPoweroffStateMachine(post_disarm_timeout_s=60.0, no_ssh_idle_timeout_s=300.0)
    sm.step(10.0, ssh_connected=False, fc_connected=True, armed=True)
    # Momentary USB loss reports fc_connected=False (or None) -> must NOT start 60s disarm timer
    dec = sm.step(12.0, ssh_connected=False, fc_connected=False, armed=False)
    assert not dec.should_poweroff
    assert dec.reason == "NO_SSH_IDLE_WAIT"
    dec = sm.step(100.0, ssh_connected=False, fc_connected=None, armed=None)
    assert not dec.should_poweroff
    assert dec.reason == "NO_SSH_IDLE_WAIT"
