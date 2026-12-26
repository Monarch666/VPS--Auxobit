"""VO Health Gate, Ready Indicator, and Safe Fail-Over State Machine (Milestone V5)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

from vps.health.monitor import PiHealthSnapshot, SupervisorWatchdog
from vps.vo.tracker import VOEstimate


class GateCode(IntEnum):
    """Distinct machine-readable reason codes published as NAMED_VALUE_FLOAT VPS_GATE."""

    OPEN = 0
    SEND_FLAG_OFF = 1
    NO_FRAMES = 2
    LOW_INLIERS = 3
    HEIGHT_BELOW_MIN = 4
    HEIGHT_ABOVE_MAX = 5
    NO_FC_ATTITUDE = 6
    NO_FC_GYRO = 7
    NO_FC_HEIGHT = 8
    TELEMETRY_TOO_OLD = 9
    PI_UNHEALTHY = 10
    BENCH_ARMED_LOCKOUT = 11
    WARMUP = 12
    SEND_ERROR = 13


@dataclass(frozen=True)
class GateDecision:
    """Output of HealthGate evaluation for a single VO cycle."""

    allow_send: bool
    vps_ready: bool
    state_code: float          # 1.0 = READY, 0.5 = INITIALIZING/ARMING, 0.0 = UNHEALTHY
    gate_code: int
    gate_label: str
    reason: str
    statustext_alert: Optional[str]
    bump_reset_counter: bool


class HealthGate:
    """Fail-closed health gate with explicit gate reason codes and rate-limited alerts."""

    def __init__(
        self,
        watchdog: SupervisorWatchdog,
        min_confidence: float = 0.45,
        ready_streak_required: int = 5,
        alert_cooldown_s: float = 2.0,
        periodic_statustext_s: float = 5.0,
        min_ready_tx_hz: float = 15.0,
        ready_heartbeat_s: float = 5.0,
        min_ready_snr: float = 2.0,
    ) -> None:
        self.watchdog = watchdog
        self.min_confidence = float(min_confidence)
        self.ready_streak_required = int(max(1, ready_streak_required))
        self.alert_cooldown_s = float(alert_cooldown_s)
        self.periodic_statustext_s = float(periodic_statustext_s)
        self.min_ready_tx_hz = float(min_ready_tx_hz)
        self.ready_heartbeat_s = float(max(0.5, ready_heartbeat_s))
        self.min_ready_snr = float(min_ready_snr)

        self._healthy_streak = 0
        self._was_ready = False
        self._tx_rate_ok = False
        self._needs_reset_on_recover = False
        self._last_alert_s: float = -1e9
        self._last_ready_announce_s: float = -1e9
        self._last_alert_code: Optional[int] = None
        self._last_alert_msg: str = ""

    def _emit_blocked_alert(
        self,
        now_s: float,
        was_ready: bool,
        code: GateCode,
        reason: str,
        still_sending: bool = False,
    ) -> Optional[str]:
        periodic_due = (now_s - self._last_alert_s) >= self.periodic_statustext_s
        changed = (now_s - self._last_alert_s >= self.alert_cooldown_s) and (
            code != self._last_alert_code or reason != self._last_alert_msg
        )
        if was_ready or changed or periodic_due:
            if code == GateCode.BENCH_ARMED_LOCKOUT:
                alert = "VPS BENCH STOPPED: FC ARMED!"
            elif still_sending:
                compact = reason.replace(" < ", "<").replace(" > ", ">") if reason else code.name
                candidate = f"VPS NOT READY ({compact})"
                alert = candidate if len(candidate) <= 50 else f"VPS NOT READY:{compact[:35]}"
            else:
                compact = reason.replace(" < ", "<").replace(" > ", ">") if reason else code.name
                candidate = f"VPS OFF ({compact}) - USE GPS"
                if len(candidate) <= 50:
                    alert = candidate
                else:
                    alert = f"VPS OFF:{compact[:31]} - USE GPS"
            self._last_alert_s = now_s
            self._last_alert_code = int(code)
            self._last_alert_msg = reason
            return alert
        return None

    def _blocked_decision(
        self,
        now_s: float,
        code: GateCode,
        reason: str,
        state_code: float = 0.0,
    ) -> GateDecision:
        if code != GateCode.WARMUP:
            self._healthy_streak = 0
        was_ready = self._was_ready
        if code != GateCode.WARMUP:
            self._was_ready = False
            if was_ready:
                self._needs_reset_on_recover = True

        alert = (
            None
            if code == GateCode.WARMUP
            else self._emit_blocked_alert(now_s=now_s, was_ready=was_ready, code=code, reason=reason)
        )
        return GateDecision(
            allow_send=False,
            vps_ready=False,
            state_code=state_code,
            gate_code=int(code),
            gate_label=code.name,
            reason=reason,
            statustext_alert=alert,
            bump_reset_counter=False,
        )

    def evaluate(
        self,
        vo_res: Optional[VOEstimate],
        now_s: float,
        pi_snapshot: Optional[PiHealthSnapshot] = None,
        fc_send_enabled: bool = True,
        has_attitude: Optional[bool] = None,
        has_gyro: Optional[bool] = None,
        has_height: Optional[bool] = None,
        telem_too_old: Optional[bool] = None,
        att_age_s: Optional[float] = None,
        gyro_age_s: Optional[float] = None,
        height_age_s: Optional[float] = None,
        max_imu_age_s: float = 0.50,
        max_height_age_s: float = 0.50,
        height_m: Optional[float] = None,
        min_height_m: float = 2.0,
        max_height_m: float = 80.0,
        bench_armed_lockout: bool = False,
        tx_hz: Optional[float] = None,
        tx_count: Optional[int] = None,
        last_send_ok: bool = True,
        unrestricted: bool = False,
        link_connected: Optional[bool] = None,
        ekf_align_ok: Optional[bool] = None,
        ekf_align_reason: str = "",
        fc_pos_valid: Optional[bool] = None,
        source_set_safe: Optional[bool] = None,
    ) -> GateDecision:
        """Evaluate system + FC telemetry + VO + TX rate with numeric gate reasons."""
        if bench_armed_lockout:
            return self._blocked_decision(now_s, GateCode.BENCH_ARMED_LOCKOUT, "BENCH_ARMED_LOCKOUT FC_ARMED=True")

        if not fc_send_enabled:
            return self._blocked_decision(now_s, GateCode.SEND_FLAG_OFF, "SEND_FLAG_OFF enable_fc_send=False")

        if link_connected is False:
            return self._blocked_decision(now_s, GateCode.SEND_ERROR, "LINK_DISCONNECTED conn=None")

        if not last_send_ok:
            return self._blocked_decision(now_s, GateCode.SEND_ERROR, "SEND_ERROR last_nav_tx=False")

        if unrestricted:
            became_ready = not self._was_ready
            hb_due = self._was_ready and ((now_s - self._last_ready_announce_s) >= self.ready_heartbeat_s)
            alert_unr: Optional[str] = None
            if became_ready or hb_due:
                self._was_ready = True
                alert_unr = "VPS: READY (UNRESTRICTED)"
                self._last_ready_announce_s = now_s
                self._last_alert_s = now_s
                self._last_alert_code = int(GateCode.OPEN)
                self._last_alert_msg = alert_unr
            return GateDecision(
                allow_send=True,
                vps_ready=True,
                state_code=1.0,
                gate_code=int(GateCode.OPEN),
                gate_label=GateCode.OPEN.name,
                reason="UNRESTRICTED",
                statustext_alert=alert_unr,
                bump_reset_counter=False,
            )

        sys_ok, sys_reason = self.watchdog.evaluate(now_s=now_s, pi_snapshot=pi_snapshot)

        # Evaluate Pi / camera / FC stream blockers with specific GateCode precedence + numbers
        if "NO_CAMERA_FRAME" in sys_reason or "CAMERA_STALE" in sys_reason:
            return self._blocked_decision(now_s, GateCode.NO_FRAMES, sys_reason)

        if has_attitude is False:
            return self._blocked_decision(now_s, GateCode.NO_FC_ATTITUDE, "NO_FC_ATTITUDE att_rx=0")
        if has_gyro is False:
            return self._blocked_decision(now_s, GateCode.NO_FC_GYRO, "NO_FC_GYRO gyro_rx=0")
        if has_height is False:
            return self._blocked_decision(now_s, GateCode.NO_FC_HEIGHT, "NO_FC_HEIGHT height_rx=0")
        if telem_too_old is True or "NO_FC_TELEMETRY" in sys_reason or "FC_TELEM_STALE" in sys_reason:
            if att_age_s is not None and gyro_age_s is not None and height_age_s is not None:
                parts = []
                if att_age_s > max_imu_age_s:
                    parts.append(f"att={att_age_s:.2f}>{max_imu_age_s:.2f}s")
                if gyro_age_s > max_imu_age_s:
                    parts.append(f"gyro={gyro_age_s:.2f}>{max_imu_age_s:.2f}s")
                if height_age_s > max_height_age_s:
                    parts.append(f"h={height_age_s:.2f}>{max_height_age_s:.2f}s")
                msg = "TELEMETRY_TOO_OLD " + (" ".join(parts) if parts else f"att={att_age_s:.2f}s")
            else:
                msg = sys_reason if ("FC_TELEM" in sys_reason or "TELEM" in sys_reason) else "TELEMETRY_TOO_OLD"
            return self._blocked_decision(now_s, GateCode.TELEMETRY_TOO_OLD, msg)

        if not sys_ok:
            return self._blocked_decision(now_s, GateCode.PI_UNHEALTHY, sys_reason)

        if height_m is not None:
            if height_m < min_height_m:
                return self._blocked_decision(
                    now_s, GateCode.HEIGHT_BELOW_MIN, f"HEIGHT_BELOW_MIN {height_m:.2f} < {min_height_m:.2f} m"
                )
            if height_m > max_height_m:
                return self._blocked_decision(
                    now_s, GateCode.HEIGHT_ABOVE_MAX, f"HEIGHT_ABOVE_MAX {height_m:.2f} > {max_height_m:.2f} m"
                )

        if vo_res is None:
            return self._blocked_decision(now_s, GateCode.NO_FRAMES, "NO_FRAMES vo=None")

        if not vo_res.height_valid:
            if vo_res.height_m < min_height_m:
                return self._blocked_decision(
                    now_s, GateCode.HEIGHT_BELOW_MIN, f"HEIGHT_BELOW_MIN {vo_res.height_m:.2f} < {min_height_m:.2f} m"
                )
            return self._blocked_decision(
                now_s, GateCode.HEIGHT_ABOVE_MAX, f"HEIGHT_ABOVE_MAX {vo_res.height_m:.2f} > {max_height_m:.2f} m"
            )

        if not vo_res.valid:
            return self._blocked_decision(
                now_s,
                GateCode.LOW_INLIERS,
                f"LOW_INLIERS {vo_res.status} inl={vo_res.num_inliers}/{vo_res.num_features} rat={vo_res.inlier_ratio:.2f}",
            )

        if vo_res.confidence < self.min_confidence:
            return self._blocked_decision(
                now_s,
                GateCode.LOW_INLIERS,
                f"LOW_INLIERS conf={vo_res.confidence:.2f} < {self.min_confidence:.2f}",
            )

        self._healthy_streak += 1
        streak_ok = self._healthy_streak >= self.ready_streak_required

        if not streak_ok:
            return self._blocked_decision(
                now_s,
                GateCode.WARMUP,
                f"WARMUP({self._healthy_streak}/{self.ready_streak_required})",
                state_code=0.5,
            )

        bump_reset = False
        if self._needs_reset_on_recover:
            bump_reset = True
            self._needs_reset_on_recover = False

        # "READY FOR SWITCH" requires BOTH healthy tracker AND active TX rate >= target (with 2 Hz hysteresis once steady)
        if tx_hz is None:
            tx_rate_ok = True
        elif tx_count is not None and tx_count < 2:
            tx_rate_ok = False
            self._tx_rate_ok = False
        else:
            hz_val = float(tx_hz)
            drop_thresh = max(12.0, self.min_ready_tx_hz - 2.0) if self.min_ready_tx_hz > 2.0 else self.min_ready_tx_hz
            if self._tx_rate_ok:
                tx_rate_ok = hz_val >= drop_thresh
            else:
                tx_rate_ok = hz_val >= self.min_ready_tx_hz
            self._tx_rate_ok = tx_rate_ok
        if not tx_rate_ok:
            tx_reason = f"TX_LOW({float(tx_hz):.1f}<{self.min_ready_tx_hz:.1f}Hz,n={int(tx_count or 0)})"
            was_ready = self._was_ready
            self._was_ready = False
            alert: Optional[str] = None
            if was_ready or (tx_count or 0) >= 2:
                alert = self._emit_blocked_alert(now_s, was_ready, GateCode.OPEN, tx_reason, still_sending=True)
            return GateDecision(
                allow_send=True,
                vps_ready=False,
                state_code=0.5,
                gate_code=int(GateCode.OPEN),
                gate_label="TX_WARMING",
                reason=tx_reason,
                statustext_alert=alert,
                bump_reset_counter=bump_reset,
            )

        # Frame-alignment / FC-position / Source-set readiness check (keeps ODOMETRY sending!)
        not_aligned_reasons = []
        if source_set_safe is False:
            not_aligned_reasons.append(ekf_align_reason or "SRC_UNSAFE")
        elif ekf_align_ok is False:
            not_aligned_reasons.append(ekf_align_reason or "UNALIGNED")
        if fc_pos_valid is False and "FC_POS" not in " ".join(not_aligned_reasons):
            not_aligned_reasons.append("FC_POS_INVALID")
        if not_aligned_reasons:
            al_reason = ",".join(not_aligned_reasons)
            was_ready = self._was_ready
            self._was_ready = False
            alert_al: Optional[str] = None
            repeat_s = 30.0 if (al_reason == "SRC_UNSAFE(0)" and not was_ready) else self.periodic_statustext_s
            periodic_due = (now_s - self._last_alert_s) >= repeat_s
            changed = (now_s - self._last_alert_s >= self.alert_cooldown_s) and (al_reason != self._last_alert_msg)
            if was_ready or changed or periodic_due:
                alert_al = f"VPS: ALIGNING / NOT READY: {al_reason}"[:50]
                self._last_alert_s = now_s
                self._last_alert_code = int(GateCode.OPEN)
                self._last_alert_msg = al_reason
            return GateDecision(
                allow_send=True,
                vps_ready=False,
                state_code=0.5,
                gate_code=int(GateCode.OPEN),
                gate_label="ALIGNING",
                reason=al_reason,
                statustext_alert=alert_al,
                bump_reset_counter=bump_reset,
            )

        snr_val = float(getattr(vo_res, "snr", 5.0))
        vel_std_val = float(getattr(vo_res, "vel_std_mps", 0.1))
        snr_limited = (snr_val < self.min_ready_snr) and (
            float(vo_res.height_m) > 20.0 or vel_std_val >= 0.15
        )
        became_ready = not self._was_ready
        hb_due = self._was_ready and ((now_s - self._last_ready_announce_s) >= self.ready_heartbeat_s)
        alert: Optional[str] = None
        if snr_limited:
            if became_ready or hb_due:
                self._was_ready = True
                alert = f"VPS: LIMITED (LOW SNR={snr_val:.1f})"
                self._last_ready_announce_s = now_s
                self._last_alert_s = now_s
                self._last_alert_code = int(GateCode.OPEN)
                self._last_alert_msg = alert
            return GateDecision(
                allow_send=True,
                vps_ready=True,
                state_code=0.75,
                gate_code=int(GateCode.OPEN),
                gate_label="LIMITED",
                reason=f"LIMITED(SNR={snr_val:.1f})",
                statustext_alert=alert,
                bump_reset_counter=bump_reset,
            )

        if became_ready or hb_due:
            self._was_ready = True
            alert = "VPS: READY FOR SWITCH"
            self._last_ready_announce_s = now_s
            self._last_alert_s = now_s
            self._last_alert_code = int(GateCode.OPEN)
            self._last_alert_msg = alert

        return GateDecision(
            allow_send=True,
            vps_ready=True,
            state_code=1.0,
            gate_code=int(GateCode.OPEN),
            gate_label=GateCode.OPEN.name,
            reason="OPEN",
            statustext_alert=alert,
            bump_reset_counter=bump_reset,
        )

