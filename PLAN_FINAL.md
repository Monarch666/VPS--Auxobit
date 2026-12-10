# PLAN_FINAL — VPS Production Stabilization, Spot-Hold, and Loop Closure Roadmap

**Platform:** Raspberry Pi 4 (IMX296 downward global-shutter camera) + MicroAir405v2 (ArduCopter 4.7.2, MAVLink 2)  
**Verified FC Parameters (`6_09-12-2026_13-03-50.bin`):** `MAV_SYSID=1`, `RC7_OPTION=90`, `EK3_SRC3_POSXY=6`, `EK3_SRC3_VELXY=0`, `EK3_SRC3_YAW=1`, `EK3_SRC_OPTIONS=0`, `VISO_TYPE=1`, `VISO_POS_M_NSE=10`, `VISO_VEL_M_NSE=0.3`, `VISO_DELAY_MS=40`, `VISO_ORIENT=25`, `FS_EKF_ACTION=1`, `MAV1_RAW_SENS=50`, `MAV1_EXTRA1=50`, `MAV1_POSITION=10`, `MAV1_OPTIONS=0`.

---

## 1. Verified ArduCopter 4.7.2 Behavior (`ardupilot.org` Docs Audit)

1. **`ODOMETRY` Covariance & Quality (`AP_VisualOdom_MAV` + EKF3):**
   - `pose_covariance` diagonal elements `[0, 6, 11]` (position variance) and `[15, 18, 20]` (attitude variance) ARE consumed and clamped to a floor of `max(VISO_POS_M_NSE, sqrt(pose_cov))` (up to `100 m`).
   - `velocity_covariance` inside `ODOMETRY` is **NOT** used directly for dynamic EKF3 velocity weighting in `AP_VisualOdom_MAV`; instead, ArduPilot 4.7.2 weights EKF3 external-nav velocity via **`VISO_VEL_M_NSE`** and linearly interpolates between **`EK3_VIS_VERR_MIN`** (max `quality=100`) and **`EK3_VIS_VERR_MAX`** (min accepted `quality`) using `ODOMETRY.quality` (`-1` = failed, `1..100` = valid; gated by `VISO_QUAL_MIN`). **Action:** Populate both `velocity_covariance` (for logging/honesty) AND map W4 velocity sigma `sigma_v` cleanly into `ODOMETRY.quality`.
2. **`reset_counter` Semantics:** Incrementing `reset_counter` triggers `get_reset_timestamp_ms()` in `AP_VisualOdom_MAV`, telling EKF3 to accept a discrete position/origin jump immediately rather than rejecting it via `EK3_POS_I_GATE`. Only bump `reset_counter` on Set 1 re-alignment steps (`> 0.50 m`) or explicit stationary large loop closures—never during continuous slow tracking or active flight unless stationary.
3. **Timing & Streams:** `VISO_DELAY_MS` shifts incoming `ODOMETRY` back into EKF3's IMU buffer (`writeExtNavData`); setting `MAV1_POSITION >= 10` (recommended `20` Hz) and `MAV1_OPTIONS=4` ("Ignore Streamrate") ensures `LOCAL_POSITION_NED` stays stable even if a GCS connects (`MAVn_*` replaces legacy `SRn_*` in ArduPilot 4.7.x).
4. **Source Switching (`RC7_OPTION=90`):** PWM `~1051` = Set 1 (GPS), `~1500` = Set 2 (no horizontal source in current setup -> treat as unsafe), `~1951` = Set 3 (ExternalNav). Note `VISO_POS_M_NSE` sets the position weighting floor and `FS_EKF_ACTION=1` enters Land on EKF failsafe.

---

## 2. Current Codebase Baseline & Gap Analysis

Full local suite currently passes **78/78 tests** (`pytest -q`).

| Area | Already Present in Repo | Remaining Gaps vs Final Spec |
| :--- | :--- | :--- |
| **W1/W2/W3 Frame Alignment, Source Set, Ready & Yaw** | `EKFLocalAligner` (`vps/mavlink/frame_alignment.py`), `FCTelemetryBuffer` source-set + yaw-jump logic (`vps/mavlink/bridge.py`), `HealthGate` alignment checks (`vps/health/gate.py`), `use_new_frame_alignment: false` default (`--use-new-alignment` flag). | 1. **System ID mismatch**: `config/pi4_imx296.yaml` has `source_system: 8, target_system: 8`, whereas FC `MAV_SYSID=1` and spec says `Pi = 1 / 197`.<br>2. **`packaging/vps.service`** passes `--unrestricted`, which bypasses READY/alignment checks (why `13:03` emitted `READY (UNRESTRICTED)` on ground).<br>3. `HealthGate` alert reads `"VPS: ALIGNING / NOT READY: ..."` (align with `"VPS: NOT READY: <reason with numbers>"` if preferred). |
| **W4 Velocity Quality & Lag** | Fixed `time_offset_ms`, `VPS_RCOR`, `VPS_JIT`, `VPS_GYRHZ`, basic `vel_std_mps`, [ardupilot_4_7_2_vps_proposal.param](file:///e:/VPS/config/ardupilot_4_7_2_vps_proposal.param). | 1. Velocity covariance scaling with acceleration + speed + rot rate + SNR + inliers + height (`floor ~0.15 m/s`) mapped to `ODOMETRY.quality` + `velocity_covariance`.<br>2. Online velocity lag estimation/compensation (**`VPS_VELLAG`**) and recommended `VISO_DELAY_MS` diagnostic.<br>3. KF velocity fusion of registration displacement + gyro + optional FC velocity with outlier gating.<br>4. `.param` update to `VISO_VEL_M_NSE ~ 0.5` initial + `VISO_POS_M_NSE` `10->5->2->1` staged ladder. |
| **W5 Hover Anchor** | `AnchorRegistrationVIO` + `RolloutController` (`vps/vo/anchor_vio.py`) with homography/affine RANSAC, 60% overlap handoff, `_PositionOnlyKalman2D`, `VPS_ANCH`, `VPS_REG`, `NEW_*` shadow logging. | 1. **`VPS_HOLD`** metric (hover registration error in cm when nearly stationary).<br>2. Full continuity check (`step <= 0.2 m/frame`, `gap <= 0.2 s` + recorded-dataset validation) gating `--promote-new-estimator`. |
| **W6 Loop Closure** | None yet. | **Not built yet:** Memory-capped (`<= 500`) keyframe DB (`<= 300` ORB pts + permanent `>= 3-5 m` takeoff keyframes), candidate selection (cov radius, `+/-30%` height, min time/dist gap, north-aligned scale-normalized frames), ORB + ratio + RANSAC (`>= 40` inliers, `>= 0.5` ratio, `2-of-3` temporal consistency `<= 1 m`, `|corr| <= 3*sigma`, low-texture reject), 2D Gauss-Newton pose graph + slew (`<= 0.3 m/s`) / stationary `reset_counter++`, yaw-jump lockout, shadow default (`LC_N`, `LC_INL`, `LC_ERR`, `LC_REJ`), separate-process worker (`1-5 Hz`). |
| **W7 RECORD & Replay** | `FlightVideoRecorder` (`vps/camera/recorder.py`), `scripts/replay_recorded_flight.py`, `replay_recorded_dataset()` (`vps/analysis/vio_evaluator.py`). | Move disk I/O + JPEG/AVI encoding cleanly to a separate process (vs daemon thread) + explicit free-disk-space check (`shutil.disk_usage`) + Pi 4 perf benchmark under active recording. |
| **W8 Evaluation Tools** | `scripts/calib_from_flight.py`, `simulate_ekf_alignment_on_bin()` (Dec 9 13:03 check: stationary ToVPS max `0.39 m < 1.5 m`, ToGPS max `1.54 m < 3.0 m`), `tests/test_ekf_frame_alignment.py`. | 1. Extend `calib_from_flight.py` with **error as % of distance travelled (mean/max/end, GPS lag-compensated)** and **per-segment scale/rotation** + PNG plots.<br>2. Build **`scripts/hold_eval.py`** (`PSCN/PSCE`, stick-centred stretches, true drift, EKF vs GPS vel `< 0.2 m/s`, hold `< 1 m`, braking distance `<= 1.5x` GPS).<br>3. Build **`scripts/loop_eval.py`** (candidates/accepted/rejected, false positives, pre/post error vs GPS). |
| **W9 FC Logging** | `NamedValueFloatScheduler` (`vps/mavlink/diagnostics.py`) at 25 Hz. | Missing `VPS_VELLAG`, `VPS_HOLD`, `LC_N/LC_INL/LC_ERR/LC_REJ`. Seed ALL W9 keys at startup so all values emit in every state (capped at `10-20 Hz`, round-robin). |

---

## 3. Pi 4 Process Architecture & Performance Budget

- **Process 0 (Capture):** Dedicated `CaptureProcessWorker` reading Y-plane into shared memory (`>= 25 fps` target, stable capture timestamping + jitter logging `VPS_JIT`).
- **Process 1 (Real-Time Tracking & MAVLink Loop):** Runs VO + EKF local alignment + Velocity KF + `HealthGate` + `OutboundChokepoint` (`ODOMETRY` `>= 20-30 Hz`, target `< 35 ms` latency, zero stream gaps).
- **Process 2 (Heavy Registration / Loop Closure Worker, 1-5 Hz):** Asynchronous `multiprocessing` worker consuming downscaled/de-rotated keyframes + pose priors over bounded IPC queues so RANSAC/ORB/pose-graph optimization never stalls real-time tracking (`CPU < 80%`).
- **Process 3 (Optional RECORD Worker, off by default):** Rate-limited downscaled grayscale JPEGs + timestamps + IMU/attitude stream in a separate process with pre-flight and live free-disk-space guards.

---

## 4. Safety & Rollout Hard Rules

1. **Legacy Default Until Proven:** Keep legacy VO + alignment active by default until new logic passes continuity (`<= 0.2 m/frame` step, `<= 0.2 s` gap) and offline log/replay gates; run new estimators in shadow (`NEW_*`, `LC_*`) with explicit config opt-in and automatic fallback + logged reason.
2. **Outbound Whitelist:** `OutboundChokepoint` strictly permits ONLY `HEARTBEAT`, `ODOMETRY` (or `VISION_*`), `STATUSTEXT`, `NAMED_VALUE_FLOAT`, `TIMESYNC`/`SYSTEM_TIME`. Zero `COMMAND_LONG`, `PARAM_SET`, or mode changes.
3. **Zero ODOMETRY Gaps / Fail-Safe:** Under uncertain source set, yaw jump, or tracker degradation, keep sending finite `ODOMETRY` using last aligned output + degraded confidence/high covariance and log why. Never weaken guards to pass a test.
4. **Systemd Watchdog:** `vps.service` (`Restart=always`, `WatchdogSec=15s`), persistent boot/restart counter & shutdown/fault reason logging.

---

## 5. Staged Milestones & Acceptance Gates (Wait for Approval Before Each)

### Milestone M1 — W1 + W2 + W3 + W8 Switch Replay/Stress & Diagnostics Parity
- **Scope:** Align remaining M1 details (`calib_from_flight.py` lag-compensated `% of distance travelled` + per-segment scale/rotation + timeline plots; exact `"VPS: NOT READY: <reason with numbers>"` wording if requested; W9 baseline NVF seeding within `10-20 Hz`; resolve `MAV_SYSID=1` vs `8` and `vps.service --unrestricted`).
- **Verification / Deliverable:** Switch table (`to VPS < 1.5 m`, `to GPS < 3.0 m` stationary; moving separated), toggle/unknown/mid-switch stress test, time-series plots, full `pytest`.

### Milestone M2 — W4 Velocity Quality, Delay Compensation & `hold_eval.py`
- **Scope:** Dynamic velocity uncertainty `sigma_v` (`floor ~0.15 m/s`) mapped to `ODOMETRY.quality` + `velocity_covariance`; online velocity lag estimator/compensator (`VPS_VELLAG`, suggested `VISO_DELAY_MS`); velocity KF fusing registration + gyro + FC velocity with outlier gating; build `scripts/hold_eval.py`.
- **Verification / Deliverable:** Run `hold_eval.py` on the 13:03 and 10:45 logs (identifying stick-centred hover stretches, `PSCN/PSCE`, EKF velocity error vs `< 0.2 m/s`, hold `< 1 m`, braking distance `<= 1.5x` GPS mode) + updated tests.

### Milestone M3 — W7 RECORD Mode (Separate Process + Disk Guard) & Replay Benchmark
- **Scope:** Move `FlightVideoRecorder` encoding/disk writes into a dedicated process with free-disk-space safety guard; benchmark Pi 4 CPU (`< 80%`), loop fps (`>= 25 fps`), ODOMETRY rate (`>= 20 Hz`), and dropped frames while recording; verify end-to-end offline replay on recorded dataset + `.bin`.
- **Verification / Deliverable:** Pi 4 resource/latency benchmark report + replay test against GPS truth.

### Milestone M4 — W5 Hover Anchor Registration + `VPS_HOLD` + Replay Gate
- **Scope:** Add `VPS_HOLD` (stationary hover registration residual in cm), verify `AnchorRegistrationVIO` scale (`< 1%` error target), hover hold (`< 1 m` / `< 2%` route drift), zero steps `> 0.2 m/frame`, and continuity-gated `RolloutController` with automatic fallback on recorded flight replay.
- **Verification / Deliverable:** Replay comparison (legacy vs `AnchorRegistrationVIO`) + continuity/fallback tests.

### Milestone M5 — W6 Loop Closure (Shadow Mode Default) + `loop_eval.py`
- **Scope:** Separate `1-5 Hz` loop-closure process; `<= 500` keyframe DB (`<= 300` ORB keypoints, permanent `>= 3-5 m` takeoff frames); north-aligned scale-normalized candidate verification (`>= 40` inliers, `>= 0.5` ratio, `2-of-3` temporal agreement `<= 1 m`, `|corr| <= 3*drift_sigma`, low-texture reject); 2D Gauss-Newton pose graph; slew (`<= 0.3 m/s`) / stationary reset; yaw-jump lockout; return-to-takeoff relocalization; `LC_N/INL/ERR/REJ` logging; `scripts/loop_eval.py`.
- **Verification / Deliverable:** `loop_eval.py` results in shadow mode showing `0` false positives and reduced GPS error after every accepted closure before any live apply flag is enabled.

### Milestone M6 — ArduPilot 4.7.2 `.param` Proposal, Full W9 Logging Audit & Staged Flight-Test Ladder
- **Scope:** Finalize `config/ardupilot_4_7_2_vps_proposal.param` (`EK3_SRC3_VELXY=6`, initial `VISO_VEL_M_NSE ~0.5` then evidence-based reduction, `VISO_POS_M_NSE` `10->5->2->1` ladder after M1/W1 verification, calibrated `VISO_DELAY_MS`, `MAV1_POSITION`, `MAV1_OPTIONS=4`) + staged flight-test procedure document + full regression check across all `.bin` logs in `/logs`.

