# Bench Verification & Source-Set Integration Plan (`BENCH_PLAN.md`)

**Target Hardware:** Raspberry Pi 4 Model B (`aarch64`) + Sony IMX296 downward global shutter (`640×480 YUV420 Y`) + **MicoAir405v2** running **ArduCopter V4.7.2 (`fb773567`)**, `MAV_SYSID = 8`, Skydroid H12 Switch A on `RC7` (`1051–1951 us`).  
**Hard Rule:** Do not rewrite existing working code; extend minimally, preserve [OutboundChokepoint](file:///e:/VPS/vps/mavlink/chokepoint.py), keep flight gating strict, and verify each milestone before proceeding.

---

## 1. Current Baseline (Verified in Existing Codebase)

### Already Present & Working
- **MAVLink 2.0 Enforcement & Chokepoint:** `MAVLINK20=1` + `ardupilotmega` dialect enforced in [__init__.py](file:///e:/VPS/vps/__init__.py) & [bridge.py](file:///e:/VPS/vps/mavlink/bridge.py); outbound traffic strictly gated by [OutboundChokepoint](file:///e:/VPS/vps/mavlink/chokepoint.py) (zero commands or `PARAM_SET`). Live `ODOMETRY (#331)` verified reaching Mission Planner `Mavlink Inspector` (`Comp 197`, `frame_id=20`, `estimator_type=3`, `quality=66–100`).
- **Bench CLI & Lockout Scaffolding:** `--bench-height` / `--bench-fake-height`, `--synthetic-odom`, `--unrestricted`, disarmed-only heartbeat interlock (`GateCode.BENCH_ARMED_LOCKOUT`), startup `MAVLinkSelfCheck`, FC `SYSID_THISMAV` auto-adoption (`src=8`), and rolling `ATTITUDE` / `gyro` / `height` rate measurement already exist in [cli.py](file:///e:/VPS/vps/cli.py), [app.py](file:///e:/VPS/vps/app.py), [gate.py](file:///e:/VPS/vps/health/gate.py), and [bridge.py](file:///e:/VPS/vps/mavlink/bridge.py).
- **Existing Diagnostics & `.bin` Tools:** `VPS_GATE`, `VPS_TXN`, `VPS_TXHZ`, `VPS_MAV2`, `VPS_HLTH`, `VPS_CONF`, `VPS_H_M`, `VPS_VN`, `VPS_VE`, `VPS_FEAT`, `VPS_INLR`, `VPS_INRAT`, `VPS_RAW_N/E`, `VPS_LATMS`, `VPS_TEMP`, `VPS_LOAD`, `VPS_SEQ` at `25.0 Hz` round-robin in [diagnostics.py](file:///e:/VPS/vps/mavlink/diagnostics.py); baseline `.bin` analyzer ([bin_analyzer.py](file:///e:/VPS/vps/analysis/bin_analyzer.py)) and quick checker ([check_bench_fc_bin.py](file:///e:/VPS/scripts/check_bench_fc_bin.py)); `.param` baseline ([ardupilot_vps_4_5_7.param](file:///e:/VPS/config/ardupilot_vps_4_5_7.param)).

### Remaining Gaps to Close for Strict Bench Acceptance (`B1–B5`)
1. **Bench Mode Parity & Isolation:**
   - Need `NAMED_VALUE_FLOAT "VPS_MODE"` (`0 = flight`, `1 = bench_height`, `2 = synthetic_odom`).
   - Bench overrides must **never** resume after arming (`BENCH_ARMED_LOCKOUT` latches permanently until process restart), and real-flight `vps.service` must run with **strict flight gating** (remove temporary `--unrestricted` flag).
   - Ensure `--bench-height` and `--synthetic-odom` route through the exact same `ODOMETRY` encoder, `output_rate_hz`, `frame_id`/`child_frame_id`, and covariance rules as real flight.
2. **Gate & Ready Logic Hardening:**
   - Ensure `"VPS: READY FOR SWITCH"` requires `ODOMETRY` actually sent at `>= target rate` over a **sliding N-second window** (not just 2 samples), healthy tracker, valid height, AND **healthy FC EKF feedback** when observable (`EKF_STATUS_REPORT` flags/variances — currently not parsed in `FCTelemetryBuffer`).
   - Add `frame_id` / `child_frame_id` unit check against ArduPilot 4.7.2 ExternalNav docs.
3. **In-Flight Diagnostics & Restart/Sequence Tracking:**
   - Add persistent **`VPS_BOOT`** counter in `NAMED_VALUE_FLOAT` (`<= 10 chars`, incremented in `logs/vps_lifecycle.json`) and emit restart/unclean-exit & `VO Keyframe reset` causes cleanly as `NVAL` + log events without spamming or starving other keys (`~10–20 msg/s` total budget).
4. **Full Log Verifier (`scripts/verify_bin.py`):**
   - Dynamic `FMT` field discovery (never hardcoded columns) for `VISP`/`VISV`/`VISO` + `NVAL`/`NVF`.
   - Checks counts, rates, time ranges, motion responsiveness (`std/range > 0` during motion), Pi `NVAL` vs FC `VIS*`/`XKF1` timeline comparison, `XKFS` source-set history, `MSG` events (`EKF variance`, `failsafe`, `Using EKF Source Set`), `RCIN.C7`, all expected `PARM` values (including `LOG_DISARMED`, `FS_EKF_ACTION`, `SERIALx_*`, `EK3_SRC1/2/3_*`), explicit **60 s source-set-3 stability FAIL on any EKF variance/failsafe**, per-check `PASS`/`FAIL` table, and plots.
5. **Guided Hand-Motion Bench Script (`scripts/bench_motion.py`) & 4.7.2 Source-Set Checklist:**
   - Keypress-guided console tool emitting phase markers via `NAMED_VALUE_FLOAT` (`still 10s -> forward 1m -> back -> left -> right -> still`) using real IMX296 over textured floor, then verified automatically by `verify_bin.py` for sign (`+vx` forward, `-vx` back, `+vy` right, `-vy` left), rough magnitude, and return-to-`~0` stop behavior.
   - Verify ArduCopter `4.7.2` ExternalNav parameter & MAVLink `ODOMETRY` docs online (no memory assumptions) and produce commented `.param` + step-by-step 60s Source-Set-3 Bench Checklist.

---

## 2. Hard Safety Architecture
- **Single Outbound Chokepoint:** [OutboundChokepoint](file:///e:/VPS/vps/mavlink/chokepoint.py) continues blocking everything outside `{HEARTBEAT, ODOMETRY, VISION_POSITION_ESTIMATE, VISION_SPEED_ESTIMATE, STATUSTEXT, NAMED_VALUE_FLOAT, TIMESYNC, SYSTEM_TIME}` (zero `COMMAND_LONG` or `PARAM_SET`).
- **Latched Disarmed-Only Bench Lockout:** If `bench_fake_height_m` or `synthetic_odom` is active and FC `HEARTBEAT` has `MAV_MODE_FLAG_SAFETY_ARMED`, immediately latch `_bench_armed_aborted = True`, block `ODOMETRY` (`GateCode.BENCH_ARMED_LOCKOUT`), emit `"VPS BENCH STOPPED: FC ARMED!"`, and exit the loop cleanly — cannot resume without process restart.
- **Strict Real Flight Gating:** Remove `--unrestricted` from production `vps.service`; bench overrides require explicit CLI flags (`--bench-height` / `--synthetic-odom`) and fail closed when armed.

---

## 3. Milestones (Approval Gate Before Coding Each)

| Milestone | Scope | Verification & Exit Criteria |
|---|---|---|
| **B1** | Add `VPS_MODE` NVF (`0/1/2`), latched disarmed lockout, sustained `N`-sec `TX_HZ` + observable FC `EKF_STATUS_REPORT` check for `READY FOR SWITCH`, numeric gate reasons across all codes, same `ODOMETRY` encoder/rate/frame/cov path for bench & flight, remove `--unrestricted` from flight service. | New + existing `pytest` unit tests pass on PC & Pi 4; live Pi 4 bench test proves `--synthetic-odom --bench-height` transmits real `VISO/VISP/VISV` with `VPS_TXN/TXHZ/MAV2/MODE` and locks out permanently if armed flag flips true. |
| **B2** | Add persistent `VPS_BOOT` NVF + `logs/vps_lifecycle.json` crash/restart audit, throttle/prioritize round-robin scheduler at `15–20 msg/s` so all NVF metrics (height, vel, conf, gate, TX, boot) appear reliably in every flight/ground state without starving; suppress spammy keyframe-reset logs. | Unit tests confirm all 19 NVF keys emit cleanly within `< 1.3 s` at `15–20 Hz` in every state (`GROUND`, `TRACKING`, `UNHEALTHY`), and simulated restart increments `VPS_BOOT`. |
| **B3** | Implement [scripts/verify_bin.py](file:///e:/VPS/scripts/verify_bin.py) (`DFReader`, dynamic `FMT` discovery for `VISP`/`VISV`/`VISO`, rate/motion/timeline vs `NVAL` checks, `XKFS`, `MSG` EKF variance/failsafe detector, `RCIN.C7`, `PARM` audit, plots) + tests on synthetic/real `.bin` logs. | `pytest` passes on synthetic `.bin` (PASS) + real [`2026-12-05 15-26-46.bin`](file:///e:/VPS/DroneLogs/QUADROTOR/8/2026-12-05%2015-26-46.bin) (FAILs zero-`VIS*` & EKF variance as expected); plots generated cleanly. |
| **B4** | Implement [scripts/bench_motion.py](file:///e:/VPS/scripts/bench_motion.py) keypress-guided phases (`still 10s -> fwd 1m -> back -> left -> right -> still`) logging NVF phase markers (`VPS_PHSE`) + live Pi IMX296 test over textured floor; extend `verify_bin.py` to check directional signs & settle-to-zero. | Unit tests + real props-OFF Pi 4 + IMX296 bench motion run `.bin` verified by `verify_bin.py` showing correct `+X/-X/+Y/-Y` signs, rough `~1 m` step scale, and near-zero stop velocity. |
| **B5** | Verify ArduCopter 4.7.2 ExternalNav + `ODOMETRY (#331)` docs online; finalize commented `.param` (Set 1 GPS, Set 2 safe horizontal source, Set 3 matching Pi `ODOMETRY`, `LOG_DISARMED`, `FS_EKF_*`); add param consistency checks to `verify_bin.py`; document props-OFF **60 s Source-Set-3** checklist & verify on bench `.bin`. | Doc citations verified; `verify_bin.py` passes real props-OFF **60 s Set-3 hold** `.bin` with `VISP/VISV/VISO` active and zero `EKF variance` / failsafe messages. |

---

## 4. Open Questions Before Coding Milestone B1 (Up to 5)

1. **FC Link Port & `SYSID_THISMAV`:** Right now [pi4_imx296.yaml](file:///e:/VPS/config/pi4_imx296.yaml) uses USB `/dev/ttyACM0 @ 115200` and auto-adopted FC `MAV_SYSID = 8` (`Vehicle 8 / Comp 197`), while your prompt notes `"MAVLink 2 over a UART, Pi = system 1 / component 197"`. For these bench tests & flight, should the Pi use **USB `/dev/ttyACM0 @ 115200`** or **UART `/dev/serial0 @ 921600` (`TELEM2 / SERIAL2`)**, and should Pi **`source_system` stay `8`** (matching your FC's `MAV_SYSID=8`) or stay `1`?
2. **Output Mode & Source Sets (`Pos+Vel` vs `Velocity-Only`):** Pi currently sends both anchored NED Position + Body-FRD Velocity in `ODOMETRY (#331)` (`raw_gps_anchor`, matching **`POSXY=6, VELXY=6`** in Set 3). Do you want to stay on **`Position + Velocity` (`POSXY=6, VELXY=6`)** for Set 3 (or **Velocity-only `POSXY=0, VELXY=6`**), and for **Set 2 (`1200–1800 us` safety band)** do you prefer **GPS (`3, 3`)** or **VPS (`6, 6`)** as its valid horizontal source?
3. **Strict Flight Gate Thresholds & `vps.service`:** Are the current flight gate thresholds in [pi4_imx296.yaml](file:///e:/VPS/config/pi4_imx296.yaml) good as-is (`min_height_m: 2.0`, `max_height_m: 80.0`, `min_confidence_to_send: 0.45`, `min_inliers: 12`, `min_inlier_ratio: 0.18`, `max_imu_age_s: 0.50`, `max_frame_gap_s: 0.35`, `max_cpu_temp_c: 80.0`), and should I **remove `--unrestricted`** from `/etc/systemd/system/vps.service` now so real flight gating stays strict while bench tests run explicitly via `--bench-height` / `--synthetic-odom`?
4. **Config File Layout:** Keep the single [pi4_imx296.yaml](file:///e:/VPS/config/pi4_imx296.yaml) + [imx296_calibrated.yaml](file:///e:/VPS/config/imx296_calibrated.yaml) layout (with bench options strictly CLI-only so bench settings can never accidentally persist into flight config), or do you want any layout change?
5. **Ready Target Rate & Window (`N` seconds) + `.param` Filename:** Should `"READY FOR SWITCH"` require **`>= 15.0 Hz`** (`75%` of `20 Hz` `output_rate_hz`) sustained over **`N = 2.0 s`** (and no EKF variance flags if `EKF_STATUS_REPORT` is arriving), and should Milestone B5 update [ardupilot_vps_4_5_7.param](file:///e:/VPS/config/ardupilot_vps_4_5_7.param) in place or write an explicitly named `ardupilot_vps_4_7_2.param` for your `ArduCopter 4.7.2` FC?

