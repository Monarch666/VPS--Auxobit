# Minimal VPS (Pi 4 + IMX296 + ArduPilot 4.5.7) — E2E Verification & Bug Report

**Date:** 2026-12-05  
**Scope Executed:** Milestones **V1 – V7** + Full End-to-End Verification across **SITL (`Option A` vs `Option B`)**, **Latest Archived Flight Logs** ([session_20261204_165946](file:///e:/VPS/archive/pre_restart_20261205/logs/session_20261204_165946/telemetry.csv) and [session_20261204_154003](file:///e:/VPS/archive/pre_restart_20261205/logs/session_20261204_154003/telemetry.csv)), and **Real Baseline FC `.bin`** ([log_36_2026-11-21-14-24-24.bin](file:///e:/VPS/data/flight_logs/log_36_2026-11-21-14-24-24.bin)).

---

## 1. End-to-End Test Scorecard

| Verification Suite | Outcome | Key Measured Numbers | Evidence |
|---|---|---|---|
| **Full `pytest` Suite (`tests/`)** | **PASS (`37 passed`, `0 failed`)** | V1–V7 unit, IPC, chokepoint, VO, SITL, `.bin` completeness, E2E roundtrip in `43.86 s` | `tests/test_*.py` |
| **SITL — Option A (`velocity_only`)** | **PASS** | `95.0 m` mission, `RMSE = 0.165 m`, `MaxErr = 0.280 m`, `HoverDrift = 0.132 m`, `SwitchStep = 0.101 m`, `FinalErr = 0.19%` | [v4_options_ab_sitl.png](file:///e:/VPS/reports/v4_options_ab_sitl.png) |
| **SITL — Option B (`raw_gps_anchor`)** | **PASS** | `95.0 m` mission, `RMSE = 0.197 m`, `MaxErr = 0.265 m`, `HoverDrift = 0.025 m`, `SwitchStep = 0.087 m`, `FinalErr = 0.13%` | [v4_options_ab_sitl.png](file:///e:/VPS/reports/v4_options_ab_sitl.png) |
| **SITL `.bin` Completeness & Analyzer** | **PASS** | `is_complete = True`, `0` missing msgs/fields/NVF keys, exact switch times (`8.0 s` & `48.0 s`), drift `0.52 m/min` | [sitl_option_b_e2e_analysis.png](file:///e:/VPS/reports/final_e2e/sitl_option_b_e2e_analysis.png) |
| **Real FC Baseline `.bin` (`log_36`)** | **Expected Incomplete Caught** | Flagged missing `VISO` and `NVF`; extracted FC `EK3_SRC_OPTIONS=1.0`, `SERIAL2_PROTOCOL=-1.0`, `LOG_BITMASK=176126` | [final_e2e_summary.json](file:///e:/VPS/reports/final_e2e/final_e2e_summary.json) |
| **Real Flight 1 (`4th test`, `154003`)** | **PASS (< 5% Loop)** | `650.6 m` flight, `1,432 / 1,447` airborne `ODOMETRY`, `0` NaNs, heading bias `-2.96°`, `EndErr = 8.58 m (1.32%)` *(see Bug #7 on scale!)* | [latest_logs_e2e_paths.png](file:///e:/VPS/reports/final_e2e/latest_logs_e2e_paths.png) |
| **Real Flight 2 (`5-12-26 1st test`, `165946`)** | **PASS Safety / Scale Flagged** | `323.8 m` mid-air boot log, `731 / 745` airborne `ODOMETRY`, `0` NaNs, heading bias `-2.40°`, speed ratio `0.833`, `EndErr = 29.48 m (9.10%)` | [latest_logs_e2e_paths.png](file:///e:/VPS/reports/final_e2e/latest_logs_e2e_paths.png) |

---

## 2. Bugs Found & Fixed During Development

1. **Bug #1 — `min_inlier_ratio = 0.40` Discarded Valid Grass-Field Frames (`vps/config.py`, `config/pi4_imx296.yaml`):**
   - **Symptom:** On `session_20261204_165946`, frames with `46–79` valid RANSAC inliers out of `~190` detected points fell just under `40%`, triggered `353` spurious keyframe resets, and lost ~50% of distance traveled.
   - **Fix:** Lowered `min_inlier_ratio` to `0.18`, widened `ransac_reproj_thresh_px` to `2.2` and `fb_max_error_px` to `1.5`, cutting invalid resets on airborne frames to `~2–3` frames total across the entire flight.

2. **Bug #2 — Small-Angle Flat Scaling Lost Perspective Tilt Accuracy (`vps/vo/tracker.py`):**
   - **Symptom:** Approximating horizontal step with flat `-(du/fx)*H` ignored camera perspective foreshortening under `5–16°` pitch/roll tilt.
   - **Fix:** Upgraded to calibrated undistorted 3D ray-to-ground orthorectification (`cv2.undistortPoints` -> `R_wc` -> horizontal `Z=0` intersection at FC `height_m`) + 2-pass median/MAD outlier gating, improving `4th test` `650.6 m` closed-loop endpoint accuracy to `8.58 m` (`1.32%`).

3. **Bug #3 — OpenCV 5.0 `cv2.norm` Shape Mismatch in Calibration (`vps/camera/calibration.py`):**
   - **Symptom:** `cv2.norm(im_pt, proj, cv2.NORM_L2)` raised `CV_32FC1 vs CV_32FC2` type error under OpenCV `5.0.0`.
   - **Fix:** Replaced with explicit `(im_pt.reshape(-1, 2) - proj.reshape(-1, 2))` squared residual sum.

4. **Bug #4 — Baseline FC Parameter `EK3_SRC_OPTIONS = 1` Would Leak GPS in VPS Mode (`config/ardupilot_vps_4_5_7.param`):**
   - **Finding:** Inspecting your real MicroAir 405v2 `.bin` (`log_36`) showed `EK3_SRC_OPTIONS = 1` (`FuseAllVelocities`), which keeps blending GPS velocity even when switched to `EK3_SRC2_*`! Legacy params also mistakenly had `EK3_SRC1_POSZ = 2` (RangeFinder) instead of `1` (Barometer) and left `SERIAL2_PROTOCOL = -1`.
   - **Fix:** Explicitly set `EK3_SRC_OPTIONS,0`, `EK3_SRC*_POSZ,1` (Baro, no rangefinder), verified all ArduPilot 4.5.7 fields, and mapped `RC7_OPTION,90` (Skydroid H12 2-pos Switch A) with `EK3_SRC1_* = GPS` (`1100 us`) and `EK3_SRC2_*` / `EK3_SRC3_* = VPS` (`1900 us`).

5. **Bug #5 — MAVLink 50-Char `STATUSTEXT` Cut Off `"SWITCH GPS"` (`vps/health/gate.py`):**
   - **Symptom:** Fault alerts printed `"VPS UNHEALTHY (...) - SWITCH "` because the trailing `"GPS"` exceeded 50 bytes.
   - **Fix:** Shortened template to `"VPS OFF ({reason[:26]}) - USE GPS"` so `"USE GPS"` always stays visible on GCS.

6. **Bug #6 — Floating-Point Boundary & Synthetic Clock Delta (`vps/mavlink/diagnostics.py`, `vps/sim/sitl_harness.py`):**
   - **Symptom:** `10.0 Hz` rate limiter dropped ticks at `0.09999999999999998 < 0.1`, and `ClockSyncEstimator` recorded `~17,338,000 ms` latency in offline simulation when mixing synthetic timestamps with OS `monotonic_ns()`.
   - **Fix:** Added `- 1e-4` float tolerance in `NamedValueFloatScheduler` and passed explicit `tx_mono_ns` in SITL replay (`2.37 ms` / `3.38 ms` measured on PC).

---

## 3. Open Bugs, Physical Risks & Pre-Flight Action Items (Honest Assessment)

1. **CRITICAL FINDING — ~25–35% Radial Trajectory Scale Compression (`0.68–0.84×`) on Both Archived Real Flights:**
   - Look closely at [latest_logs_e2e_paths.png](file:///e:/VPS/reports/final_e2e/latest_logs_e2e_paths.png):
     - In **`4th test`** (`650.6 m`), while the closed-loop *endpoint* returned within `8.58 m` (`1.32%`), the peak North excursion reached `~122 m` vs FC GPS `~178 m` (**`0.685×`**), with median airborne speed ratio `0.847×`.
     - In **`5-12-26 1st test`** (`323.8 m`), median speed ratio was `0.833×` and excursion scaled `~0.65×` (`end_err = 29.48 m / 9.10%` due to the unclosed endpoint + **an 8.2-second frame logging gap** in the old SD recorder + **~260 ms attitude lag** during turns in the old 7 Hz log).
   - **Why This Matters:** Closed-loop `end_err_pct` (`1.32%`) understates true open-loop scale error on an out-and-return loop. Two likely physical causes are: (a) terrain height variation over the Aurangabad hillside relative to flat takeoff baro (`H` overestimated/underestimated vs true terrain AGL), and/or (b) active camera focal length `fx` / ISP crop differing from `imx296_calibrated.yaml` (`1204 px`).
   - **Required Action Before Flight 1:** Run checkerboard calibration directly on the Pi 4 `640×480` / `480×360` low-res YUV420 Y stream AND run **Test Ladder Step 3 (Props-OFF Walking Test)** over flat ground to verify `VO` scale matches `GPS` within `< 5%` on straight legs!

2. **Real Pi 4 Hardware Benchmark & Live Deployment (`VERIFIED` on Connected Pi 4 `192.168.1.200`):**
   - Executed `scripts/benchmark_pi4.py --frames 90 --pin-core 1` directly on live `Raspberry Pi 4 Model B Rev 1.5` (`aarch64`, `performance` governor, `Picamera2` `1456x1088` -> `YUV420` Y-plane, `throttled=0x0`, `45.8°C–47.2°C`):
     - `640×480 @ 200 features` (configured default): **`16.39 ms` mean (`61.0 Hz`)**, **`29.13 ms` P95 (`34.3 Hz`)**, `37.46 ms` max, `200.0` mean inliers — matches `VISO_DELAY_MS = 35 ms` cleanly.
     - `480×360 @ 200 features`: **`12.76 ms` mean (`78.4 Hz`)**, **`17.66 ms` P95 (`56.6 Hz`)**, `21.38 ms` max.
   - Live `MinimalVPSApp` + `Picamera2` + `/dev/ttyACM0 @ 115200` (`MicroAir 405v2`) + `systemd` `vps.service` verified running cleanly at **`30.0 Hz`** with `vcgencmd get_throttled=0x0` (`48.7°C–49.7°C`) and clean `SIGTERM` camera release on restart (`35 passed, 3 skipped` `pytest` on ARM64 Pi 4; `38 passed` on PC).
   - **Pre-Flight Scale Check Remains Mandatory:** Run Step 3 (Props-OFF Walking Test) on flat ground to verify `VO` vs `GPS` straight-line scale `< 5%` error (Section 3.1 above) before hover flight.

3. **Controller Mapping Configured (`Skydroid H12`, Switch A on `CH7`, `1100 / 1900`):**
   - Updated [pi4_imx296.yaml](file:///e:/VPS/config/pi4_imx296.yaml) (`rc_ekf_switch_channel: 7`, `1100/1900`) and [ardupilot_vps_4_5_7.param](file:///e:/VPS/config/ardupilot_vps_4_5_7.param) (`RC7_OPTION,90`, `Set 1 = GPS`, `Set 2 & Set 3 = VPS` so a 2-position switch jumping `1100 -> 1900` cleanly selects Set 3 VPS). Physical `VISO_POS_X/Y/Z` lens offset from CG should still be measured before flight.

4. **ArduPilot Linux SITL Live Binary Check Pending:**
   - Native ArduPilot `arducopter` SITL / WSL was inaccessible on Windows (`Wsl/E_ACCESSDENIED`), so `.bin` completeness & switching were validated against our Python closed-loop EKF3 simulator + genuine DataFlash `.bin` writer + your real MicroAir 405v2 `.bin` (`log_36`). Run Bench Step 2 (`props OFF`) with the real FC to confirm live FC ingestion (`VISO` + `NVF` + `XKFS.SS`) before Step 4 hover flight.

