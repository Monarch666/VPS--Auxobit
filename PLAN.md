# Minimal Visual Odometry System (VPS) for ArduPilot — Implementation Plan

**Scope:** Clean-slate, minimal downward monocular visual odometry companion for Raspberry Pi 4 (`Raspberry Pi OS 64-bit Lite`) + Sony `IMX296` global-shutter camera + ArduPilot flight controller over MAVLink 2.

> **Strict Non-Goals (Out of Scope):**
> - **No** vision-based height estimation (`HeightFromFlow` / VPS `DISTANCE_SENSOR` output)
> - **No** satellite map matching, GeoTIFF database, or orthophoto localization
> - **No** shadow-mode duplicate logging/recording framework or onboard video dump by default
> - **No** web dashboard on the Pi by default (ground station inspector displays `NAMED_VALUE_FLOAT` + `STATUSTEXT` directly)

*(Previous pre-restart plan preserved at [PLAN_legacy.md](archive/pre_restart_20261205/PLAN_legacy.md).)*

---

## 1. System Architecture & Real-Drone Design

```
+-----------------------------------------------------------------------------+
| Raspberry Pi 4 (64-bit Lite, headless, performance governor, active cooling)|
|                                                                             |
|  Core 0: Capture Process          Core 1: Tracking / VO Process             |
|  +-----------------------+  shm   +--------------------------------------+  |
|  | Picamera2 / libcamera | -----> | Y-plane ROI (<=640x480)              |  |
|  | YUV420 -> Y plane     |        | Shi-Tomasi + Pyr-LK (FB check)       |  |
|  | CLOCK_MONOTONIC ts_ns |        | FC gyro/att de-rotation + RANSAC     |  |
|  +-----------------------+        | Keyframe pos + vel + confidence      |  |
|                                   +------------------+-------------------+  |
|                                                      | shm / queue          |
|  Core 2/3: MAVLink + Supervisor Process              v                      |
|  +-----------------------------------------------------------------------+  |
|  | Clock sync (CLOCK_MONOTONIC <-> TIMESYNC/SYSTEM_TIME + VISO_DELAY_MS) |  |
|  | Height from FC (LOCAL_POSITION_NED / GLOBAL_POSITION_INT / DIST_SENS) |  |
|  | Frame Alignment (Option A vel-only vs Option B raw-GPS anchor)        |  |
|  | Health Gate + Ready Indicator + Thermal/Throttle Monitor              |  |
|  | Outbound Chokepoint (OFF by default; strict allowlist enforced)       |  |
|  +----------------------------------+------------------------------------+  |
+-------------------------------------|---------------------------------------+
                                      | MAVLink 2 (UART PL011 or USB-serial @ 921600)
                                      v
+-----------------------------------------------------------------------------+
| ArduPilot Flight Controller                                                 |
|  - EKF3 Source Set 1: GPS (Pos/Vel=GPS, Alt=Baro, Yaw=Compass)              |
|  - EKF3 Source Set 2: VPS (Pos/Vel=ExternalNav, Alt=Baro, Yaw=Compass)      |
|  - RCx_OPTION aux switch (TODO_CONTROLLER placeholders)                     |
|  - Onboard .bin DataFlash Log (VISO, EKF/XKF, GPS, BARO, IMU, ATT, RCIN,   |
|    PARM, MSG, NAMED_VALUE_FLOAT -> single source of truth for analysis)     |
+-----------------------------------------------------------------------------+
```

---

## 2. Hard Constraints & Safety Guarantees

### 2.1 Raspberry Pi 4 Compute & Power Constraints
- **Target:** `>= 15 Hz` VO rate (`25+ Hz` desirable) with measured, stable latency — **final compute/FPS budget will be set from V1 real Pi 4 benchmarks, not guessed beforehand**.
- **Zero Python RGB conversion:** Request low-res `YUV420` stream (`640x480` or smaller, e.g., `480x360` / `640x480`) from `libcamera`; copy/view only the **Y plane** into `multiprocessing.shared_memory`.
- **Intrinsics scaling:** Scale calibrated IMX296 intrinsics (`1456x1088`, `fx ~ 1207`, `fy ~ 1199` / verified calibration) linearly to the exact processing crop/resolution.
- **Process layout:** Multi-process (`capture`, `vo_tracker`, `mavlink_io`) with shared memory, core pinning (`os.sched_setaffinity`), CPU governor `performance`, and `vcgencmd get_throttled` / temperature polling.
- **Zero default SD writes:** No frame recording by default; explicit `--debug-save-frames` flag off by default.

### 2.2 Height Source & Flat-Ground Assumption
- Height $H$ used for metric scaling ($\text{GSD} = H / f_{\text{px}}$) comes **solely from the FC**:
  - Default: FC EKF relative altitude (`LOCAL_POSITION_NED.z` / `GLOBAL_POSITION_INT.relative_alt`, baro + IMU fused).
  - Optional: `DISTANCE_SENSOR` if a rangefinder is fitted (boolean/enum config switch).
- **Validity bounds:** Output marked invalid below `min_height_m` (default `2.0 m`) and above `max_height_m` (configurable, e.g. `80.0 m`).
- **Assumption:** Terrain is approximately flat near takeoff/flight area (Aurangabad open fields: initial tests `3–10 m`, later `30–60 m`). Documented clearly in README.

### 2.3 Safety & Outbound MAVLink Chokepoint
- **Sending OFF by default:** Explicit `--enable-fc-send` CLI / config flag required to emit `ODOMETRY` (or `VISION_*`). Default `--log-only` mode emits **only `HEARTBEAT`**.
- **Single Outbound Chokepoint:** Every packet passes through one strict allowlist filter permitting ONLY:
  - `HEARTBEAT`
  - `ODOMETRY` (or `VISION_POSITION_ESTIMATE` + `VISION_SPEED_ESTIMATE`)
  - `STATUSTEXT`
  - `NAMED_VALUE_FLOAT`
  - `TIMESYNC` / `SYSTEM_TIME`
- **Strictly Forbidden (unit-tested to fail closed):** `COMMAND_LONG`, `COMMAND_INT`, `SET_MODE`, `PARAM_SET`, `MISSION_*`, `RC_CHANNELS_OVERRIDE`, etc.
- **Fail-Safe Behavior:** On camera stall, low confidence, invalid height, FC telemetry loss, process hang, undervoltage, or thermal throttle -> **immediately stop sending VO packets** (never send stale/NaN/garbage data), emit `STATUSTEXT` alert, keep Pi supervisor alive.

### 2.4 Visual Odometry Pipeline
- Shi-Tomasi corners (`150–300` feature cap, optional center ROI) + pyramidal Lucas-Kanade with strict forward-backward reprojection check.
- Geometric outlier rejection via RANSAC affine-partial / homography.
- Exact **frame-to-frame rotation de-rotation** using integrated FC gyro rates / `ATTITUDE` delta so roll/pitch tilt does not leak into ground displacement.
- Metric delta $\Delta \mathbf{p} = \Delta \mathbf{u}_{\text{derot}} \cdot H / f_{\text{px}}$ rotated to North-East using FC yaw $\psi$.
- Keyframe-anchored integration to prevent quantization creep during hover; **hover near-zero flow outputs `[0.0, 0.0] m/s` with valid confidence** (never treated as invalid).
- Composite confidence $\in [0, 1]$ from inlier count/ratio, residual error, angular rate margin, and height validity.

### 2.5 ArduPilot ExternalNav, Frame Alignment & FC Logging
- **Firmware-Exact Verification:** Before V4/V5 finalization, verify exact MAVLink message fields/frames, `VISO_*` / `EK3_SRC*` parameter semantics, and `.bin` log struct names directly against the official ArduPilot documentation for the confirmed firmware version AND a real SITL `.bin` file.
- **Two EKF Source Sets & Controller Placeholders:**
  - `EK3_SRC1_*`: GPS (`POSXY=3`, `VELXY=3`, `POSZ=1` Baro, `VELZ=0`, `YAW=1` Compass)
  - `EK3_SRC2_*`: ExternalNav (`POSXY` per A/B choice, `VELXY=6`, `POSZ=1` Baro, `VELZ=0`, `YAW=1` Compass)
  - `RCx_OPTION`: marked `TODO_CONTROLLER` (channel, switch PWM positions, and protocol not guessed).
- **Frame Alignment Study (Options A vs B in SITL):**
  - **Option A (Velocity-Only ExternalNav):** Send velocity cleanly (`EK3_SRC2_POSXY=0`, `EK3_SRC2_VELXY=6`, or `VISION_SPEED_ESTIMATE` / `ODOMETRY` with pos invalid). Zero origin step on switch; evaluate hover drift in SITL.
  - **Option B (Position + Velocity with Raw-GPS Anchor):** Anchor raw VO origin to `GPS_RAW_INT` relative to `GPS_GLOBAL_ORIGIN` (never EKF output, avoiding closed-loop drift amplification), freezing the anchor at switch-over (or pre-staging continuously while on Set 1 so switch detection isn't strictly required).
  - Compare transient smoothness, position hold error, and switch robustness in SITL and select/recommend the winner with data.
- **Time Synchronization:** Capture timestamps from `libcamera` `SensorTimestamp` (`CLOCK_MONOTONIC`) aligned to FC time via `TIMESYNC` / `SYSTEM_TIME` offset estimator; measure fixed pipeline latency on Pi 4 and document exact `VISO_DELAY_MS`.
- **Single Source of Truth Logging (FC `.bin`):**
  - Diagnostics streamed via `NAMED_VALUE_FLOAT` (`<= 10` char names, ~10–20 Hz total round-robin): `VPS_FEAT`, `VPS_INLR`, `VPS_CONF`, `VPS_H_M`, `VPS_VN`, `VPS_VE`, `VPS_RAW_N`, `VPS_RAW_E`, `VPS_LATMS`, `VPS_TEMP`, `VPS_LOAD`, `VPS_HLTH`, `VPS_SEQ`.
  - Readiness & faults sent via `STATUSTEXT` (verify in SITL `.bin` whether FC logs companion `STATUSTEXT` into `MSG`).

---

## 3. Milestones & Approval Gates

Coding will pause after **each** milestone for review, plots, benchmarks, and explicit user approval before advancing.

| Milestone | Scope & Key Deliverables | Verification Gate |
|---|---|---|
| **V1** | Clean repo skeleton (`vps/` minimal layout, preserving legacy reference separately if needed), typed config schema, single outbound MAVLink chokepoint + strict whitelist unit tests, Pi 4 live hardware benchmark script (YUV420 `libcamera`, Shi-Tomasi + LK latency, `vcgencmd get_throttled`, core pinning) | Whitelist tests pass; real Pi 4 benchmark report sets measured CPU/latency/FPS budget |
| **V2** | Multi-process `capture` worker (`Picamera2` low-res Y-plane + `shared_memory` ring/slot), `CLOCK_MONOTONIC` timestamps, calibration loader & intrinsics scaling tool, infinity-focus/FOV check | Measured capture jitter & zero RGB copy verified on Pi 4 |
| **V3** | Core VO engine (Shi-Tomasi + pyr-LK FB check + RANSAC + FC gyro/attitude de-rotation + keyframing + flat-hover zero-vel + confidence) + deterministic offline replay test harness | Replay accuracy, hover stability (`0 m/s`), zero NaNs verified by `pytest` |
| **V4** | MAVLink 2 worker (`ODOMETRY`/`VISION_*`, `TIMESYNC` offset + latency estimator, FC height reader) + ArduPilot SITL runner with synthetic aerial image camera; implement & benchmark **Option A vs Option B** + source-set switching | SITL flight smoothly switches GPS <-> VPS; data-driven Option A vs B report + recommendation |
| **V5** | Health gate, `"VPS READY"` indicator (`NAMED_VALUE_FLOAT` + `STATUSTEXT`), round-robin telemetry scheduler, commented `.param` file (`TODO_CONTROLLER` placeholders), ArduPilot vision-timeout behavior verification & docs | Health gate + timeout recovery tested in SITL; unit tests verify stop-on-fault |
| **V6** | `.bin` post-flight analyzer (`pymavlink.DFReader`: VPS vs GPS vs EKF path, error/min, height trace, exact switch timestamp, confidence correlation plots) + automated `.bin` field-completeness test | Analyzer passes on SITL `.bin`; completeness test fails if any expected field missing |
| **V7** | Complete real-drone documentation: Pi 4 `/boot/firmware/config.txt` & UART setup, ArduPilot `SERIALx_*` setup, Test Ladder Step 2 (Bench props OFF) checklist, Step 3 (Walking test) & Step 4–5 Flight Cards with pass/abort criteria, README with honest limitations | End-to-end bench checklist & flight cards reviewed and ready for field use |

---

## 4. Test Ladder (Executed Sequentially)

1. **SITL Simulation:** Synthetic nadir camera over high-res aerial orthophoto + synthetic IMU/baro/GPS driving ArduPilot SITL (`Option A` vs `Option B`, source switch, `.bin` verification).
2. **Bench Test (Props OFF, Real FC + Pi 4):** Hand-move drone cleanly; verify MAVLink packets arrive at FC, `NAMED_VALUE_FLOAT`/`STATUSTEXT` show on GCS, `.bin` logs everything, switch flip & camera-cover fail-safe behave cleanly.
3. **Outdoor Walking / Handheld Test:** Walk a closed loop outdoors with GPS lock + props OFF; extract `.bin` and compare VPS path vs GPS ground truth before first hover.
4. **Flight 1 (3–5 m Hover, Aurangabad Open Field):** Safety pilot takes off & stabilizes on GPS -> flip to VPS when `"VPS READY"` -> hold few seconds -> flip back to GPS -> repeat.
5. **Flight 2+ (Straight Legs & Higher Altitudes):** Short straight trajectories on VPS at `5–10 m`, then step up to `30 m` and `60 m` (each with dedicated Flight Card pass/abort rules).

---

## 5. Clarifying Questions (Awaiting Answers Before Coding V1)

Please answer these **5 questions** so the architecture, `.param` file, UART setup, and SITL firmware match your exact hardware:

1. **Flight Controller Model & ArduPilot Firmware Version:** Which exact FC board (e.g., Cube Orange+, Pixhawk 6C/4, Matek H743, etc.) and exact ArduPilot Copter version (`4.4.x`, `4.5.x`, `4.6.x`, etc.) are installed on the drone?
2. **Telemetry Connection to Pi 4 (UART vs USB-Serial):** Which physical port connects Pi 4 to FC right now (`UART0`/`PL011` GPIO 14/15 -> `TELEM2` on FC, or USB cable -> `/dev/ttyACM0`, or USB-TTL adapter -> `/dev/ttyUSB0`), and which FC `SERIALx` port is it wired to?
3. **Downward Rangefinder Fitted?** Is there a downward rangefinder/lidar on the drone today, or should height come strictly from FC baro+IMU (`LOCAL_POSITION_NED` / `GLOBAL_POSITION_INT`)?
4. **Compass Reliability:** Is the onboard compass calibrated and trustworthy in flight (minimal motor/power interference), or are there yaw glitches during hover/climb?
5. **Existing Codebase vs Clean Start:** Should we build the new minimal system cleanly in this repo (e.g., archiving the old complex `vps/` modules to `archive/` and keeping only verified hardware calibration like `imx296_calibrated.yaml`), or keep specific pieces?
