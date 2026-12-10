# Minimal Visual Odometry System (VPS) — Raspberry Pi 4 + ArduPilot 4.5.7

A deliberately minimal downward monocular Visual Odometry companion system for **MicroAir 405v2 (ArduPilot 4.5.7)** + **Raspberry Pi 4 (64-bit Lite)** + **Sony IMX296** global-shutter camera.

> **Out of Scope by Design:** No vision-based height estimation, no GeoTIFF/satellite map matching, no shadow-mode duplicate recording framework, and no onboard web dashboard. All flight truth, EKF states, switch timing, and Pi diagnostics live inside the FC's own onboard `.bin` DataFlash log.

---

## 1. Key Capabilities & Safety Architecture

- **Low-Res Direct Y-Plane Capture:** Requests `YUV420` (`640×480` / `480×360`) via `Picamera2/libcamera` and reads only the Y luma plane into lock-free `multiprocessing.shared_memory` (pinned Core `0`), avoiding Python RGB conversions.
- **Exact 3D Ray-Ground Visual Odometry:** Shi-Tomasi + bidirectional Pyramidal LK + calibrated undistortion (`cv2.undistortPoints`) projected onto horizontal NED ground at FC altitude (`LOCAL_POSITION_NED` / `GLOBAL_POSITION_INT`), paired with MAD outlier gating and hover zero-velocity clamping.
- **MAVLink 2 Outbound Chokepoint:** Sending to the FC is **OFF by default** (`--log-only` emits ONLY `HEARTBEAT`). Explicit `--enable-fc-send` unlocks ONLY `HEARTBEAT`, `ODOMETRY`/`VISION_*`, `STATUSTEXT`, `NAMED_VALUE_FLOAT`, `TIMESYNC`, and `SYSTEM_TIME`. Commands, mode changes, and `PARAM_SET` are unconditionally blocked.
- **Pi 4 Health Supervisor & Time Sync:** Polls temperature and `vcgencmd get_throttled`, aligns `libcamera` `CLOCK_MONOTONIC` timestamps via `TIMESYNC`/`SYSTEM_TIME`, stops `ODOMETRY` immediately on any fault (emitting `STATUSTEXT`), and reports diagnostics (`<= 10` char `NAMED_VALUE_FLOAT` at ~15 Hz) into FC DataFlash `.bin` logs.

---

## 2. Quick Usage

```bash
# Validate configuration, scaled intrinsics, and chokepoint safety defaults (log-only):
python -m vps --config config/pi4_imx296.yaml --check-config

# Pi 4 live YUV420 hardware & CPU budget benchmark:
python scripts/benchmark_pi4.py --frames 120 --pin-core 1 --out reports/v1_bench_pi4.json

# Run safely (log-only: transmits ONLY HEARTBEAT):
python -m vps --config config/pi4_imx296.yaml

# Bench / monitor diagnostics only (NAMED_VALUE_FLOAT + STATUSTEXT, NO ODOMETRY):
python -m vps --config config/pi4_imx296.yaml --monitor-only

# Enable live ODOMETRY transmission to FC:
python -m vps --config config/pi4_imx296.yaml --enable-fc-send

# Optional debug-only frame dump (OFF by default):
python -m vps --config config/pi4_imx296.yaml --debug-save-frames

# Analyze FC .bin DataFlash log and enforce field completeness:
python scripts/analyze_fc_bin.py path/to/log.bin --out-dir reports/bin_analysis --strict
```

---

## 3. Pi 4 & Flight Controller Setup

1. **USB Link (Active Default):** Pi 4 -> MicroAir 405v2 over `/dev/ttyACM0` (`SERIAL0_PROTOCOL = 2`, `SERIAL0_BAUD = 115`).
2. **Optional GPIO PL011 UART Link (`/dev/serial0` @ `921600`):**
   - In Pi `/boot/firmware/config.txt`: add `enable_uart=1` and `dtoverlay=disable-bt`; disable Linux serial getty in `/boot/firmware/cmdline.txt` (`console=serial0,...` removed).
   - Connect Pi `GPIO 14 (TX)` -> FC `TELEM2 RX`, Pi `GPIO 15 (RX)` -> FC `TELEM2 TX`, `GND` -> `GND` (strictly `3.3 V` logic).
   - On FC (`SERIAL2`): set `SERIAL2_PROTOCOL = 2`, `SERIAL2_BAUD = 921`, and set `mavlink.connection_string: "/dev/serial0"` in [pi4_imx296.yaml](file:///e:/VPS/config/pi4_imx296.yaml).
3. **CPU Governor & Cooling:** Set `scaling_governor` to `performance` and ensure active heatsink/fan cooling + stable `5 V` BEC supply (`vcgencmd get_throttled == 0x0`).
4. **ArduPilot Parameters:** Load [ardupilot_vps_4_5_7.param](file:///e:/VPS/config/ardupilot_vps_4_5_7.param), **explicitly changing `EK3_SRC_OPTIONS` from `1` to `0`** and filling in **`TODO_CONTROLLER`** for your RC switch channel (`RCx_OPTION = 90`).
5. **Checklists & Flight Cards:** Follow Steps 1–5 sequentially in [TEST_LADDER_AND_FLIGHT_CARDS.md](file:///e:/VPS/docs/TEST_LADDER_AND_FLIGHT_CARDS.md).

---

## 4. Honest Limitations & Operating Assumptions

- **Flat Ground Assumption Near Takeoff:** Height $H$ comes solely from FC barometer+IMU (`LOCAL_POSITION_NED.z` / `GLOBAL_POSITION_INT.relative_alt`), NOT from vision or a rangefinder. Over hillsides, buildings, or steep elevation changes relative to the takeoff pad, $\text{GSD} = H / f_{\text{px}}$ incurs proportional metric scale error.
- **Unbounded Open-Loop Drift in Pure VO:** Without GPS or map matching, integrated visual position drifts slowly over long durations (measured `1.32%` endpoint error over a `650.6 m` real closed loop when well-lit/textured, higher in poor conditions). Option B (`raw_gps_anchor`) anchors to `GPS_RAW_INT` prior to switching so hover holds tightly, but drifts once in VPS mode.
- **Minimum & Maximum Height Bounds:** VO output is invalid and suppressed below `2.0 m` (default) and above `80.0 m`.
- **Visual Degradations:** Motion blur, dark shadow/twilight, uniform featureless surfaces (water/flat concrete), and unmodeled mechanical camera shake reduce `VPS_CONF` or halt output.
- **EKF Behavior When Vision Data Stops:** If the Pi stops sending `ODOMETRY` in Set 2 (`VPS` mode), ArduPilot detects a `VISO` timeout after ~1–2 s, ceases external-nav updates, emits EKF warnings, and coasts open-loop on IMU+Baro until the pilot flips the `RCx_OPTION=90` switch back to Set 1 (GPS).
- **Pending Verification on Your Hardware:**
  - Controller placeholders marked `TODO_CONTROLLER` (`rc_protocol`, `rc_ekf_switch_channel`, PWM throws) still need your radio channel choice.
  - Real Raspberry Pi 4 ARM hardware timings (`scripts/benchmark_pi4.py`) remain to be captured once the Pi 4 is plugged in.

