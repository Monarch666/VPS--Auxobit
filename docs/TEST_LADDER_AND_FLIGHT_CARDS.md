# Test Ladder Checklists & Field Flight Cards (Raspberry Pi 4 + MicroAir 405v2)

> **Safety Rule:** Default startup is `--log-only` (`HEARTBEAT` only). Only pass `--enable-fc-send` after Steps 1–2 verify `ODOMETRY`, `STATUSTEXT`, and health cutoff cleanly. **Remove propellers for Steps 2 and 3.**

---

## Step 1 — SITL Simulation (Pre-Hardware Gate)
- [ ] Run unit + replay + SITL suite: `python -m pytest tests/ -v` (`0` failures).
- [ ] Run Option A vs Option B comparison: `python scripts/compare_options_ab_sitl.py`.
- [ ] Run `.bin` completeness validator on SITL output (`scripts/analyze_fc_bin.py --strict`).
- **Pass Criteria:** Smooth GPS <-> VPS transition, drift `< 5%`, zero NaNs, all required `.bin` messages (`VISO`, `NVF`, `XKF1`, `XKFS`, `GPS`, `BARO`, `ATT`, `RCIN`, `PARM`, `MSG`) present.

---

## Step 2 — Bench Test (Props OFF, Real FC + Pi 4)
**Setup:** Props OFF. Connect Pi 4 to MicroAir 405v2 (`USB /dev/ttyACM0` or `TELEM2 /dev/serial0`), load [ardupilot_vps_4_5_7.param](file:///e:/VPS/config/ardupilot_vps_4_5_7.param) (`RC7_OPTION = 90` on Skydroid H12 Switch A `1100/1900`, `EK3_SRC3_* = VPS`, and **`EK3_SRC_OPTIONS = 0`**).

- [ ] Verify Pi 4 hardware budget once connected:
  ```bash
  python scripts/benchmark_pi4.py --frames 90 --pin-core 1 --out reports/v1_bench_pi4.json
  ```
- [ ] Verify `vcgencmd get_throttled` returns `0x0` and governor is `performance`.
- [ ] Start in monitor/bench mode (`--enable-fc-send` with FC on bench, height override or lifted > 2 m): verify Mission Planner/QGC Inspector receives `NAMED_VALUE_FLOAT` (`VPS_FEAT`, `VPS_CONF`, `VPS_HLTH`, etc.) and `STATUSTEXT`.
- [ ] Wave textured card under downward IMX296: confirm `VPS_VN` / `VPS_VE` sign matches physical motion direction (`Forward = +VN`, `Right = +VE` when aligned North).
- [ ] **Fail-Safe Cutoff Test:** Cover lens completely -> confirm `"VPS UNHEALTHY ... - SWITCH GPS"` `STATUSTEXT` appears immediately, `VPS_HLTH` drops to `0.0`, and `ODOMETRY` stops streaming.
- [ ] **Switch Test:** Toggle H12 Switch A (Channel 7: `1100` <-> `1900`) -> confirm `.bin` `XKFS.SS` flips `0 <-> 2` (`Set 1 GPS <-> Set 3 VPS`).
- [ ] Download `.bin` and run `python scripts/analyze_fc_bin.py <bench.bin> --strict`.

---

## Step 3 — Outdoor Walking / Handheld Test (Props OFF)
**Setup:** Drone powered outdoors in open field with healthy GPS fix (`>= 8` sats, `HDop <= 1.5`). Carry drone overhead (`> 2.2 m` above ground, clear nadir view).
- [ ] Wait until GCS Inspector shows `"VPS: READY FOR SWITCH"` (`VPS_HLTH = 1.0`).
- [ ] Walk a `30–50 m` closed square loop at steady brisk pace; return to start point.
- [ ] Extract FC `.bin` and run `python scripts/analyze_fc_bin.py <walk.bin> --rc-ch <CH> --strict`.
- **Pass Criteria:** Completeness `PASS`, `VPS Raw` vs `GPS` path aligns cleanly in heading (`< 10°`), path/loop drift `< 5%`.
- **Abort Condition:** Any wrong axis sign, `throttled != 0x0`, or scale off by `> 10%` -> re-check camera mount yaw / intrinsics before any flight.

---

## Step 4 — Flight Card 1: Hover Check (`3–5 m` AGL, Aurangabad Open Field)
- **Pilot Role:** Safety pilot in **`LOITER`** or **`ALT_HOLD`** with `RCx_OPTION = 90` switch accessible on finger.
- **Pre-Switch Checks:**
  1. Arm & take off cleanly in **Set 1 (GPS)**. Climb to **`3–5 m` AGL** and establish steady hover.
  2. Confirm GCS / OSD shows **`"VPS: READY FOR SWITCH"`** (`VPS_HLTH = 1.0`, `VPS_CONF >= 0.6`).
- **Test Action:**
  1. Flip aux switch **GPS -> VPS (Set 2)**. Hold hover for **5–10 seconds**.
  2. Flip aux switch **VPS -> GPS (Set 1)**. Land normally.
- **Pass Criteria:** No violent pitch/roll lunge (`> 10°`) on switch; drone holds spot cleanly (`< 1.5 m` drift over 10 s); smooth handback to GPS; `.bin` passes `analyze_fc_bin.py --strict`.
- **Immediate Abort Conditions (Flip Back to Set 1 GPS + Take Manual Control):**
  - Any drift > `2 m/s` or unexpected acceleration when switching to VPS
  - `"VPS UNHEALTHY ... - SWITCH GPS"` warning on GCS
  - Strong crosswind / twilight darkening / `throttled != 0x0`

---

## Step 5 — Flight Card 2+: Straight Legs (`5–10 m`, then `30 m`, `60 m` AGL)
1. **Leg 2a (`5–10 m` AGL):** Hover on GPS -> switch to VPS -> fly `30 m` straight out and return -> switch back to GPS before landing. Target `< 5%` (`< 3 m` over `60 m`).
2. **Leg 2b (`30 m` AGL):** Repeat hover + `50–100 m` straight leg + yaw turn on VPS. Verify `.bin` `XKFS.SS`, `VISO`, `NVF` (`VPS_H_M ~ 30 m`), drift `< 5%`.
3. **Leg 2c (`60 m` AGL):** Repeat over open textured terrain; monitor `VPS_FEAT` / `VPS_INRAT` (verify sufficient contrast at 60 m, `> 40` features, `confidence >= 0.55`).
- **Abort Conditions:** Same as Flight 1 plus excessive height mismatch if flying away from flat ground over slopes/valleys.

