"""Simulated RB-2 Strider walking-test logs with injected faults.

Physically motivated (not just random numbers): a gait trajectory drives each
joint, current follows load + friction, winding temperature follows a
first-order thermal model (I²R heating, 90 s time constant), the battery bus
sags with pack current, and the controller emits the same protection events
the real firmware would. Each scenario has a known ground-truth root cause,
which makes the logs usable as an evaluation set for the agent.

    python -m robotops simulate            # writes every scenario to ./samples
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

JOINTS = ["left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle"]
AMP = {"hip": 0.40, "knee": 0.55, "ankle": 0.25}
OFFSET = {"hip": 0.0, "knee": 0.45, "ankle": 0.0}

SCENARIOS = {
    "actuator_overheat": {
        "title": "Left knee actuator overheating",
        "truth": "Rising mechanical resistance in the left knee joint drives current up, the winding overheats, "
        "the drive derates at 85 degC and the knee can no longer track its trajectory, so the gait halts.",
        "component": "left_knee",
    },
    "encoder_fault": {
        "title": "Right ankle encoder dropouts",
        "truth": "Intermittent encoder CRC errors on the right ankle cause position dropouts and spikes; the PD loop "
        "reacts with current spikes and the gait controller aborts steps. Mechanics and temperature are normal.",
        "component": "right_ankle",
    },
    "power_brownout": {
        "title": "Battery brownout under load",
        "truth": "Low state of charge and high pack resistance make the bus voltage sag at heel strike; it drops below "
        "the 40 V drive undervoltage lockout and all actuators reset simultaneously, so the robot falls.",
        "component": "battery",
    },
    "imu_drift": {
        "title": "IMU gyro bias drift causing a fall",
        "truth": "The IMU gyro bias grows during the run, the estimated torso pitch drifts, and the balance controller "
        "leans the robot to correct a tilt that does not exist until it falls. Actuators are healthy.",
        "component": "imu",
    },
    "gain_misconfig": {
        "title": "Left hip controller gains too high",
        "truth": "A gain update set the left hip Kp far above default; the joint chatters, RMS current and temperature "
        "are well above the right hip even though average tracking error stays small.",
        "component": "left_hip",
    },
    "nominal": {
        "title": "Nominal walking test",
        "truth": "No fault. All signals within limits.",
        "component": None,
    },
}


def _kind(joint: str) -> str:
    return joint.split("_")[1]


def simulate(scenario: str, duration: float = 60.0, hz: float = 20.0, seed: int = 7) -> list[dict]:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Choose from: {', '.join(SCENARIOS)}")
    rng = random.Random(f"{scenario}-{seed}")
    dt = 1.0 / hz
    amb = 25.0
    temp = {j: 34.0 + rng.uniform(-1, 1) for j in JOINTS}
    soc = 18.0 if scenario == "power_brownout" else 82.0
    pack_r = 0.06 if scenario == "power_brownout" else 0.045
    batt_temp = 28.0
    bias = 0.05
    pitch_drift = 0.0
    halted_at: float | None = None
    derated = False
    fired: set[str] = set()
    recs: list[dict] = [
        {
            "meta": {
                "robot": "RB-2 Strider",
                "serial": "RB2-0042",
                "test": "flat-ground walking, 0.6 m/s, no payload",
                "scenario_title": SCENARIOS[scenario]["title"],
                "sample_rate_hz": hz,
            }
        },
        {"t": 0.0, "src": "controller", "level": "INFO", "msg": "Walking test started: flat ground, 0.6 m/s"},
    ]
    if scenario == "gain_misconfig":
        recs.append(
            {"t": 0.0, "src": "controller", "level": "INFO",
             "msg": "gains_updated left_hip Kp=310 Kd=9.5 (from config/joint_gains.yaml)"}
        )

    def event(t, level, code, msg, src="controller", once_key=None):
        key = once_key or code
        if key in fired:
            return
        fired.add(key)
        recs.append({"t": round(t, 3), "src": src, "level": level, "code": code, "msg": msg})

    n = int(duration * hz)
    for k in range(n + 1):
        if k > n:  # n shrinks once the gait controller halts
            break
        t = round(k * dt, 3)
        frac = t / duration
        walking = halted_at is None
        phase = 2 * math.pi * 1.0 * t
        joint_currents = []
        brownout_now = False

        # ---- battery (computed first from previous currents; refined below)
        rows = []
        for j in JOINTS:
            side_phase = 0.0 if j.startswith("left") else math.pi
            kind = _kind(j)
            ph = phase + side_phase
            if walking:
                cmd = OFFSET[kind] + AMP[kind] * math.sin(ph)
                vel = AMP[kind] * 2 * math.pi * math.cos(ph)
            else:
                cmd = OFFSET[kind] + (0.9 if kind == "knee" else 0.2)  # controlled sit pose
                vel = 0.0
            stance = max(0.0, math.sin(ph))  # loaded half of the gait cycle
            current = (3.2 + 4.0 * stance + 0.6 * abs(vel)) if walking else 1.5
            track_noise = 0.004
            lag = 0.0025
            friction = 1.0

            if scenario == "actuator_overheat" and j == "left_knee" and walking:
                friction = 1.0 + 2.7 * frac ** 1.15
                current *= friction
                lag *= 1.0 + 0.8 * frac
                if derated:
                    current = min(current, 0.5 * 28)
                    lag = 0.03 + 0.12 * min(1.0, (t - derate_t) / 5.0)
            if scenario == "gain_misconfig" and j == "left_hip" and walking:
                current += rng.gauss(0, 3.5) + 3.0 * math.sin(2 * math.pi * 9.3 * t)
                current = abs(current) + 3.5
                track_noise = 0.018
            if scenario == "imu_drift" and kind == "ankle" and walking:
                current += 0.55 * pitch_drift  # balance controller pushing against perceived tilt
            if scenario == "encoder_fault" and j == "right_ankle" and walking and t > 18:
                pass  # handled below (needs act value)

            act = cmd - lag * vel + rng.gauss(0, track_noise)
            current = max(0.0, current + rng.gauss(0, 0.35))

            rec = {"t": t, "src": j}
            include_act = True
            if scenario == "encoder_fault" and j == "right_ankle" and walking and t > 18:
                p = 0.02 + 0.10 * (t - 18) / (duration - 18)
                r = rng.random()
                if r < p * 0.6:
                    include_act = False
                    event(t, "WARN", "E-ENC-310", "right_ankle encoder CRC error rate 3.2% over 1 s",
                          src="right_ankle", once_key=f"enc-{int(t // 8)}")
                elif r < p:
                    act += rng.choice([-1, 1]) * rng.uniform(0.5, 0.9)
                    current = min(28.0, current + rng.uniform(8, 14))
            rows.append((j, rec, cmd, act, vel, current, include_act))
            joint_currents.append(current)

        pack_current = 0.85 * sum(joint_currents) + 9.0 + rng.gauss(0, 1.0)
        ocv = 46.0 + 0.08 * soc
        if scenario == "power_brownout" and walking:
            pack_r = 0.06 + 0.06 * frac
            # heel-strike demand peaks
            if math.sin(phase) > 0.97:
                pack_current += 15 + 25 * frac
        bus_v = ocv - pack_r * pack_current + rng.gauss(0, 0.08)
        soc -= pack_current * dt / 3600 / 20 * 100  # 20 Ah pack
        batt_temp += (0.0006 * pack_current ** 2 * pack_r - (batt_temp - amb) * 0.01) * dt

        if scenario == "power_brownout" and walking:
            if bus_v < 44.0:
                event(t, "WARN", "E-PWR-401", f"Bus voltage low: {bus_v:.1f} V", src="battery")
            if bus_v < 40.0:
                brownout_now = True
                event(t, "ERROR", "E-PWR-410", f"Drive undervoltage lockout on all joints (bus {bus_v:.1f} V)",
                      src="battery")

        # ---- write joint rows
        for j, rec, cmd, act, vel, current, include_act in rows:
            if brownout_now:
                act = cmd + rng.choice([-1, 1]) * rng.uniform(0.15, 0.35)
                current = 0.0
            # thermal model: I^2 R heating, first-order cooling, 90 s time constant
            target = amb + 0.62 * current ** 2
            temp[j] += (target - temp[j]) / 90.0 * dt
            rec.update(
                motor_temp_c=round(temp[j] + rng.gauss(0, 0.15), 2),
                current_a=round(current, 3),
                cmd_pos_rad=round(cmd, 4),
                velocity_rad_s=round(vel, 4),
            )
            if include_act:
                rec["act_pos_rad"] = round(act, 4)
            recs.append(rec)

        # ---- IMU
        if scenario == "imu_drift" and walking and t > 8:
            bias = 0.05 + 1.9 * ((t - 8) / (duration - 8)) ** 1.2
            pitch_drift += bias * dt * 0.45
        pitch = 2.5 * math.sin(phase * 2) + pitch_drift + rng.gauss(0, 0.3)
        if brownout_now or (halted_at is not None and scenario == "power_brownout"):
            pitch += 30.0
        recs.append(
            {"t": t, "src": "imu", "pitch_deg": round(pitch, 3), "roll_deg": round(1.5 * math.sin(phase) + rng.gauss(0, 0.2), 3),
             "gyro_bias_dps": round(bias + rng.gauss(0, 0.01), 4)}
        )
        recs.append(
            {"t": t, "src": "battery", "bus_voltage_v": round(bus_v, 3), "pack_current_a": round(pack_current, 2),
             "battery_temp_c": round(batt_temp, 2), "soc_pct": round(soc, 2)}
        )

        # ---- scenario events / halts
        if not walking:
            continue
        if scenario == "actuator_overheat":
            lk = temp["left_knee"]
            if lk > 70:
                event(t, "WARN", "E-THERM-201", f"left_knee winding temperature {lk:.1f} degC", src="left_knee")
            if lk > 85 and not derated:
                derated, derate_t = True, t
                event(t, "ERROR", "E-THERM-202", f"left_knee winding {lk:.1f} degC, drive derated to 50%",
                      src="left_knee")
            if derated and abs(rows[1][2] - rows[1][3]) > 0.15:
                event(t, "ERROR", "E-CTL-610", "left_knee tracking error above abort limit, step aborted",
                      src="left_knee")
                event(t + 0.1, "FATAL", "E-CTL-620", "Gait controller halted, entering controlled sit")
                halted_at = t
        elif scenario == "encoder_fault":
            ra = rows[5]
            if t > 45 and abs(ra[2] - ra[3]) > 0.5:
                event(t, "ERROR", "E-CTL-610", "right_ankle tracking error above abort limit, step aborted",
                      src="right_ankle")
                event(t + 0.1, "FATAL", "E-CTL-620", "Gait controller halted, entering controlled sit")
                halted_at = t
        elif scenario == "power_brownout" and brownout_now:
            event(t + 0.05, "ERROR", "E-BAL-502", "Fall detected (pitch 31 deg)", src="imu")
            event(t + 0.1, "FATAL", "E-CTL-620", "Gait controller halted, entering controlled sit")
            halted_at = t
        elif scenario == "imu_drift":
            if pitch_drift > 7:
                event(t, "WARN", "E-BAL-501", "Orientation estimate inconsistent with foot contact model", src="imu")
            if abs(pitch) > 25 or pitch_drift > 16:
                event(t, "ERROR", "E-BAL-502", f"Fall detected (estimated pitch {max(pitch, pitch_drift):.1f} deg)", src="imu")
                event(t + 0.1, "FATAL", "E-CTL-620", "Gait controller halted, entering controlled sit")
                halted_at = t

        if halted_at is not None:
            duration = min(duration, halted_at + 3.0)
            n = int(duration * hz)

    recs.append({"t": round(min(duration, n * dt), 3), "src": "controller", "level": "INFO", "msg": "Log closed"})
    return recs


def write_jsonl(recs: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def write_all(out_dir: str | Path = "samples") -> list[Path]:
    out = Path(out_dir)
    paths = []
    for name in SCENARIOS:
        p = out / f"{name}.jsonl"
        write_jsonl(simulate(name), p)
        paths.append(p)
    (out / "ground_truth.json").write_text(json.dumps(SCENARIOS, indent=2), encoding="utf-8")
    return paths
