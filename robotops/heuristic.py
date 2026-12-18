"""Offline, rule-based diagnoser.

Not an LLM: a hand-written signature matcher over the anomaly list. It is used
(1) when no Claude credentials are available, so the platform still works, and
(2) as a baseline the agent's reports can be compared against.
"""

from __future__ import annotations

from collections import Counter

from .anomaly import Anomaly, detect_anomalies, overall_status
from .rag import DocIndex
from .schemas import Cause, Check, DiagnosticReport, Evidence
from .telemetry import TelemetryLog


def _ev(a: Anomaly) -> Evidence:
    where = f"{a.component}.{a.signal}" if a.signal else a.component
    return Evidence(observation=a.description, source=f"telemetry:{where} t={a.t_start:.1f}s ({a.id})")


def _codes(anoms: list[Anomaly]) -> set[str]:
    return {a.description.split("] ", 1)[1].split()[0] for a in anoms if a.kind == "event" and "] E-" in a.description}


def diagnose_offline(log: TelemetryLog, index: DocIndex | None = None) -> DiagnosticReport:
    index = index or DocIndex.from_dir()
    anoms = detect_anomalies(log)
    status = overall_status(anoms)
    codes = _codes(anoms)
    sig = lambda kind=None, signal=None: [  # noqa: E731
        a for a in anoms if (kind is None or a.kind == kind) and (signal is None or a.signal == signal)
    ]

    if not [a for a in anoms if a.severity != "info"]:
        return DiagnosticReport(
            status="ok", detected_issue="No fault detected.", affected_components=[], confidence="medium",
            summary="All monitored signals stayed within configured limits and no warning or error events were logged.",
            evidence=[_ev(a) for a in anoms[:3]], potential_causes=[], recommended_checks=[],
            next_step="No action required; archive the log as a nominal baseline.", references=[],
        )

    # ---------------------------------------------------------- signatures
    query: str
    if "E-PWR-410" in codes or any(a.signal == "bus_voltage_v" and a.severity == "critical" for a in anoms):
        comp, issue, query = "battery", "Battery brownout: bus voltage fell below drive undervoltage lockout.", \
            "brownout bus voltage undervoltage lockout causes checks"
        causes = [
            Cause(cause="Low state of charge / high pack internal resistance", likelihood="high",
                  rationale="Voltage sag grows with pack current and crosses 40 V at a load peak."),
            Cause(cause="Loose or corroded main power connector or PDB bus bar", likelihood="medium",
                  rationale="Adds series resistance that produces the same sag signature."),
            Cause(cause="Excessive simultaneous current demand from the gait", likelihood="low",
                  rationale="Peaks align with heel strike on all joints."),
        ]
        checks = ["Measure pack open-circuit voltage and compare with BMS SOC",
                  "Inspect and torque the main connector and PDB bus bar",
                  "Read BMS cell-group voltages for a weak group",
                  "Repeat the test with a fully charged, known-good pack"]
    elif any(a.signal == "gyro_bias_dps" for a in anoms) or "E-BAL-501" in codes:
        comp, issue, query = "imu", "IMU gyro bias drift corrupting the pitch estimate, leading to a fall.", \
            "IMU drift gyro bias pitch balance controller"
        causes = [
            Cause(cause="IMU calibration invalid (temperature change since calibration)", likelihood="high",
                  rationale="Gyro bias grows steadily through the run."),
            Cause(cause="Loose IMU mount / degraded vibration isolation", likelihood="medium",
                  rationale="Vibration couples into the gyro and inflates bias."),
            Cause(cause="Degraded gyroscope", likelihood="low", rationale="Only if recalibration does not fix it."),
        ]
        checks = ["Run rb2-diag imu-cal on the calibration stand and compare bias with factory value",
                  "Check IMU mounting screws (0.5 Nm) and isolation pads",
                  "Compare IMU pitch with a digital level during static stand"]
    elif sig("spike", "act_pos_rad") or sig("dropout", "act_pos_rad") or codes & {"E-ENC-310", "E-ENC-311"}:
        hits = sig("spike", "act_pos_rad") + sig("dropout", "act_pos_rad")
        comp = Counter(a.component for a in hits).most_common(1)[0][0] if hits else "unknown"
        issue, query = f"{comp} encoder faults (dropouts and position spikes).", "encoder dropouts spikes CRC E-ENC-310"
        causes = [
            Cause(cause="Loose or damaged encoder connector", likelihood="high",
                  rationale="Intermittent CRC errors and dropouts while temperature and mean current stay normal."),
            Cause(cause="Damaged harness shield picking up PWM noise", likelihood="medium",
                  rationale="Errors correlate with current peaks."),
            Cause(cause="Failing encoder module or magnet misalignment", likelihood="low",
                  rationale="Consider if reseating and shield checks pass."),
        ]
        checks = [f"Reseat the {comp} encoder connector and inspect pins",
                  "Check harness shield continuity (< 1 Ohm)", f"Run rb2-diag encoder {comp}",
                  "Replace encoder module if CRC errors persist"]
    else:
        temp = [a for a in anoms if a.signal == "motor_temp_c" and a.kind in ("threshold", "trend", "asymmetry")]
        cur = [a for a in anoms if a.signal == "current_a"]
        pool = temp or cur or [a for a in anoms if a.severity != "info"]
        comp = Counter(a.component for a in pool).most_common(1)[0][0]
        gains_event = any("gains_updated" in e.msg and comp in e.msg for e in log.events)
        temp_crit = any(a.component == comp and a.severity == "critical" for a in temp)
        if gains_event and not temp_crit:
            issue, query = f"{comp} controller gains too high (chatter, excess current).", \
                "incorrect gains Kp too high oscillation current"
            causes = [
                Cause(cause="Incorrect controller gains after gains_updated", likelihood="high",
                      rationale="Current elevated and noisy versus sibling joint while tracking error stays small."),
                Cause(cause="Mechanical resistance in the joint", likelihood="low",
                      rationale="Would also raise tracking error and heat steadily."),
            ]
            checks = ["Restore default gains (Kp 120, Kd 4.0) from config/joint_gains.yaml",
                      "Run a step-response test on the test stand", "Review deployment log for the gain change"]
        else:
            issue, query = f"{comp} actuator overheating.", "actuator overheating winding temperature causes mechanical resistance joint friction"
            causes = [
                Cause(cause="Mechanical resistance in the joint", likelihood="high" if cur else "medium",
                      rationale="Current elevated versus sibling joint, temperature climbing without plateau."),
                Cause(cause="Excessive actuator load", likelihood="medium", rationale="Raises current and heat."),
                Cause(cause="Incorrect controller gains", likelihood="low", rationale="Check config against defaults."),
            ]
            checks = ["Let the joint cool and back-drive it by hand to feel for friction",
                      "Inspect harness routing at the joint", "Verify joint gains against defaults",
                      "Review drive current limit i_limit_a (default 28 A)"]

    hits = index.search(query, 3)
    return DiagnosticReport(
        status=status,
        detected_issue=issue,
        affected_components=[comp],
        confidence="medium",
        summary=f"Rule-based diagnosis from {len(anoms)} detected anomalies "
        f"({sum(a.severity == 'critical' for a in anoms)} critical). Offline mode: no LLM reasoning applied.",
        evidence=[_ev(a) for a in anoms if a.component in (comp, "controller") or a.severity == "critical"][:6],
        potential_causes=causes,
        ruled_out=[],
        recommended_checks=[
            Check(action=c, rationale="From the service manual troubleshooting section.",
                  priority="immediate" if i == 0 else "before_next_test")
            for i, c in enumerate(checks)
        ],
        next_step=checks[0] + " before repeating the test.",
        references=[c.id for c, _ in hits],
    )
