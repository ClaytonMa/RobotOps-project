# Power System and Brownouts

## Architecture
A BP-48 lithium-ion pack (13S, 48 V nominal, 54.6 V full) feeds the power distribution board (PDB), which supplies the six actuator drives directly and the compute module through a 12 V DC-DC converter. Telemetry component: `battery` with `bus_voltage_v`, `pack_current_a`, `battery_temp_c`, `soc_pct`.

## Voltage limits
- Normal bus voltage while walking: 46-53 V depending on state of charge.
- Low-voltage warning: 44 V (E-PWR-401).
- Brownout: below 40 V the actuator drives' undervoltage lockout trips and the drives reset (E-PWR-410). The compute module may also reset if voltage drops under 38 V.
- Pack current above 60 A sustained is a warning; above 90 A the PDB fuse may open.

## Brownout signatures
- Simultaneous sharp voltage dips correlated with current peaks in several joints (typically heel-strike or recovery steps).
- All actuators lose torque at the same timestamp, tracking error jumps on every joint simultaneously, followed by the robot falling or the gait controller halting.
- Distinguish from a single-actuator fault: in a brownout, all joints are affected at the same moment.

## Common causes
1. Low state of charge: internal resistance rises sharply below 20% SOC.
2. Aged pack or a failing cell group: high internal resistance, large voltage sag under load even when charged.
3. Loose or corroded main power connector (XT90) or PDB bus bar: voltage sag with heat at the connector.
4. Excessive simultaneous current demand from aggressive gaits.

## Recommended checks
1. Measure the pack's open-circuit voltage and compare with SOC reported by the BMS.
2. Inspect and torque the main connector and PDB bus bar screws; look for discoloration.
3. Read cell group voltages from the BMS log; a group more than 50 mV below the others indicates a weak cell.
4. Repeat the test with a fully charged, known-good pack.
