# SA-40 Leg Actuator Specification

## Overview
The RB-2 Strider uses six SA-40 series-elastic actuators: hip pitch, knee and ankle pitch on each leg. Each SA-40 combines a frameless brushless DC motor, a 50:1 harmonic drive, a torsion spring for series elasticity, a 19-bit absolute output encoder and an NTC thermistor bonded to the stator windings. Joint names in telemetry: left_hip, left_knee, left_ankle, right_hip, right_knee, right_ankle.

## Electrical ratings
- Nominal bus voltage: 48 V (operating range 40-54 V).
- Rated continuous phase current: 12 A.
- Peak current: 30 A for at most 2 s. The drive enforces a software current limit (`i_limit_a`, default 28 A).
- Sustained current above 18 A means the actuator is working well above its rated load and will heat quickly.
- Torque constant: 0.11 Nm/A at the motor, about 5.0 Nm/A at the joint output after the gearbox.

## Thermal limits
- Winding temperature (`motor_temp_c`) warning threshold: 70 degC. Controller logs E-THERM-201.
- Winding temperature critical threshold: 85 degC. The drive derates current to 50% and logs E-THERM-202.
- Hard shutdown: 95 degC. Drive disables, the gait controller halts and the robot performs a controlled sit (E-THERM-203).
- Typical steady-state winding temperature while walking on flat ground at 0.6 m/s: 40-55 degC at 25 degC ambient.
- Thermal time constant of the winding: approximately 90 s. A temperature rise faster than 0.5 degC/s while walking is abnormal.

## Position tracking
- Joint tracking error (`tracking_err_rad` = |commanded position - measured position|) during nominal walking: below 0.02 rad.
- Tracking error warning threshold: 0.05 rad. Critical: 0.15 rad (gait controller aborts the step, E-CTL-610).
- Rising tracking error together with rising current indicates that the joint needs more torque than expected to follow the trajectory: suspect load, friction or mechanical resistance.
- Rising tracking error with normal or low current suggests saturation, encoder problems or under-tuned controller gains.

## Default controller gains
- Position loop: Kp = 120 Nm/rad, Kd = 4.0 Nm·s/rad (per joint, at the output).
- Current loop bandwidth: 2 kHz.
- Gains are stored in `config/joint_gains.yaml`; deviation of more than 30% from defaults must be validated on the test stand before walking tests.

## Telemetry fields
- `motor_temp_c`: winding temperature (degC).
- `current_a`: RMS phase current (A).
- `cmd_pos_rad`, `act_pos_rad`: commanded and measured joint position (rad).
- `velocity_rad_s`: measured joint velocity.
- `tracking_err_rad`: derived by RobotOps from the two position fields.
