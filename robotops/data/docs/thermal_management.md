# Actuator Thermal Management and Overheating

## Symptoms of actuator overheating
- `motor_temp_c` rising steadily through the run instead of settling at a plateau.
- E-THERM-201 (warning, 70 degC) followed by E-THERM-202 (derate, 85 degC).
- After derating, the joint cannot deliver full torque: tracking error rises, the gait becomes asymmetric and the robot may stumble or stop walking.
- Elevated `current_a` on the hot joint compared with the same joint on the other leg.

## Common causes of overheating
1. Excessive actuator load: payload above the 5 kg limit, walking on inclines or stairs beyond the test plan, or a gait that loads one leg more (limping compensation).
2. Mechanical resistance in the joint: worn or contaminated bearings, harmonic drive damage, cable harness binding near the joint, or debris in the knee housing. The motor needs more current to move the same trajectory, and the extra I²R loss heats the winding.
3. Incorrect controller gains: excessive Kp or Kd make the joint fight small errors and chatter, increasing RMS current without useful work. Look for high-frequency oscillation in current.
4. Blocked cooling: the SA-40 is passively cooled through its aluminium housing; covers, tape or a missing thermal pad between stator and housing reduce heat rejection.
5. High ambient temperature: above 35 degC ambient the continuous rating must be derated by 15%.
6. Faulty thermistor (false overheating): temperature jumps by more than 5 degC between consecutive samples, or reads ambient while the joint is clearly loaded. Real winding temperature changes slowly (90 s time constant).

## Distinguishing load from friction
- Load-driven heating: current is elevated on the stance phase only and tracks payload or terrain; tracking error stays low until derating starts.
- Friction-driven heating: current is elevated in both swing and stance phase, and back-driving the unpowered joint by hand feels notchy or stiff. Tracking error grows gradually as friction increases with temperature.

## Recommended checks
1. Power down, let the joint cool below 40 degC, then back-drive it by hand through its full range: feel for notchiness, grinding or stiff spots.
2. Inspect the knee and hip harness routing for pinching or tension at full flexion.
3. Compare `current_a` on the hot joint with its sibling joint for the same gait phase.
4. Verify `config/joint_gains.yaml` matches the default gains in the actuator specification.
5. Review the drive current limit (`i_limit_a`) and confirm it has not been raised above 28 A.
6. Measure the thermistor resistance at room temperature (10 kOhm ±1% at 25 degC).
7. Re-run a 2-minute walking test on flat ground with no payload and confirm the temperature plateaus below 55 degC.
