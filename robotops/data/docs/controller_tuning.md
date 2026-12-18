# Joint Controller Tuning

## Control architecture
The gait controller generates joint trajectories at 500 Hz. Each SA-40 drive runs a PD position loop (Kp, Kd) on top of a 2 kHz current loop. Feed-forward torque from the whole-body controller is added to the PD output.

## Symptoms of incorrect gains
- Kp too high: high-frequency oscillation (10-40 Hz) in position and current, audible buzzing, RMS current and temperature higher than the sibling joint even though tracking error is small on average but noisy.
- Kd too high: noisy current that amplifies encoder quantization noise; motor heats with little motion.
- Kp too low: tracking error grows with walking speed; the joint lags its commanded position, especially in stance; current stays normal or low.
- Gains swapped between joints or a wrong unit (Nm/deg instead of Nm/rad) cause either violent oscillation or a very soft joint immediately after startup.

## Verifying gains
1. Compare `config/joint_gains.yaml` against the defaults (Kp = 120 Nm/rad, Kd = 4.0 Nm·s/rad).
2. Check the deployment log for recent gain changes (`gains_updated` events).
3. Run a step-response test on the test stand: overshoot below 10%, settling under 80 ms.
4. Inspect current for oscillation: a standard deviation of current much larger than its sibling joint while tracking error is similar is a sign of excessive gains.

## Current limits
The drive software current limit `i_limit_a` defaults to 28 A. Raising it hides tracking problems at the cost of heating, and is not allowed without engineering approval. Lowering it below 18 A causes saturation in stance and large tracking errors.

## Error codes from the controller
- E-CTL-610: joint tracking error exceeded the abort limit (0.15 rad); step aborted.
- E-CTL-611: joint velocity limit exceeded.
- E-CTL-620: gait controller halted (any safety stop), robot enters controlled sit.
