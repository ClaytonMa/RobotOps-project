# IMU and Balance Control

## Overview
The torso IM-9 IMU provides orientation (`pitch_deg`, `roll_deg`) through a complementary filter fusing gyroscope and accelerometer data. The balance controller uses torso pitch and roll to shift the center of pressure and adjust foot placement. Telemetry also includes the filter's estimated gyroscope bias (`gyro_bias_dps`).

## Normal values
- Torso pitch while walking: within ±5 deg, oscillating at step frequency.
- Gyro bias estimate: below 0.2 deg/s and stable.
- Pitch above 12 deg triggers balance recovery steps; above 25 deg the fall detector trips (E-BAL-502) and the robot executes a protective fall.

## IMU drift
- Symptom: the gyro bias estimate grows steadily, and the estimated pitch drifts away from the true pitch. The balance controller leans the robot to "correct" a tilt that does not exist, causing it to walk leaning forward or backward and eventually fall.
- Ankle actuators show a sustained torque (current) offset as the controller pushes against the perceived tilt, while knee and hip temperatures stay normal.
- Logged as E-BAL-501 (orientation estimate inconsistent with foot contact model).
- Causes: IMU temperature changes without recalibration, loose IMU mount (vibration), magnetic interference, or a degraded gyroscope.

## Recommended checks
1. Place the robot in the calibration stand and run `rb2-diag imu-cal`; compare bias against the factory value.
2. Check the IMU mounting screws (M2.5, 0.5 Nm) and the vibration isolation pads.
3. Compare IMU pitch with motion-capture or a digital level during a static stand.
4. Review the IMU temperature during the run; recalibrate if it differs from the calibration temperature by more than 15 degC.
