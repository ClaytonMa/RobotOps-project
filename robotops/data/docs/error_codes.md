# RB-2 Controller Error Codes

## Thermal (E-THERM)
- E-THERM-201 — Actuator winding temperature above 70 degC (warning). See Actuator Thermal Management.
- E-THERM-202 — Actuator winding above 85 degC; drive derated to 50% current.
- E-THERM-203 — Actuator winding above 95 degC; drive disabled, gait halted.

## Encoder (E-ENC)
- E-ENC-310 — Encoder frame CRC errors above 1% over 1 s.
- E-ENC-311 — Encoder timeout; no valid frame for 20 ms.

## Power (E-PWR)
- E-PWR-401 — Bus voltage below 44 V.
- E-PWR-410 — Drive undervoltage lockout (bus below 40 V); drive reset.

## Balance (E-BAL)
- E-BAL-501 — Orientation estimate inconsistent with the foot contact model (possible IMU drift).
- E-BAL-502 — Fall detected (pitch or roll over the limit).

## Controller (E-CTL)
- E-CTL-610 — Joint tracking error above the 0.15 rad abort limit; step aborted.
- E-CTL-611 — Joint velocity limit exceeded.
- E-CTL-620 — Gait controller halted; robot enters controlled sit.

## Using error codes
Error codes indicate where a protection tripped, not necessarily the root cause. For example, E-CTL-610 on a joint can be caused by overheating and derating (E-THERM-202 shortly before), by encoder spikes (E-ENC-310 nearby) or by a brownout (E-PWR-410 at the same timestamp on several joints). Always look at the events in the seconds before the first error.
