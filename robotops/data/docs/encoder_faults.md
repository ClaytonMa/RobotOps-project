# Joint Encoder Faults

## Encoder hardware
Each SA-40 has a 19-bit absolute magnetic encoder on the output shaft, read over an RS-485 link at 1 kHz. Readings are checked with a CRC; frames that fail are dropped.

## Signatures in telemetry
- Dropouts: gaps in `act_pos_rad` samples while other signals on the same joint continue. Logged as E-ENC-310 (CRC errors) or E-ENC-311 (encoder timeout).
- Position spikes: single-sample jumps in `act_pos_rad` larger than the joint could physically move in one sample (at 20 Hz telemetry, more than about 0.4 rad). The jump returns to the trajectory on the next sample.
- Consequence: the PD loop sees a sudden large error and commands a current spike; tracking error spikes, and the gait controller may abort steps (E-CTL-610) even though the mechanics are healthy.
- Temperature and average current usually stay normal, which distinguishes encoder faults from mechanical resistance.

## Common causes
1. Loose or damaged encoder connector (often after a fall or service).
2. Damaged RS-485 cable shield in the leg harness, picking up motor PWM noise; dropouts correlate with high current.
3. Magnet contamination or misalignment after the joint was opened.
4. Failing encoder IC (errors increase with temperature).

## Recommended checks
1. Reseat the encoder connector and inspect pins for corrosion or bent contacts.
2. Check the harness shield continuity from the encoder to the drive (< 1 Ohm).
3. Run the encoder diagnostic (`rb2-diag encoder <joint>`) and check the CRC error counter while moving the joint by hand.
4. If errors persist, replace the encoder module; recalibrate the joint zero afterwards.
