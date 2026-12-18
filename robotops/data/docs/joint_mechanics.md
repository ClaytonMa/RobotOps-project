# Leg Joint Mechanics and Mechanical Faults

## Joint construction
Each leg joint is driven by an SA-40 actuator through a harmonic drive (50:1) with a crossed-roller output bearing. The knee additionally carries a cable harness loop that flexes on every step. Torsion springs give series elasticity and protect the gearbox from impacts.

## Mechanical resistance and friction
Increased friction shows up in telemetry as:
- Higher `current_a` for the same commanded trajectory, in both swing and stance.
- Tracking error that grows over the run as the joint warms up (lubricant viscosity changes, thermal expansion closes bearing clearance).
- Motor temperature rising faster than on the sibling joint.
Typical root causes: harmonic drive wave-generator bearing wear, dried or contaminated grease, crossed-roller bearing preload too high after service, debris (grit, cable ties) inside the housing, or a harness pinched at the joint.

## Backlash and gear damage
- Backlash appears as a dead zone when the joint reverses direction: tracking error spikes at velocity zero-crossings.
- A damaged harmonic drive (ratcheting) produces periodic current spikes at twice the wave-generator frequency and an audible clicking.

## Harness and cable binding
- The knee harness can bind at full flexion (> 1.6 rad). Binding adds resistance only near the end of the range of motion; current spikes at the same joint angle every step.
- Inspect cable ties and protective sleeves after any fall.

## Inspection procedure
1. Remove the joint cover (4x M3). Check for debris and grease leakage.
2. Back-drive the unpowered joint: required torque at the output should be under 1.5 Nm and smooth through the full range.
3. Check output bearing play by rocking the link; any perceptible axial play requires bearing replacement.
4. Inspect the harness loop for abrasion, pinch marks and correct strain-relief position.
5. Log findings in the maintenance record before reassembly.
