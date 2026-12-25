# Robot base plate edge clamp

Four printed clamps hold the NexArm's 120 × 168 × 8 mm black base plate on the two 2020 rails under it. Each clamp is fixed two ways:

- an M5 screw into a T-nut in the rail slot, just past one short edge of the plate;
- an M4 screw down through the clamp lip and the plate's corner hole into a second T-nut in the same slot.

The plate holes are too small for M5, so the M4 screw passes through them. That screw locks the plate to the rail directly, so the plate cannot slide even if the clamp's friction gives.

The clamp has its own Fusion design, `robot_plate_edge_clamp` in the Admin Project, which the rig `NexArm-Sim-Single-Arm` references four times. The design is modelled in print orientation: the installed top face lies on z = 0, so its STL export goes straight to the slicer with no rotating or placing. `robot_plate_edge_clamp_x4.stl` and `robot_plate_edge_clamp.step` are exported from it as is. To get the installed pose from the file, rotate 180° about X and lift 16 mm: installed (x, y, z) = (x, −y, 16 − z), with the rail top at z = 0, the plate edge at y = 0 and the plate on +y.

## Print details built into the model

- The installed top face is the bed face. The lip underside and the heel recess face up, so nothing overhangs.
- Both counterbores open onto the bed. Their floors use two 0.2 mm sequential bridging layers, a slot and then a square, so the hole above prints without support.
- The four vertical outer corners have a 2 mm radius, and every bed edge has a 0.4 mm chamfer against elephant foot.

## Shape

| Feature         | Size                                                                                                                                                    |
| :-------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Body            | 20 × 48 × 16 mm, as wide as the rail                                                                                                                    |
| Lip             | Reaches 20 mm over the plate. Its underside sits 7.7 mm above the rail, 0.3 mm below the plate top, so tightening preloads the plate.                   |
| Heel            | 8 mm pad on the rail at the far end. Between heel and plate edge the clamp clears the rail by 0.5 mm, so it pivots on the heel and pushes the lip down. |
| M5 hole (rail)  | 5.5 mm clearance, 11 mm outside the plate edge, on the slot centreline. 9.5 mm counterbore, 6.5 mm left under the head.                                 |
| M4 hole (plate) | 4.5 mm clearance, 14 mm inside the plate edge, over the plate's corner hole and the slot centreline. 8 mm counterbore, 3 mm left under the head.        |

In the rig model the M4 holes line up with the plate holes at (30, −220), (130, −220), (30, −80) and (130, −80) mm. Check that the real plate has its holes 14 mm from the short edge and 10 mm from the long edge before printing all four.

## Hardware (for 4 clamps)

| Part                        | Qty |
| :-------------------------- | --: |
| M5 × 12 socket head screw   |   4 |
| M4 × 16 socket head screw   |   4 |
| M5 T-nut for 2020 (drop-in) |   4 |
| M4 T-nut for 2020 (drop-in) |   4 |

The M4 × 16 reaches 5.3 mm below the rail face, about 3.5 mm into the T-nut and clear of the extrusion core at 6.25 mm. Do not use M4 × 20: it would bottom on the core. Drop-in (roll-in) T-nuts go into the slot from above, so the robot does not have to come off the rails.

## Printing and fitting

PETG, 0.2 mm layers (the bridging layers assume 0.2 mm), 4 walls, 50% infill, no supports. Load the STL as it is and print four.

1. Set the robot and plate on the rails so the plate's corner holes sit over the slot centrelines.
2. Drop an M4 T-nut into the slot under each corner hole and an M5 T-nut 25 mm further out.
3. Put a clamp over each pair with the lip on the plate. Start the M4 screw through the lip and plate into its T-nut, then the M5 screw.
4. Tighten the M4 screws first, crosswise and a little at a time, then the M5 screws. Snug is enough: more torque only cracks the lip or makes the plastic creep.

The clamp's end sits 8.8 mm from the robot's base housing.
