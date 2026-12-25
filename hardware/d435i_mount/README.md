# D435i pan-tilt mount for 2020 extrusion

A two-axis mount that holds an Intel RealSense D435 or D435i on a 2020 aluminium extrusion. Pan turns a full 360° about the axis normal to the extrusion face. Tilt turns 205°: from 55° toward the base, through pointing straight away from it, to 150° away. A hand knob on each axis locks the angle by friction.

The STL files are already in print orientation, sitting on z = 0, and print without supports. `d435i_mount_assembly.step` holds the whole assembly in its rest pose, including a 90 × 25 × 25 mm D435i block for checking clearances. That block is not a printed part.

## Printed parts

| File                      | Qty | On the bed                        | Notes                                                                                      |
| :------------------------ | --: | :-------------------------------- | :----------------------------------------------------------------------------------------- |
| `1_base_2020_clamp.stl`   |   1 | Flat top face down, slot keys up  | The ring where each M5 counterbore steps down to the through-hole prints as a short bridge |
| `2_pan_link.stl`          |   1 | Floor down, tilt lugs standing up | The 45° gussets under the lugs keep the lugs support-free                                  |
| `3_tilt_camera_plate.stl` |   1 | Camera face down, tongue up       | The camera face gets the bed finish                                                        |
| `4_lock_knob_x2.stl`      |   2 | Flat face down, hex pocket up     | One for pan, one for tilt                                                                  |

Suggested settings: PETG (or PLA for indoor use), 0.2 mm layers, 4 walls, 40% gyroid infill, no supports, brim on the pan link. The tilt-lug wall beside the nut pocket is 1.7 mm thick, so keep at least 3 walls.

## Hardware

| Part                      | Qty | Where                                                                                                                                         |
| :------------------------ | --: | :-------------------------------------------------------------------------------------------------------------------------------------------- |
| M3 × 6 socket head screw  |   2 | D435i to camera plate. Intel's limits for the rear M3 holes: 3 mm maximum thread depth, 0.4 N·m torque. These screws enter the camera 2.5 mm. |
| M4 × 16 hex head bolt     |   2 | Pan and tilt pivots. The head presses into the knob.                                                                                          |
| M4 hex nut                |   2 | One in the pocket under the base, one in the tilt lug                                                                                         |
| M5 × 10 socket head screw |   2 | Base to extrusion                                                                                                                             |
| M5 T-nut for 2020         |   2 | Base to extrusion                                                                                                                             |

## Assembly

1. Press one M4 nut into the hex pocket under the base and the other into the pocket on the outer face of the −Y tilt lug. Press an M4 × 16 head into each knob. Add a drop of CA glue if a head turns in its knob.
2. Screw the D435i to the camera plate with the two M3 × 6 screws, going in from the tongue side. Tighten gently, to 0.4 N·m at most.
3. Slide two M5 T-nuts into the extrusion slot. Seat the base keys in the slot and tighten the two M5 × 10 screws.
4. Set the pan link on the base disc. Pass the pan knob's bolt through the disc and screw it into the nut under the base.
5. Slide the camera tongue between the tilt lugs. Pass the tilt knob's bolt through from the +Y side and screw it into the nut in the −Y lug.
6. Leave enough slack in the USB-C cable for both axes. The mount has no slip ring, so do not spin pan more than one turn in the same direction.

## Setting the angle

Loosen each knob ¼ to ½ turn, set pan first and then tilt (RealSense Viewer helps), and retighten by hand. Each joint locks by friction between flat printed faces, so overtightening only makes the plastic creep.

Tilt stops at 55° down, where the camera plate reaches the pan link. When the base sits on top of a horizontal bar and the camera looks along it, the camera reaches the extrusion at about 40° down.
