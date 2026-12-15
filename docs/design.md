> **Snapshot of the design document (11 Dec 2026).** Superseded by the current model
> (`assets/mjcf/jerry.xml`) in these points:
> - **J5 is a head pan** about the neck rod (-90 to +90 deg), not a roll about the shade axis.
> - **The head** is a bell-shaped shade (dome back, vented collar, flared to a flat Ø100 mm face)
>   with the 30 mm sensor window in the centre of the face; the face glows with adjustable brightness.
> - **The actuators** are round quasi-direct-drive motors inside each joint (masses and torque limits
>   still use the servo estimates below until motors are chosen).
> - The poses are `sketch`, `glance`, `home`, `sleep`.

# Lamp robot v0: design description

Dec 11, 2026 · @Edge

## 1. Summary

Lamp robot v0 is a low-cost, 5-DOF articulated desk lamp built as an expressive companion robot. A reinforcement-learning policy will make it track and face a user while keeping a designed, characterful motion style. This document specifies the mechanism, actuation, sensing and simulation model (`lamp.xml`, MuJoCo) that the policy is trained on.

The lamp stands about 500 mm tall at full extension, reaches 340 mm from the shoulder, and carries a 30 mm sensor window in its face.

## 2. Design goals

- **Useful task:** keep the head's gaze on a moving user with smooth, low-energy motion.
- **Expressive style:** support keyframed behaviours such as a curious head tilt, a nod and a fold-down sleep pose.
- **Low cost:** 3D-printed PLA structure and hobby servos, sized with at least about 2× torque margin.
- **Sim-to-real:** a simulation model whose geometry, masses and actuator limits match the hardware, so a policy trained in simulation can run on the real lamp.

## 3. System architecture

The lamp is a serial chain of five revolute joints. Each joint is driven directly by its own actuator; there are no counterbalance springs.

1. **Base:** a fixed, ballasted plinth carrying a 100 mm turntable (J1, yaw).
2. **Lower arm:** one flat bar from the shoulder (J2, pitch) to the elbow.
3. **Upper arm:** two parallel flat bars from the elbow (J3, pitch) to the wrist. Both bars share the same two pivots, so they act as one rigid link, and the lower arm can fold into the gap between them.
4. **Neck:** a short upright post on the wrist (J4, pitch).
5. **Head:** a conical shade mounted at a right angle to the neck, rolling about its own axis (J5), with the sensor window in its face.

## 4. Mechanical dimensions

Lengths are measured pivot to pivot. Masses are estimates for PLA parts; the model adds each servo's mass at its mounting point.

| Part | Dimensions | Est. mass | Notes |
| --- | --- | --- | --- |
| Base plinth | 120 × 120 × 25 mm | \~1.2 kg with ballast | Ballast (e.g. steel washers) prevents tipping at full reach |
| Turntable (J1) | Ø100 mm | \~40 g plus bearing | Rotates the whole lamp; a lazy-susan bearing carries the arm's tipping load |
| Post | 40 mm, plinth top to shoulder axis | \~30 g | Shoulder axis 65 mm above the desk |
| Lower arm L1 | 160 mm; one bar, 25 × 5 mm section | \~25 g | Rounded ends extend 10 mm past each pivot |
| Upper arm L2 | 180 mm; two bars, 25 × 5 mm, 50 mm apart | \~56 g | 45 mm clear gap lets the lower arm and elbow servo fold inside |
| Neck | 50 mm, wrist pivot to head axis | \~10 g | Upright post; the head-roll servo sits on top |
| Head shade | 110 mm long, Ø30 to Ø100 mm | \~90–100 g | Mounted at 90° to the neck; LED and sensor window in the face |

At full upright extension the lamp is about 500 mm tall (25 + 40 + 160 + 180 + 50 mm, plus the shade). L1 + L2 give 340 mm of reach from the shoulder. The flat bars' 25 mm face lies in the bending plane, which keeps them stiff under gravity.

## 5. Joints and range of motion

Servo ranges come from the hardware design. Model angles are what the simulation uses; a positive pitch tilts a link forward, except J4, which bends the neck back.

| Joint | Axis | Servo range | Model range | Zero reference | Servo ↔ model |
| --- | --- | --- | --- | --- | --- |
| J1 base yaw | Vertical | Continuous | Unlimited | 0° = facing forward | — |
| J2 shoulder | Horizontal | 0° to 180° | −85° to +85° | Servo 90° = lower arm upright | servo = 90 + q |
| J3 elbow | Horizontal, relative to lower arm | 0° to 180° | 5° to 175° | Servo 180° = arm straight, 0° = folded | servo = 180 − q |
| J4 head pitch | Horizontal, relative to upper arm | 60° to 180° | 5° to 115° | Servo 180° = neck in line with upper arm | servo = 180 − q |
| J5 head roll | Along the shade axis | 0° to 180° | −85° to +85° | Servo 90° = head level | servo = 90 + q |

Model limits sit 5° inside the servo stops so the policy never drives into them. J1 is an unlimited hinge; the policy observes its angle as sine and cosine to avoid the jump at 360°.

Collision checks constrain the fold: a full elbow fold drives the head into the base, so the deepest safe rest pose uses an elbow angle of 165° (section 8).

## 6. Actuation and loads

Every joint is sized to at least about 2× its worst gravity load. Loads below are the maximum over each joint's whole range, computed in the simulation model with every servo's mass at its mounting point.

**Tipping.** With the arm stretched flat, the lamp's centre of mass moves past the 120 mm plinth's edge. Balancing it takes about 1 kg in the base; v0 plans on 1.2–1.5 kg with ballast, plus a software limit that keeps the arm from going flat.

| Joint | Actuator | Rated torque | Worst gravity load | Margin |
| --- | --- | --- | --- | --- |
| J1 base yaw | To decide: NEMA 17 stepper + slip ring + home sensor, or 270° servo | — | Inertia only | — |
| J2 shoulder | DS3218 | \~20 kg·cm | 8.1 kg·cm | \~2.5× |
| J3 elbow | MG996R | \~9.4 kg·cm | 4.0 kg·cm | \~2.4× |
| J4 head pitch | MG90S | \~2.2 kg·cm | 1.0 kg·cm | \~2.2× |
| J5 head roll | MG90S | \~2.2 kg·cm | Near zero | Ample |

**Continuous base rotation.** A "360°" hobby servo controls speed, not angle, so it cannot hold a commanded heading. Unlimited rotation also twists the wiring to the arm. Keeping J1 continuous therefore needs a stepper motor, a slip ring and a home sensor; a 270° servo limited to about ±135° is the simpler alternative.

Servo ratings are approximate datasheet values and must be checked against the purchased parts.

The simulation enforces the same actuator limits:

- **Torque:** each actuator is capped at its servo's rated torque.
- **Stiffness:** position gains hold every pose within 1° under gravity.
- **Speed:** about 6 rad/s for the DS3218 and MG996R and 10 rad/s for the MG90S, enforced by rate-limiting targets in the training environment.

## 7. Head and sensor suite

The head is a 110 mm conical shade whose Ø100 mm face serves as the lamp's eye. A 30 mm black glass sensor window sits at the centre of the face and holds four sensors, arranged like a phone's face-recognition module.

| Sensor | Position in window | Purpose | In simulation |
| --- | --- | --- | --- |
| RGB camera | Centre, on the gaze axis | Colour image; face detection for gaze tracking | `rgb_cam` camera, 70° field of view |
| IR camera | 9 mm left of centre (viewed from the front) | Reads the projected dot pattern for depth | `ir_cam` camera, rendered as a depth image |
| Dot projector | 9 mm right of centre | Projects an infrared dot pattern; 18 mm baseline to the IR camera | Visual part plus a site |
| Flood illuminator | 9 mm above centre | Infrared illumination for low light | Visual part plus a site |

MuJoCo cannot render infrared light, so the IR camera and dot projector pair is simulated by rendering a depth image from the IR camera's position. A visible LED in the shade also lights the scene along the gaze.

A real depth module (for example an Intel RealSense or OAK-D Lite class board) weighs roughly 30–70 g, well above the 10–20 g budgeted. J4 is the joint that carries it and would likely need an MG996R.

## 8. Simulation model

`lamp.xml` is the MuJoCo (MJCF) model of v0, tested with MuJoCo 4.1.

- **Physics:** 500 Hz with the implicit-fast integrator; the policy runs at 50 Hz (10 physics steps per action).
- **Actuators:** position-controlled servos with torque limits as in section 6.
- **Look-at target:** a mocap sphere standing in for the user's head, moved by the environment.
- **Gaze frame:** a site at the RGB camera whose +z axis is the viewing direction; the reward compares it with the direction to the target.
- **Sensors:** joint angles and speeds, actuator torques (for the energy penalty), eye and target positions, gaze direction.
- **Base:** fixed to the desk, so the simulated lamp cannot tip; tipping is handled on the hardware.

The model ships four poses:

| Pose | J2 | J3 | J4 | J5 | Description |
| --- | --- | --- | --- | --- | --- |
| sketch | −35° | 85° | 50° | 0° | Original sketch; eye 362 mm high, looking level |
| curious | −35° | 85° | 50° | 26° | Sketch pose with a head tilt |
| home | 0° | 90° | 90° | 0° | Lower arm upright, upper arm level, looking ahead |
| sleep | −70° | 165° | 55° | 0° | Folded, \~14 cm tall, head 18 mm above the desk |

All four poses are collision-free and stable, and a sudden large step settles within about 0.3 s.

## 9. Side view

![Poses: sketch, glance, home, sleep](media/preview.png)

The drawing shows the sketch pose to scale: lower arm leaning back 35°, upper arm rising 40°, neck upright and the head level at a right angle to it. The dashed arrow is the gaze from the RGB camera.

## 10. Open decisions

- [ ] **Base rotation:** continuous (stepper + slip ring + home sensor) or about ±135° with a 270° servo.
- [ ] **Depth module:** which part, and its size and weight; this sets the J4 servo.
- [ ] **Head joint J5:** roll about the shade axis (modelled) or pan about the neck axis.
- [ ] **Arm end detail:** whether the 10 mm dimension is the end overhang (modelled) or the pivot-hole position.
- [ ] **Tipping:** final ballast mass and the software limit on arm extension.
- [ ] **Parts on hand:** which servos are already available and which need buying.
