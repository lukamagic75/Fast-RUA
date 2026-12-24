# 3. The `robot` API

Only one camera exists: `"wrist"` (640x480 RGB-D). Only one arm exists (FR3C 6-DoF).

Motion — uses steps (1 step = 0.04 s at 25 Hz); each call returns when done:

| call | what it does | returns |
|---|---|---|
| `robot.goto(xyz, pitch=, yaw=, roll=, grip=)` | moves `step56_grasp` to `xyz` with those angles in degrees; `grip` (`"open"`, `"close"` or `0..1`) runs as the move starts (use `grip="open"` on empty approach; release held objects with `robot.gripper("open")` after arrival) | Move |
| `robot.goto(by=(dx, dy, dz))` | moves relative to current `step56_grasp` pose (with `xyz` too: relative to `xyz`) | Move |
| `robot.goto(..., dry_run=True)` | checks reachability (IK & joint limits) with zero simulation steps; nothing moves | Move |
| `robot.goto(..., speed=0.10)` | limits Cartesian speed (0.02 to 0.30 m/s; default 0.20) | Move |
| `robot.arc(center, angle, axis="z")` | swings `step56_grasp` by `angle` deg around `axis` through `center` | Move |
| `robot.gripper(opening)` | `"open"`, `"close"`, or `0..1` (`1` = 8 cm open; `0` / `"close"` = force-controlled 3-finger grasp) | Grip |
| `robot.home()` | returns to the station high-altitude overview pose (leaves gripper as it is) | Homing |
| `robot.wait(n)` | holds joints fixed for `n` steps (`n <= 400`) | Waited |

Seeing and measuring — zero steps used:

| call | what it does | returns |
|---|---|---|
| `robot.look("wrist", grid=, marks=, masks=, crop=, zoom=)` | attaches the current `"wrist"` picture to this turn result | Picture |
| `robot.find("wrist", "uav")` / `robot.find("wrist", at=(u, v))` | runs SAM3 segmentation on `"wrist"` image (`box=(x0,y0,x1,y1)` or `points=..., labels=...` also supported) | list of Mask |
| `robot.measure(target)` | 3-D `center`, `top`, `size`, and `grip_yaw` from `"wrist"` RGB-D; `target` can be words, a Mask, or `("wrist", (u, v))` | Thing |
| `robot.to_world("wrist", (u, v))` | back-projects wrist pixel `(u, v)` from `"wrist"` depth (optional `z=` plane intersection) | Spot |
| `robot.to_pixel(xyz, "wrist")` | projects world 3-D point `xyz` to wrist pixel `(u, v)` | `(u, v)` |

Reading — zero steps used:

| call | what it gives |
|---|---|
| `robot.task` | instruction, steps used and remaining, start pose |
| `robot.state()` | `.at`, `.angles`, `.gripper`, `.holding` |
| `robot.image("wrist")` | current RGB numpy array `(480, 640, 3)` uint8 |
| `robot.depth("wrist")` | current metric depth numpy array `(480, 640)` float32 (NaN if invalid) |
| `robot.camera("wrist")` | `{pose, focal, width, height}` |
| `robot.things` | objects measured so far |

Result fields and exceptions:
- `Move`: `.ok`, `.reached`, `.blocked`, `.at`, `.angles`, `.steps`. Unreachable poses raise `NotExecuted` without moving (`dry_run=True` checks safely without raising).
- `Grip`: `.holding` (`True` when ≥2 fingers / opposing contact forces stabilize on an object), `.width_m`, `.opening`, `.steps`.
- `Thing`: `.center`, `.top`, `.size`, `.grip_yaw`, `.on_z`. When text segmentation finds nothing, `robot.measure(text)` raises `NotFound` — measure via `("wrist", (u, v))` or `robot.to_world("wrist", (u, v))` instead.
