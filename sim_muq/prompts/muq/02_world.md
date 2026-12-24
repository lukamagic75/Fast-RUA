# 2. The world, the arm, and the single wrist camera

Units are metres and degrees in the world/base frame (`x` toward AGV, `y` toward curving/assembly stations, `z` up).
- **Stations around the robot base**:
  - **AGV** (`+x`: around `x ≈ 0.34..0.38 m`, `y ≈ 0.08 m`): outer right-front edge of reach (`|x| > 0.30`).
  - **Curving station** (`+x, +y`: around `x ≈ 0.20 m`, `y ≈ 0.33 m`, outer left-front cradle).
  - **Assembly station** (`-x, +y`: around `x ≈ -0.175 m`, `y ≈ 0.323 m`, inner left-back cradle).
  - **Conveyor / Transferband** (`-x`: around `x ≈ -0.373 m`, `y ≈ 0.039 m`, outer left edge of reach).
- **Single wrist camera (`"wrist"`, 640x480 RGB-D)**: mounted on `wrist3_Link`, looking along the fingers (`step56_grasp`).
  - There is NO third-person camera (`cams="wrist"` is the only camera).
  - `robot.home()` returns ONLY to the initial **pick-station** overview pose (never call `robot.home()` after releasing at a target station).
- **Grasp point (`step56_grasp`) & tool angles**:
  - `pitch=90` points straight down (`-z`).
  - `yaw` rotates the F1-to-F2/F3 finger-opening line in the XY plane:
    - `yaw=-90` opens fingers along world `X` (use for AGV UAV pick).
    - `yaw=0` opens fingers along world `Y` (use for AGV tray pick, curving pick/place, assembly pick).
    - `yaw=180` rotates 180 deg from `yaw=0` (use for assembly place).
    - `yaw=90` rotates +90 deg from `yaw=0` (use for conveyor UAV-in-tray place).
- **DexHand021 S**: `robot.gripper("open")` opens all 3 fingers; `robot.gripper("close")` runs coordinated pre-contact ramp and closed-loop normal force grasp feedback.
