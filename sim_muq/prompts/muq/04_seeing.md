# 4. Seeing and measuring with a single wrist camera

Only `"wrist"` (640x480 RGB-D) exists; always pass `"wrist"` as the camera argument.

Recommended perception workflow (0 steps):
1. **Look with pixel grid (BEFORE moving)**: Stay at the initial `home()` overview pose and call `robot.look("wrist", grid=True)` (and `crop=..., zoom=3` if needed) to find and measure the target 3-D pose BEFORE calling `robot.goto(...)`. Never move blindly away from `home()` when a text query returns empty.
   - For **AGV tray (`pair_2`)**: the tray sits on the upper AGV deck (`x ≈ 0.32..0.38 m`, `y ≈ 0.05..0.12 m`, `top ≈ 0.32..0.34 m`, near image center in `home()`). Any surface at `x < 0.28 m` or `top < 0.25 m` (e.g. `x ≈ 0.22 m, top ≈ 0.17 m`) is the **exposed metallic AGV chassis**, NOT the tray.
2. **Segment or point directly**:
   - You may try `masks = robot.find("wrist", at=(u, v))` or `masks = robot.find("wrist", box=(x0, y0, x1, y1))`.
   - Note that zero-shot text queries (`robot.find("wrist", "uav")`) can miss industrial metallic/dark parts (`0` masks). **Do not waste turns retrying words.** Immediately inspect `grid=True`, locate the center pixel `(u, v)` on the object, and measure with:
     - `thing = robot.measure(("wrist", (u, v)))` (SAM3 point prompt + depth), OR
     - `spot = robot.to_world("wrist", (u, v))` (direct metric depth back-projection).
3. **Close-range re-check & verification**:
   - From an angled overview pose, far surfaces can bias oblique depth averages by ~5–15 mm. Once above the target (within ~25–30 cm), look straight down or call `robot.measure(("wrist", (u, v)))` / `robot.to_world("wrist", (u, v))` again if needed, and verify marks with `robot.look("wrist", marks=[("world", xyz, "target")])`.
   - Before releasing at the placement station, check alignment visually with `robot.look("wrist", marks=[("world", tgt_xyz, "tgt")])` while hovering above `tgt_xyz` or wait 20 steps after opening and look again.
4. **Ignore invalid depth / robot body pixels**:
   - Robot pixels are masked automatically by `measure` / `to_world`.
   - If depth at `(u, v)` is NaN, nudge `(u, v)` a few pixels inward toward the flat object top (`u±5, v±5`).
