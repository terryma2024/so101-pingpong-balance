# Assets

- **SO-101 arm** (`assets/*.stl`, and the arm part of `so101_new_calib_paddle.xml`): from
  [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (`Simulation/SO101`), Apache-2.0, see `LICENSE`.
  Modified here (`so101_new_calib_paddle.xml`, from upstream `so101_new_calib.xml`): joint ranges widened to match a real arm's calibration
  (originals listed in the file header), white printed parts, the upstream wrist-camera mount + a `<camera name="wrist">` matched to a real
  wrist-camera frame by eye, a table-tennis paddle clamped in the gripper (visual meshes + a flat cylinder collider, 90 g), and only the
  meshes this scene needs.
  Motor parameters originally adapted upstream from the [Open Duck Mini](https://github.com/apirrone/Open_Duck_Mini) project.
- **Paddle** (`assets/paddle_Material_00{4,5,6}.obj`): MIT, see `assets/PADDLE_LICENSE.txt`.
- `scene_balance.xml`: floor, lights and the ping-pong ball (40 mm, 2.7 g).

## Four-lobed fan tray

The optional `fan_tray.xml` models the 34.48 g handheld fan and its handle. The texture is derived from the supplied face photograph. The mesh has a 200 mm maximum span, 90 mm notch radius, and a 1.71 mm thick playing surface. The handle measures 46.42 × 24.56 × 5.94 mm. Eleven convex collision pieces preserve the recesses between the lobes.

Use `SO101_TRAY=fan python -m sim.view_controller` to see the mounted tray, or set `tray="fan"` when constructing `BalanceEnv`. The same environment variable selects the tray for training and camera evaluation. Choose a new estimator dataset name when changing trays. The fan scene uses the measured 2.75 g ball and retains the published 8 cm position normalization. The default scene uses the original paddle.

The model assumes a rigid face, four symmetric lobes, 28 mm of handle overlapping the face, and a grip at the middle of the exposed handle. Total mass is measured. The centre of mass and inertia are estimated using uniform effective density. Edit the dimensions in `sim/fan_tray.py` and run `python -m sim.fan_tray` from the repository root to rebuild the XML.

![MuJoCo render of the fan tray](fan_tray_preview.png)
