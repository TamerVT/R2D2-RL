# Changes to RobotControlStack

`rcs_so101_project3.patch` changes two files of RobotControlStack:

- `assets/robots/so101/so101.xml`: adds the wrist camera, contact pads on the gripper fingers and two reference points that the grasp policy uses, and darkens the arm to match the real one.
- `assets/scenes/empty_world/scene.xml`: replaces the checkerboard floor with a plain gray table.

Apply it once after cloning:

```bash
cd external/robot-control-stack
git apply --check ../../simulation/patches/rcs_so101_project3.patch
git apply ../../simulation/patches/rcs_so101_project3.patch
```
