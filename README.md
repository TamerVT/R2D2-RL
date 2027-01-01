# A robot arm that finds a cube, picks it up and drops it in a bowl

![The real SO-101 arm picks up a blue cube and drops it in a bowl](docs/real_robot.gif)

*The real SO-101 arm, one run, shown at twice the speed.*

We built this for the Robot Learning course at ETH Zurich in spring 2026 and presented it in person at the course symposium, in front of an audience.
The arm has one camera, mounted on its wrist. Nobody tells it where the cube is.

## How the real arm does it

1. **Look.** The arm takes a photo from three positions. Color detection finds the cube in each photo and a calibrated camera model turns the pixel into a position on the table. The cube counts as found when at least two photos agree.
2. **Reach.** A small neural network, trained on 85 recorded arm poses, moves the gripper to just above the cube.
3. **Grasp and lift.** A policy learned from human demonstrations ([ACT](https://github.com/tonyzhaozh/act), trained with [LeRobot](https://github.com/huggingface/lerobot)) takes over, using the wrist camera.
4. **Drop.** A second small network, trained on 24 recorded poses, moves the cube over the bowl and the gripper opens.

The code is in [`real_robot/`](real_robot); [`run_pick_and_place.py`](real_robot/scripts/run_pick_and_place.py) runs all four steps.

## The simulated version

![Wrist camera in simulation; the circle marks the detected cube](docs/wrist_camera.gif)

*The wrist camera in simulation. The small circle is where the detector thinks the cube is.*

Before using the hardware we built the task in MuJoCo. This version adds two things:

- **It keeps track of every cube.** A Kalman filter per cube combines what the camera has seen so far. If a cube drops out of view, the arm backs off and looks again.
- **It can learn the grasp by reinforcement learning.** `simulation/` has the training environment and a trained SAC policy. Planned motion handles everything else.

## Measured

| What | Result |
|---|---|
| Camera pixel to table position, real arm | 0.17 to 0.40 cm mean error per camera position (5 checks in total) |
| Camera pixel to table position, simulation | 0.26 cm median error (24 of 25 test positions detected) |
| Real pick-and-place | works, as in the clip; we did not record a success rate |

## Try it

Find the cube in three saved photos from the real arm. No robot needed:

```bash
pip install torch opencv-python numpy pillow
python real_robot/scripts/move_above_cube.py --scan-dir real_robot/data/example_scan
```

Check the camera model in simulation (Python 3.12):

```bash
pip install numpy pyyaml opencv-python mujoco==3.8.0
MUJOCO_GL=egl python simulation/scripts/validate_pixel_to_table.py --headless
```

The full simulation needs RobotControlStack; see [simulation/README.md](simulation/README.md).

## Who did what

- **Tamer van Teeffelen**: the simulated version: detection, cube tracking, motion planning, the recovery logic, the reinforcement learning environment and training, and the tests.
- **Flo Rainer**: the pipeline on the real arm.
- **Felix Lupp**: a second learned grasp in simulation that plans whole trajectories, on the branch [`clean_restart`](https://github.com/TamerVT/R2D2-RL/tree/clean_restart).
- **Insalatone**: color calibration and an early controller.

The weights of the grasp policy (about 200 MB) are on the branch [`frainer`](https://github.com/TamerVT/R2D2-RL/tree/frainer).
