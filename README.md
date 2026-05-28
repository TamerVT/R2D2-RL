# R2D2-RL: Soft Actor-Critic (SAC) Trajectory Planner

This branch (`clean_restart`) contains a trajectory-based reinforcement learning pipeline designed to train a Soft Actor-Critic (SAC) agent to plan path waypoints for a 6-DOF robotic manipulator to approach, grasp, and lift a target cube in a MuJoCo simulation.

---

## Architecture Overview

Instead of predicting raw joint velocities or gripper actions at every timestep, the agent acts as a **Trajectory Planner**.
- **State Space (7-D)**: Compiles the relative geometric state between the end-effector and the target cube: `[rel_xyz (3), rel_euler (3), jaw_position (1)]`. The cube's orientation is dynamically aligned to the closest cubic symmetry to ensure delta calculations are minimal and consistent.
- **Action Space (70-D)**: Predicts 10 future waypoints (7-D delta pose/gripper values per waypoint). The deltas are scaled and cumulatively summed into absolute waypoints.
- **Trajectory Execution**: A spline/trajectory manager interpolates between the nodes and steps the simulation. If the inverse kinematics solver fails at any point during trajectory generation, the rollout terminates gracefully.

---

## Key Files & Scripts

### 1. Training Pipeline: [`Models/traj_planner_train.py`](/Models/traj_planner_train.py)
This is the core training script. It incorporates the following key features:
- **Multiprocessing Simulation Pool**: Uses a persistent pool of CPU workers (`multiprocessing.Pool`) to evaluate 10 trajectory candidates per snapshot in parallel, significantly accelerating the data collection loop and replay buffer filling.
- **Snapshot-based Rollouts**: The environment tracks simulation frames along the main trajectory. At each step, it rewinds physics to key node snapshots, queries the SAC agent for candidate paths, and simulates them to find the best performing rollout for buffer injection.
- **Environment-Aware Dense Reward**: 
  - Gated approach penalty based on visual distance to the cube target.
  - A curved approach tunnel penalty computed using the deviation from a Bezier curve path anchor.
  - Penalties for early gripper closure and cube roll/tilt.
  - High sparse success bonus (+10,000) for lifting the cube above 5 cm.

### 2. Evaluation Showcase: [`Models/did_it_learn_anything.py`](/Models/did_it_learn_anything.py)
An asynchronous showcase evaluator to assess agent performance with live rendering.
- **Dual-Process Architecture**: Decouples the environment loop (which requires real-time physics rendering and step pacing) from model inference (compute worker).
- **Asynchronous Queue Handshake**: The environment sends states to the compute worker via an `observation_queue`, and receives the planned trajectory waypoints back through a `trajectory_queue` without stalling the 25 Hz simulation loop.
- **Automatic Checkpoint Selection**: Scans the `./checkpoints` directory and loads the latest saved model checkpoint (`traj_actor_*.pth`) automatically.

---

## Getting Started

### Prerequisites
Make sure your conda environment is activated and dependencies (MuJoCo, PyTorch, NumPy, SciPy) are installed. The rcs environment is also required, is added as a submodule inside this git branch:
```bash
git submodule init
git submodule update
```

### Running Training
To start training the SAC trajectory planner model:
```bash
python Models/traj_planner_train.py
```
This runs the training loop, saving checkpoints to `./checkpoints` every 5 episodes (e.g. `traj_actor_005.pth`, `traj_critic_005.pth`).

### Running Evaluation
To visualize the trained agent's performance in MuJoCo:
```bash
python Models/did_it_learn_anything.py
```
This will automatically select the newest checkpoint from `./checkpoints`, launch the rendering window, and run 10 test episodes showing the arm's trajectory.
