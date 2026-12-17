
##  Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Task 0: Basic Setup and Robot Interface](#task-0-basic-setup-and-robot-interface)
- [Task 1: Reinforcement Learning with SAC](#task-1-reinforcement-learning-with-sac)
- [Task 2: Vision-Based Food Collection](#task-2-vision-based-food-collection)
- [Quick Start](#quick-start)
- [Results](#results)
- [Troubleshooting](#troubleshooting)

##  Overview

This project consists of three progressive tasks that demonstrate the implementation of reinforcement learning for robot control:

- **Task 0**: Basic robot interface setup and demonstration
- **Task 1**: Discrete action space reinforcement learning using Soft Actor-Critic (SAC)
- **Task 2**: Continuous action space with camera-based colour detection for food collection

Each task builds upon the previous one, introducing more sophisticated techniques and capabilities.

##  Project Structure

```
Learning_machine/
├── task0/          # Basic setup and robot interface
├── task1/          # SAC with discrete actions
├── task2/          # SAC with continuous actions + colour-based vision
├── .venv/          # Python virtual environment
└── README.md       # This file
```

Each task directory contains:
- `catkin_ws/` - ROS workspace with learning_machines package
- `scenes/` - CoppeliaSim simulation scenes
- `scripts/` - Setup and run scripts
- `results/` - Training results and model checkpoints
- `requirements.txt` - Python dependencies
- `Dockerfile` - Docker configuration for ROS environment

##  Prerequisites

### Required Software

1. **Python 3.8+**
   ```bash
   python3 --version  # Should be 3.8 or higher
   ```

2. **Docker Desktop**
   - Download from [Docker Desktop](https://www.docker.com/products/docker-desktop)
   - For Apple Silicon Macs: Enable experimental features and set CPU limit to 1

3. **CoppeliaSim** (Educational version)
   - Download from [CoppeliaSim Downloads](https://www.coppeliarobotics.com/downloads)
   - Place the `.app` file in each task directory as `coppeliaSim.app`

4. **Virtual Environment**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

### System Requirements

- macOS (Intel or Apple Silicon), Linux, or Windows
- Minimum 8GB RAM (16GB recommended)
- Docker Desktop with sufficient resources allocated

##  Task 0: Basic Setup and Robot Interface

**Purpose**: Establish the foundation for robot interaction with both simulation and hardware.

### Features

- Basic robot interface setup using `robobo_interface`
- Connection to CoppeliaSim simulator
- Connection to physical Robobo hardware (via ROS)
- Demonstration of basic robot movements and sensor readings
- IR sensor reading and camera access

### Key Components

- `robobo_interface`: Abstraction layer for hardware/simulation
- Basic action scripts demonstrating robot capabilities
- Multiple simulation scenes for testing

### Running Task 0

1. **Setup IP Address**:
   ```bash
   cd task0
   # Get your IP address
   ipconfig getifaddr en0  # macOS
   # Update scripts/setup.bash with your IP
   ```

2. **Start CoppeliaSim**:
   ```bash
   zsh ./scripts/start_coppelia_sim.zsh ./scenes/Robobo_Scene.ttt
   ```

3. **Run the Code**:
   ```bash
   # For Intel Mac or Linux
   bash ./scripts/run.sh --simulation
   
   # For Apple Silicon Mac
   zsh ./scripts/run_apple_sillicon.zsh --simulation
   ```

##  Task 1: Reinforcement Learning with SAC

**Purpose**: Implement reinforcement learning for obstacle avoidance using discrete action spaces.

### Features

- **Soft Actor-Critic (SAC)** algorithm implementation
- **Discrete action space**: 6 primitive movements
- **State space**: 8 normalized IR sensor values
- **Gymnasium environment** wrapper (`RoboboIREnv`)
- Experience replay buffer
- Training statistics and model checkpointing

### Algorithm Details

- **Agent**: SAC with discrete actions using Gumbel-Softmax
- **Network Architecture**: 
  - Actor: 2 hidden layers (64 neurons each)
  - Critic: 2 Q-networks with target networks
- **Training**: 150 episodes, 10 steps per episode
- **Exploration**: Epsilon-greedy with decay

### Key Files

- `agent.py`: SAC agent implementation
- `env.py`: Gymnasium environment wrapper
- `train.py`: Training script
- `validation.py`: Model evaluation script

### Running Task 1

1. **Train the Model**:
   ```bash
   cd task1
   # Start CoppeliaSim first
   zsh ./scripts/start_coppelia_sim.zsh ./scenes/arena_approach.ttt
   
   # Run training (in another terminal)
   bash ./scripts/run.sh --simulation
   ```

2. **Validate Trained Model**:
   ```bash
   # Edit validation.py to set MODEL_PATH
   python3 catkin_ws/src/learning_machines/scripts/validation.py --simulation
   ```

### Results

Training results are saved in `task1/results/` including:
- Model checkpoints (`.h5` files)
- Training statistics (JSON)
- Training plots (`.png`)
- Validation results

##  Task 2: Vision-Based Food Collection

**Purpose**: Extend Task 1 with continuous actions and camera-based food detection.

### Features

- **Continuous action space**: Normalized wheel speeds `[-1, 1]`
- **Colour-based vision**: HSV thresholding of the camera image to detect green food (OpenCV)
- **Enhanced state space**: 
  - 8 IR sensor values
  - 5 green detection bands (share of green in 5 vertical strips of the image)
- **Food collection task**: Collect green/red blocks in simulation
- **Reward function**: Combines food collection, collision avoidance, and movement

### Algorithm Details

- **Agent**: SAC with continuous actions (Gaussian policy)
- **Vision**: HSV colour mask, averaged over 5 vertical image strips
- **State Processing**: Multi-modal (IR sensors + image analysis)
- **Action Space**: Continuous `[left_speed, right_speed]`

### Key Improvements Over Task 1

1. **Continuous Control**: Smooth wheel speed control instead of discrete movements
2. **Vision Integration**: Real-time food detection from the camera with colour thresholds
3. **Multi-modal State**: Combines proprioceptive (IR) and exteroceptive (vision) sensing
4. **Task Complexity**: Food collection with reward shaping

### Running Task 2

1. **Train the Model**:
   ```bash
   cd task2
   # Start CoppeliaSim with food collection scene
   zsh ./scripts/start_coppelia_sim.zsh ./scenes/arena_approach_sparse.ttt
   
   # Run training
   bash ./scripts/run.sh --simulation
   ```

2. **Test Vision Detection**:
   ```bash
   # Plot the values of the green detection bands
   python3 catkin_ws/src/learning_machines/scripts/test_green.py
   ```

### Environment Details

- **Observation Space**: `Box(0.0, 1.0, shape=(13,))`
  - 8 IR sensors (normalized)
  - 5 green detection bands
- **Action Space**: `Box(-1.0, 1.0, shape=(2,))`
  - Left wheel speed
  - Right wheel speed
- **Reward Components**:
  - +10.0 per food item collected
  - +0.5 x weighted green detection (centre strips count most)
  - Penalty for obstacle proximity, reduced when green is visible
  - Penalty for collisions, based on the IR readings
  - Bonus for driving forward, penalty for turning
  - The total is divided by 10

##  Quick Start

### Complete Setup (macOS)

1. **Clone and Setup**:
   ```bash
   git clone <repository-url>
   cd Learning_machine
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install CoppeliaSim**:
   - Download CoppeliaSim for your platform
   - Copy to `task0/coppeliaSim.app`, `task1/coppeliaSim.app`, `task2/coppeliaSim.app`

3. **Configure IP Address**:
   ```bash
   # Get your IP
   ipconfig getifaddr en0
   
   # Update in each task
   # Edit task0/scripts/setup.bash
   # Edit task1/scripts/setup.bash
   # Edit task2/scripts/setup.bash
   ```

4. **Run Task 0** (Basic Setup):
   ```bash
   cd task0
   zsh ./scripts/start_coppelia_sim.zsh ./scenes/Robobo_Scene.ttt
   # In another terminal:
   bash ./scripts/run.sh --simulation
   ```

5. **Run Task 1** (RL Training):
   ```bash
   cd task1
   zsh ./scripts/start_coppelia_sim.zsh ./scenes/arena_approach.ttt
   bash ./scripts/run.sh --simulation
   ```

6. **Run Task 2** (Vision RL):
   ```bash
   cd task2
   zsh ./scripts/start_coppelia_sim.zsh ./scenes/arena_approach_sparse.ttt
   bash ./scripts/run.sh --simulation
   ```

## Results

### Task 1 Results

Located in `task1/results/`:
- Multiple training runs with different configurations
- Model checkpoints saved every 20 episodes
- Training statistics showing:
  - Episode rewards
  - Episode lengths
  - Loss curves
  - Exploration rate decay

### Task 2 Results

Located in `task2/results/`:
- Training and hardware runs
- State visualization images
- Food detection examples

##  Troubleshooting

### Common Issues

1. **CoppeliaSim Connection Failed**
   - Check IP address in `scripts/setup.bash`
   - Ensure CoppeliaSim is running before starting Docker
   - Verify network connectivity

2. **Docker Build Fails**
   - Ensure Docker Desktop is running
   - Check available disk space (Docker needs ~10GB)
   - For Apple Silicon: Set CPU limit to 1 in Docker settings

3. **Python Import Errors**
   - Activate virtual environment: `source .venv/bin/activate`
   - Install requirements: `pip install -r requirements.txt`
   - Check Python version (3.8+ required)

4. **Hardware Connection Issues**
   - Verify ROS_MASTER_URI in `setup.bash`
   - Ensure phone and computer are on same network
   - Check Robobo app is running on phone

5. **Food Not Detected**
   - Verify image capture is working
   - Adjust the green HSV thresholds in `env.py` to the lighting

### Getting Help

- Check individual task READMEs in `task0/README.md`, `task1/README.md`, `task2/README.md`
- Review `quick_setup_macos.md` in each task directory
- Check Docker logs: `docker logs <container_id>`

##  Additional Resources

- [CoppeliaSim Documentation](https://www.coppeliarobotics.com/helpFiles/)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [SAC Algorithm Paper](https://arxiv.org/abs/1801.01290)

## License

This project is part of the Learning Machines course. See individual task directories for specific licensing information.
