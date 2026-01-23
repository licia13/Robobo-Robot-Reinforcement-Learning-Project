import gymnasium as gym
from gymnasium import spaces
import numpy as np
import cv2
from robobo_interface import IRobobo, SimulationRobobo
from typing import List, Optional
from robobo_interface.datatypes import Position
import random

# Sensor values
# These values were not working properly
HARDWARE_SENSOR_MAX_VALUES = [
    300.0,  # BL - Back Left
    300.0,   # BR - Back Right
    300.0,    # FL - Front Left
    300.0,     # FR - Front Right
    300.0,    # FC - Front Center
    300.0,   # FRR - Front Right Right
    300.0,  # BC - Back Center
    300.0,    # FLL - Front Left Left
]

# Simulation sensor min and max values
SIMULATION_SENSOR_MAX_VALUES = [
    300.0,   # BL - Back Left
    300.0,    # BR - Back Right
    300.0,   # FL - Front Left
    300.0,   # FR - Front Right
    300.0,   # FC - Front Center
    300.0,   # FRR - Front Right Right
    300.0,   # BC - Back Center
    300.0,  # FLL - Front Left Left
]

SENSOR_MIN_VALUES = {
    "simulation": [0.0] * 8,
    "hardware": [0.0] * 8,
}
SENSOR_MAX_VALUES = {
    "simulation": SIMULATION_SENSOR_MAX_VALUES,
    "hardware": HARDWARE_SENSOR_MAX_VALUES,
}



class RoboboIREnv(gym.Env):
    """Gymnasium environment wrapping a Robobo IR obstacle-avoidance task.

    Action: Discrete 6 (primitive moves). Observation: 8 normalized IRs.
    """

    metadata = {"render.modes": []}

    def __init__(self, rob: IRobobo = None, max_steps: int = 10):
        self.rob = rob
        self.instance = "simulation" if isinstance(rob, SimulationRobobo) else "hardware"
        self._collision_threshold = 0.5
        # Episode length control
        self._max_steps = max_steps
        self._step_count = 0

        self.sensor_min_values = SENSOR_MIN_VALUES[self.instance]
        self.sensor_max_values = SENSOR_MAX_VALUES[self.instance]

        # Continuous action space: [left_wheel_speed, right_wheel_speed]
        # Normalized to [-1, 1], will be scaled to actual speeds
        self.max_speed = 100
        
        self.action_duration = 100 if isinstance(self.rob, SimulationRobobo) else 300
        
        # Image detection: 5 green vertical bands + 5x5 red grid (25 blocks)
        self.num_green_bands = 5
        self.num_red_blocks = 25
        
        # Action space: continuous wheel speeds
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        
        # Observation space: 8 IR + 5 green bands + 25 red blocks
        obs_size = 8 + self.num_green_bands + self.num_red_blocks
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_size,), dtype=np.float32)
        
        # Food collection tracking
        self.food_collected_this_episode = 0
        
        # Green detection tracking for hardware food collection
        self._prev_green_sum = 0.0
        self._green_detection_threshold = 0.3  # Minimum green sum to consider food visible
        self._green_drop_threshold = 0.2  # Minimum drop to consider food collected
        self._tracking_food = False  # Whether we're currently tracking a potential food item

    def reset(self, *, seed=None, options=None):
        if isinstance(self.rob, SimulationRobobo):
            # Set random seed if provided
            if seed is not None:
                random.seed(seed)
                np.random.seed(seed)
            
            # Stop and restart the simulation for a clean slate
            if not self.rob.is_stopped():
                self.rob.stop_simulation()
            
            self.rob.play_simulation()
          
            # Set phone tilt to see food
            self.rob.set_phone_tilt_blocking(109, 100)

            # Reset wheel encoders
            self.rob.reset_wheels()

            # Get the arena center position (current position before perturbation)
            arena_position = self.rob.get_position()
            arena_orientation = self.rob.get_orientation()
            print(f"Arena center position: x={arena_position.x:.4f}, y={arena_position.y:.4f}, z={arena_position.z:.4f}")
            print(f"Arena center orientation: yaw={arena_orientation.yaw:.4f}, pitch={arena_orientation.pitch:.4f}, roll={arena_orientation.roll:.4f}")
            
            # Perturb position with random noise
            perturbation_x = np.random.uniform(-0.05, 0.05)
            perturbation_y = np.random.uniform(-0.05, 0.05)
            perturbation_z = 0.0  # Keep robot on ground
            
            random_x = arena_position.x + perturbation_x
            random_y = arena_position.y + perturbation_y
            random_z = arena_position.z + perturbation_z
            
            print(f"Randomized position: x={random_x:.4f}, y={random_y:.4f}, z={random_z:.4f}")
            
            self.rob.set_position(
                Position(x=random_x, y=random_y, z=random_z),
                arena_orientation
            )
    
        # reset step counter and food counter
        self._step_count = 0
        self.food_collected_this_episode = 0
        
        # Reset green detection tracking
        self._prev_green_sum = 0.0
        self._tracking_food = False
        
        obs = self.extract_state()
        return obs, {}

    
    def step(self, action):
        # Check food before action
        food_before = self.get_food_count()
        
        # Get green detection before action (for hardware tracking)
        state_before = self.extract_state()
        green_sum_before = np.sum(state_before[8:13]) if len(state_before) > 13 else 0.0
        
        self.execute_action(action)
        next_state = self.extract_state()
        
        # Check if food was collected
        food_collected = 0
        
        if self.instance == "simulation":
            # Use simulation method (get_food_count)
            food_after = self.get_food_count()
            food_collected = food_after - food_before
        else:
            # Hardware: detect food collection via green detection drop
            green_sum_after = np.sum(next_state[8:13]) if len(next_state) > 13 else 0.0
            
            # If green detection is high, start tracking
            if green_sum_after >= self._green_detection_threshold:
                self._tracking_food = True
                self._prev_green_sum = green_sum_after
            # If we were tracking food and green drops significantly, food was collected
            elif self._tracking_food and (self._prev_green_sum - green_sum_after) >= self._green_drop_threshold:
                food_collected = 1
                self._tracking_food = False
                self._prev_green_sum = green_sum_after
            else:
                # Update previous green sum
                self._prev_green_sum = green_sum_after
                # If green drops too low, stop tracking
                if green_sum_after < self._green_detection_threshold * 0.5:
                    self._tracking_food = False
        
        if food_collected > 0:
            self.food_collected_this_episode += food_collected
            print(f"Food collected! Total this episode: {self.food_collected_this_episode}")

        collision = self.detect_collision(next_state)
        if collision:
            print("Collision detected!")
        
        reward_function = (
            self.compute_reward_simulation
            if self.instance == "simulation"
            else self.compute_reward_hardware
        )
        reward = reward_function(next_state, action, collision, food_collected)
        
        # Do NOT terminate on collision; only truncate (time-limit) after max steps.
        self._step_count += 1
        terminated = False
        truncated = bool(self._step_count >= self._max_steps)
        return next_state, reward, terminated, truncated, {"food_collected": food_collected}
      
    def close(self):
        if isinstance(self.rob, SimulationRobobo):
            self.rob.stop_simulation()

    def normalize_irs(
        self,
        ir_values: List[Optional[float]],
        sensor_min_values: Optional[List[float]] = None,
        sensor_max_values: Optional[List[float]] = None,
    ) -> List[float]:
        """Normalize IR sensor values to [0,1] range."""
        if sensor_min_values is None:
            sensor_min_values = self.sensor_min_values
        if sensor_max_values is None:
            sensor_max_values = self.sensor_max_values
        normalized = []
        for i, val in enumerate(ir_values):
            if val is None:
                normalized.append(0.0)
            else:
                norm_val = (val - sensor_min_values[i]) / (sensor_max_values[i] - sensor_min_values[i])
                normalized.append(min(max(norm_val, 0.0), 1.0))
        return normalized

    def _detect_green_in_image(self, image: np.ndarray) -> np.ndarray:
        """Detect green color in image and return normalized values [0,1] for vertical bands.
        
        Divides the image into 5 vertical bands for green target area detection.
        """
        if image is None or image.size == 0:
            return np.zeros(self.num_green_bands, dtype=np.float32)
        
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Green hue range
        lower_green = np.array([40, 40, 40])
        upper_green = np.array([80, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)
        
        height, width = mask.shape
        block_width = width // self.num_green_bands
        
        green_values = []
        for i in range(self.num_green_bands):
            start_col = i * block_width
            end_col = (i + 1) * block_width if i < self.num_green_bands - 1 else width
            
            block_mask = mask[:, start_col:end_col]
            block_size = block_mask.size
            
            if block_size > 0:
                green_ratio = np.sum(block_mask > 0) / block_size
                green_values.append(float(np.clip(green_ratio * 5.0, 0.0, 1.0)))
            else:
                green_values.append(0.0)
        
        return np.array(green_values, dtype=np.float32)

    def _detect_red_in_image(self, image: np.ndarray) -> np.ndarray:
        """Detect red color in image and return normalized values [0,1] for 5x5 grid.
        
        Divides the image into 5x5 grid (25 blocks) and returns detection value for each block.
        Returns flattened array in row-major order.
        """
        if image is None or image.size == 0:
            return np.zeros(25, dtype=np.float32)
        
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Red color wraps around in HSV (0-10 and 170-180)
        mask1 = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([10, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([170, 50, 50]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(mask1, mask2)
        
        height, width = mask.shape
        block_height = height // 5
        block_width = width // 5
        
        red_values = []
        for row in range(5):
            for col in range(5):
                start_row = row * block_height
                end_row = (row + 1) * block_height if row < 4 else height
                start_col = col * block_width
                end_col = (col + 1) * block_width if col < 4 else width
                
                block_mask = mask[start_row:end_row, start_col:end_col]
                block_size = block_mask.size
                
                if block_size > 0:
                    red_ratio = np.sum(block_mask > 0) / block_size
                    red_values.append(float(np.clip(red_ratio * 5.0, 0.0, 1.0)))
                else:
                    red_values.append(0.0)
        
        return np.array(red_values, dtype=np.float32)

    def extract_state(self) -> np.ndarray:
        """Read IRs and camera, return state: 8 IRs + 5 green bands + 25 red blocks"""
        ir_values = self.rob.read_irs()

        state = self.normalize_irs(ir_values, self.sensor_min_values, self.sensor_max_values)
        
        try:
            image = self.rob.read_image_front()
            green_values = self._detect_green_in_image(image)
            red_values = self._detect_red_in_image(image)
        except:
            green_values = np.zeros(self.num_green_bands, dtype=np.float32)
            red_values = np.zeros(self.num_red_blocks, dtype=np.float32)
        
        state.extend(green_values)
        state.extend(red_values)
        return np.array(state, dtype=np.float32)

    def execute_action(self, action: np.ndarray) -> None:
        """Execute continuous action (normalized wheel speeds) on the robot.
        action: [left_speed, right_speed] in range [-1, 1]
        """
        # Scale normalized actions to actual speed range
        # For hardware, don't negate (positive = forward)
        # For simulation, negate to match simulation convention
        if self.instance == "hardware":
            left_speed = int(action[0] * self.max_speed)
            right_speed = int(action[1] * self.max_speed)
        else:
            left_speed = - int(action[0] * self.max_speed)
            right_speed = - int(action[1] * self.max_speed)
        
        # Execute movement
        self.rob.move_blocking(left_speed, right_speed, self.action_duration)



    def detect_collision(self, state: np.ndarray, threshold: Optional[float] = None) -> bool:
        """Detect collision given normalized state (uses 0-1 scale)."""
        if threshold is None:
            threshold = self._collision_threshold
        # Only check IR sensors (first 8 values), not green detection
        return float(np.max(state[:8])) > threshold
    
    def get_food_count(self) -> int:
        """Get number of food items collected (only works in simulation)."""
        if isinstance(self.rob, SimulationRobobo):
            try:
                return self.rob.get_nr_food_collected()
            except:
                return 0
        return 0

    def compute_reward_simulation(self, state: np.ndarray, action: np.ndarray, 
                                   collision: bool, food_collected: int = 0) -> float:
        """Two-phase reward for red object pushing.
        g=0: Approach red object (maximize red detection)
        g=1: Push red towards green area quickly without losing object
        """
        green_bands = state[8:13]  # 5 green vertical bands
        red_grid = state[13:38].reshape(5, 5)  # 5x5 red grid
        red_total = np.sum(red_grid)
        
        # Weight matrix prioritizing lower-middle square [4, 2]
        # Higher weights near target position, decreasing with distance
        weight_matrix = np.array([
            [0, 0, 1, 0, 0],
            [0, 1, 2, 1, 0],
            [1, 2, 4, 2, 1],
            [2, 4, 6, 4, 2],
            [4, 6, 10, 6, 4]
        ])
        
        # Determine phase based on red detection in high-weight positions (10 and 6)
        # Weight 10: [4,2], Weight 6: [3,2], [4,1], [4,3]
        high_weight_red = red_grid[4, 2] + red_grid[3, 2] + red_grid[4, 1] + red_grid[4, 3]
        g = 1 if high_weight_red > 1.0 else 0
        
        if g == 0:
            # Phase 1: Approach red object
            reward = 5.0 * red_total
            reward += 3.0 * -1 * (action[0] + action[1])  # High reward for forward motion
            reward += 2.0 * action[0] * action[1]  # Bonus for aligned wheels (discourage turning)
        else:
            # Phase 2: Push towards green while positioning red in lower-middle
            # Green detection reward (prioritize middle band)
            green_bonus = green_bands[0] + 4*green_bands[1] + 10*green_bands[2] + 4*green_bands[3] + green_bands[4]
            reward = 3.0 * green_bonus
            
            # Red positioning reward (weighted by position)
            red_position_reward = np.sum(weight_matrix * red_grid)
            reward += 2.0 * red_position_reward
            
            # High reward for going fast towards green
            forward_speed = action[0] + action[1]
            reward += 5.0 * max(0, forward_speed)
            reward += 2.0 * action[0] * action[1]  # Bonus for aligned wheels
        
        # Penalties
        if collision:
            reward -= 2.0
        reward -= 0.1 * np.mean(state[:8])
        
        return float(reward / 10.0)

    @staticmethod
    def test_env(mode: str = "--simulation", actions: list = None) -> None:
        """Run a predefined action sequence and print rewards to terminal.

        Usage: import and call `test_actions()` or run this file as a script.
        """
        from robobo_interface import SimulationRobobo, HardwareRobobo

        if mode == "--hardware":
            rob = HardwareRobobo(camera=True)
        else:
            rob = SimulationRobobo()

        env = RoboboIREnv(rob=rob)
        obs, _ = env.reset()

        if actions is None:
            actions = [0, 3, 4, 1, 2, 5]

        print("Running test action sequence:")
        for i, a in enumerate(actions):
            next_obs, reward, done, truncated, info = env.step(int(a))
            print(f"Step {i+1}: action={env.actions[int(a)]}  reward={reward:.3f}")
            if done:
                print("Terminated (collision detected)")
                break

        env.close()
