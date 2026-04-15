import gymnasium as gym
from gymnasium import spaces
import numpy as np

class TorqueVectorEnv(gym.Env):
    def __init__(self):
        super(TorqueVectorEnv, self).__init__()

        # State: [speed, steering_angle, yaw_rate]
        self.observation_space = spaces.Box(
            low=np.array([0, -30, -1]),
            high=np.array([150, 30, 1]),
            dtype=np.float32
        )

        # Action: torque distribution (left, right)
        self.action_space = spaces.Box(
            low=np.array([0, 0]),
            high=np.array([200, 200]),
            dtype=np.float32
        )

        self.state = None

    def reset(self, seed=None, options=None):
        self.state = np.array([
            np.random.uniform(20, 100),   # speed
            np.random.uniform(-10, 10),   # steering
            np.random.uniform(-0.2, 0.2)  # yaw
        ])
        return self.state, {}

    def step(self, action):
        speed, steering, yaw = self.state
        left_torque, right_torque = action

        # Difference in torque affects stability
        torque_diff = abs(left_torque - right_torque)

        # Reward: minimize yaw deviation + torque imbalance
        reward = -abs(yaw) - 0.01 * torque_diff

        # Update yaw (simple simulation logic)
        yaw = yaw + (steering * 0.01) - (torque_diff * 0.001)

        self.state = np.array([speed, steering, yaw])

        done = False
        truncated = False

        return self.state, reward, done, truncated, {}

    def render(self):
        speed, steering, yaw = self.state
        print(f"Speed: {speed:.2f} | Steering: {steering:.2f} | Yaw: {yaw:.3f}")