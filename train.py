from stable_baselines3 import PPO
from env.torque_env import TorqueVectorEnv

env = TorqueVectorEnv()

model = PPO("MlpPolicy", env, verbose=1)

model.learn(total_timesteps=10000)

model.save("torque_model")

print("Training completed!")