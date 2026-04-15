from stable_baselines3 import PPO
from env.torque_env import TorqueVectorEnv

env = TorqueVectorEnv()

model = PPO.load("torque_model")

obs, _ = env.reset()

for _ in range(10):
    action, _ = model.predict(obs)
    obs, reward, done, truncated, _ = env.step(action)

    env.render()   # 👈 ADD HERE

    print("Action:", action)
    print("Reward:", reward)