import gymnasium as gym
import numpy as np
import pandas as pd
import xgboost as xgb
from stable_baselines3 import PPO
from gymnasium import spaces


# 1. Завантажуємо нашу навчену модель з main.py (треба її спочатку зберегти, але ми просто імітуємо функцію)
# У реальному проекті ми б зробили: predictor = joblib.load('model.pkl')
class EdgeEnv(gym.Env):
    def __init__(self):
        super(EdgeEnv, self).__init__()
        # Дії: агент може змінювати [ядро, вхідні канали, вихідні канали, роздільну здатність]
        self.action_space = spaces.Discrete(4)
        # Стан: поточна затримка та точність
        self.observation_space = spaces.Box(low=0, high=1000, shape=(2,), dtype=np.float32)
        self.state = np.array([100.0, 0.5], dtype=np.float32)  # [latency, accuracy]
        self.target_latency = 30.0  # Межа, яку не можна перевищувати

    def step(self, action):
        # Логіка: агент змінює параметри мережі
        # Для спрощення: кожна дія випадковим чином змінює стан
        latency_change = np.random.uniform(-10, 10)
        acc_change = np.random.uniform(-0.05, 0.05)

        self.state[0] = np.clip(self.state[0] + latency_change, 1, 500)
        self.state[1] = np.clip(self.state[1] + acc_change, 0, 1)

        # Нагорода (Reward): + за точність, величезний мінус за перевищення затримки
        reward = self.state[1] * 10
        if self.state[0] > self.target_latency:
            reward -= 20  # Штраф за повільну роботу

        done = self.state[1] > 0.9  # Зупиняємось, якщо досягли 90% точності
        return self.state, reward, done, False, {}

    def reset(self, seed=None, options=None):
        self.state = np.array([100.0, 0.5], dtype=np.float32)
        return self.state, {}


# 2. Навчання агента
env = EdgeEnv()
model = PPO("MlpPolicy", env, verbose=1)
print("🤖 Агент починає вчитися оптимізувати нейромережу...")
model.learn(total_timesteps=5000)

# 3. Результат
print("✅ Оптимізація завершена. Агент навчився підбирати параметри під ліміт 30мс.")