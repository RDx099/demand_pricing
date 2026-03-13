"""
models/pricing_engine/reinforcement_pricing.py
===============================================
Proximal Policy Optimization (PPO) reinforcement learning pricing agent.
Uses a custom OpenAI Gymnasium market environment that simulates Indian retail
demand dynamics including festival spikes, competitor responses, and inventory.
"""

import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger("pricing.rl")
ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ── Market Environment ────────────────────────────────────────────────────────

class IndianMarketEnv:
    """
    Custom Gymnasium-compatible environment simulating an Indian retail market.

    State Space (8 dimensions)
    --------------------------
    0: normalised_demand_forecast    [0, 1]
    1: normalised_current_price      [0, 1]
    2: normalised_competitor_price   [0, 1]
    3: stock_level_ratio             [0, 1] clipped
    4: day_of_week_sin               [-1, 1]
    5: festival_intensity            [0, 1]
    6: is_cricket_match              {0, 1}
    7: rainfall_normalised           [0, 1]

    Action Space (11 discrete actions)
    ------------------------------------
    0: -10%, 1: -8%, 2: -6%, 3: -4%, 4: -2%
    5:   0%  (hold)
    6:  +2%, 7: +4%, 8: +6%, 9: +8%, 10: +10%

    Reward Function
    ---------------
    r = revenue - stockout_penalty - churn_penalty - competitor_loss_penalty
    """

    metadata = {"render_modes": ["human"]}
    N_ACTIONS    = 11
    N_OBS        = 8
    PRICE_STEPS  = np.linspace(-0.10, 0.10, 11)   # -10% to +10%

    def __init__(
        self,
        city: str = "Mumbai",
        category_id: str = "fmcg",
        base_demand: float = 1000.0,
        base_price: float = 500.0,
        episode_length: int = 90,
        seed: int = 42,
        use_synthetic_scenarios: bool = True,
    ):
        self.city              = city
        self.category_id       = category_id
        self.base_demand       = base_demand
        self.base_price        = base_price
        self.episode_length    = episode_length
        self.rng               = np.random.default_rng(seed)
        self.use_synthetic     = use_synthetic_scenarios
        self.cfg               = load_config()
        self.rl_cfg            = self.cfg["pricing"]["rl_agent"]
        self._step             = 0
        self._current_price    = base_price
        self._stock            = base_demand * 7  # ~1 week buffer

        # Build Gymnasium spaces
        try:
            import gymnasium as gym
            self.observation_space = gym.spaces.Box(
                low=-1.0, high=2.0, shape=(self.N_OBS,), dtype=np.float32,
            )
            self.action_space = gym.spaces.Discrete(self.N_ACTIONS)
        except ImportError:
            logger.warning("gymnasium not installed; spaces not registered.")

    # ── Episode state ─────────────────────────────────────────────────────────

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._step          = 0
        self._current_price = self.base_price
        self._stock         = self.base_demand * 7
        self._history       = []

        # Randomly inject a scenario for this episode
        self._scenario = self._sample_scenario() if self.use_synthetic else None
        obs = self._get_obs()
        return obs, {}

    def _sample_scenario(self) -> Optional[dict]:
        """Randomly select a scenario that might activate during the episode."""
        scenarios = [
            {"type": "diwali",        "p": 0.12, "intensity": self.rng.uniform(0.5, 1.5)},
            {"type": "ipl",           "p": 0.20, "intensity": self.rng.uniform(0.3, 1.0)},
            {"type": "monsoon",       "p": 0.15, "intensity": self.rng.uniform(0.5, 1.0)},
            {"type": "sale_event",    "p": 0.10, "intensity": self.rng.uniform(0.8, 1.2)},
            {"type": "supply_shock",  "p": 0.05, "intensity": self.rng.uniform(0.5, 1.0)},
            {"type": "none",          "p": 0.38, "intensity": 0.0},
        ]
        types = [s["type"] for s in scenarios]
        probs = [s["p"] for s in scenarios]
        chosen_type = self.rng.choice(types, p=probs)
        chosen = next(s for s in scenarios if s["type"] == chosen_type)

        if chosen_type == "none":
            return None

        # Random trigger step within episode
        trigger_step = int(self.rng.integers(5, self.episode_length - 20))
        return {"type": chosen_type, "trigger": trigger_step,
                "intensity": chosen["intensity"],
                "duration": int(self.rng.integers(3, 30))}

    def _scenario_multiplier(self) -> Tuple[float, float, float, bool]:
        """
        Returns (demand_mult, price_pressure, rainfall, is_festival) based on
        current scenario and step.
        """
        if self._scenario is None:
            return 1.0, 0.0, 0.0, False

        t = self._scenario["type"]
        trigger  = self._scenario["trigger"]
        duration = self._scenario["duration"]
        intensity = self._scenario["intensity"]

        if not (trigger <= self._step <= trigger + duration):
            return 1.0, 0.0, 0.0, False

        progress = (self._step - trigger) / max(duration, 1)
        bell     = np.exp(-4 * (progress - 0.4) ** 2)  # peaks at 40% through

        if t == "diwali":
            return 1.0 + 2.0 * bell * intensity, 0.10 * bell, 0.0, True
        elif t == "ipl":
            return 1.0 + 1.5 * bell * intensity, 0.12 * bell, 0.0, False
        elif t == "monsoon":
            return 1.2 + 0.5 * intensity, 0.08, float(self.rng.uniform(20, 80)), False
        elif t == "sale_event":
            return 1.0 + 3.0 * bell * intensity, -0.30 * bell, 0.0, False
        elif t == "supply_shock":
            return 0.3, 0.20, 0.0, False
        return 1.0, 0.0, 0.0, False

    def _get_obs(self) -> np.ndarray:
        demand_mult, price_pressure, rainfall, is_festival = self._scenario_multiplier()
        competitor_price = self.base_price * (1.0 + self.rng.normal(0, 0.05) + price_pressure)
        demand_fc = self.base_demand * demand_mult * (1 + self.rng.normal(0, 0.05))

        day = self._step % 7
        rain_norm = np.clip(rainfall / 100, 0, 1)
        stock_ratio = np.clip(self._stock / (self.base_demand * 7), 0, 2)

        obs = np.array([
            np.clip(demand_fc / (self.base_demand * 3), 0, 1),
            np.clip((self._current_price - self.base_price * 0.7) / (self.base_price * 0.6), 0, 1),
            np.clip((competitor_price - self.base_price * 0.7) / (self.base_price * 0.6), 0, 1),
            np.clip(stock_ratio / 2, 0, 1),
            np.sin(2 * np.pi * day / 7),
            float(is_festival) * self._scenario["intensity"] if self._scenario else 0.0,
            float(self._scenario is not None and self._scenario["type"] == "ipl"
                  and self._scenario["trigger"] <= self._step),
            rain_norm,
        ], dtype=np.float32)

        self._last_demand_fc = demand_fc
        self._last_competitor_price = competitor_price
        return obs

    # ── Step ──────────────────────────────────────────────────────────────────

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        price_change = self.PRICE_STEPS[action]
        new_price    = self._current_price * (1 + price_change)

        # Apply guard rails
        min_p = self.base_price * 0.75
        max_p = self.base_price * 1.40
        new_price = np.clip(new_price, min_p, max_p)

        # Realise demand with price elasticity
        cat_cfgs = {c["id"]: c for c in self.cfg["product_categories"]}
        elasticity = cat_cfgs.get(self.category_id, {}).get("base_elasticity", -1.0)
        price_ratio = new_price / self._current_price
        demand_adj  = price_ratio ** elasticity  # price effect on demand
        realised_demand = max(0, self._last_demand_fc * demand_adj
                              * (1 + self.rng.normal(0, 0.08)))

        # Stock dynamics
        fulfilled = min(realised_demand, self._stock)
        stockout  = realised_demand > self._stock
        self._stock -= fulfilled
        self._stock += self.base_demand * 1.1  # daily restock
        self._stock  = max(0, self._stock)

        # Revenue
        revenue = fulfilled * new_price

        # Reward components
        stockout_penalty   = self.rl_cfg["stockout_penalty"] if stockout else 0.0
        churn_penalty      = self.rl_cfg["churn_penalty"] if price_change > 0.06 else 0.0
        competitor_penalty = (
            -5.0 if new_price > self._last_competitor_price * 1.15 else 0.0
        )

        reward = (revenue / (self.base_demand * self.base_price)) * 10  # normalise
        reward += stockout_penalty + churn_penalty + competitor_penalty

        # Record
        self._current_price = new_price
        self._step         += 1
        done = self._step >= self.episode_length

        info = {
            "revenue":          revenue,
            "realised_demand":  realised_demand,
            "stockout":         stockout,
            "price":            new_price,
            "price_change_pct": price_change * 100,
        }
        self._history.append(info)

        obs = self._get_obs()
        return obs, float(reward), done, False, info

    def render(self, mode: str = "human"):
        if self._history:
            last = self._history[-1]
            print(f"Step {self._step:3d} | Price: ₹{last['price']:.0f} "
                  f"({last['price_change_pct']:+.1f}%) | "
                  f"Demand: {last['realised_demand']:.0f} | "
                  f"Revenue: ₹{last['revenue']:.0f} | "
                  f"Stockout: {last['stockout']}")


# ── RL Agent (PPO wrapper) ─────────────────────────────────────────────────────

class RLPricingAgent:
    """
    Thin wrapper around stable-baselines3 PPO for the IndianMarketEnv.
    """

    def __init__(
        self,
        city: str = "Mumbai",
        category_id: str = "fmcg",
        env: Optional[IndianMarketEnv] = None,
    ):
        self.city        = city
        self.category_id = category_id
        self.cfg         = load_config()
        self.rl_cfg      = self.cfg["pricing"]["rl_agent"]

        if env is None:
            self.env = IndianMarketEnv(city=city, category_id=category_id)
        else:
            self.env = env

        self.model_ = None

    def train(self, total_timesteps: Optional[int] = None) -> "RLPricingAgent":
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_checker import check_env

        n_steps = total_timesteps or self.rl_cfg["total_timesteps"]
        logger.info("Training PPO agent | city=%s category=%s timesteps=%d",
                    self.city, self.category_id, n_steps)

        try:
            check_env(self.env, warn=True)
        except Exception as e:
            logger.debug("Env check warning: %s", e)

        self.model_ = PPO(
            "MlpPolicy",
            self.env,
            learning_rate=self.rl_cfg["learning_rate"],
            n_steps=self.rl_cfg["n_steps"],
            batch_size=self.rl_cfg["batch_size"],
            n_epochs=self.rl_cfg["n_epochs"],
            gamma=self.rl_cfg["gamma"],
            clip_range=self.rl_cfg["clip_range"],
            verbose=0,
        )
        self.model_.learn(total_timesteps=n_steps)
        logger.info("PPO training complete.")
        return self

    def predict_action(self, obs: np.ndarray) -> Tuple[int, dict]:
        """
        Given an observation, return (action_index, info_dict).
        """
        if self.model_ is None:
            raise RuntimeError("Agent not trained. Call train() first.")
        action, _ = self.model_.predict(obs, deterministic=True)
        price_change_pct = IndianMarketEnv.PRICE_STEPS[int(action)] * 100
        return int(action), {"price_change_pct": price_change_pct}

    def evaluate(self, n_episodes: int = 10) -> dict:
        """Run n evaluation episodes and return mean rewards and KPIs."""
        rewards, revenues, stockouts = [], [], []
        for ep in range(n_episodes):
            obs, _ = self.env.reset()
            ep_reward = 0
            done = False
            while not done:
                action, _ = self.predict_action(obs)
                obs, reward, done, _, info = self.env.step(action)
                ep_reward += reward
                revenues.append(info["revenue"])
                stockouts.append(int(info["stockout"]))
            rewards.append(ep_reward)

        return {
            "mean_episode_reward": round(float(np.mean(rewards)), 4),
            "std_episode_reward":  round(float(np.std(rewards)), 4),
            "mean_daily_revenue":  round(float(np.mean(revenues)), 2),
            "stockout_rate_pct":   round(float(np.mean(stockouts)) * 100, 2),
            "n_episodes":          n_episodes,
        }

    def save(self, path: Optional[str] = None) -> str:
        if self.model_ is None:
            raise RuntimeError("No trained agent to save.")
        if path is None:
            artifact_dir = ROOT / self.cfg["data"]["model_artifacts_dir"] / "rl_pricing"
            artifact_dir.mkdir(parents=True, exist_ok=True)
            path = str(artifact_dir / f"ppo_{self.city}_{self.category_id}")
        self.model_.save(path)
        logger.info("RL agent saved → %s.zip", path)
        return path

    @classmethod
    def load(cls, path: str, city: str, category_id: str) -> "RLPricingAgent":
        from stable_baselines3 import PPO
        obj = cls(city=city, category_id=category_id)
        obj.model_ = PPO.load(path, env=obj.env)
        logger.info("RL agent loaded ← %s", path)
        return obj


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== RL Pricing Agent Demo (short training) ===")
    env   = IndianMarketEnv(city="Mumbai", category_id="food_delivery", episode_length=90)
    agent = RLPricingAgent(city="Mumbai", category_id="food_delivery", env=env)

    print("Training for 10,000 timesteps (demo)...")
    agent.train(total_timesteps=10_000)

    print("\nEvaluating (5 episodes)...")
    metrics = agent.evaluate(n_episodes=5)
    print("RL Evaluation Metrics:")
    for k, v in metrics.items():
        print(f"  {k:<30} {v}")

    print("\nRunning one episode with rendering...")
    obs, _ = env.reset()
    for _ in range(5):
        action, info = agent.predict_action(obs)
        obs, reward, done, _, step_info = env.step(action)
        env.render()
        if done:
            break
