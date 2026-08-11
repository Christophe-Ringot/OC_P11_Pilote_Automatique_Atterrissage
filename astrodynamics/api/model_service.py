import io
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th
from PIL import Image
from stable_baselines3 import PPO

from api.storage import GIFS_DIR

MODEL_PATH = Path(__file__).parent.parent / "models" / "ppo_lunarlander_tuned_final.zip"
ENV_ID = "LunarLander-v3"

ACTION_NAMES = {
    0: "Ne rien faire",
    1: "Propulseur gauche",
    2: "Propulseur principal",
    3: "Propulseur droit",
}

FRAME_STRIDE = 4 
FRAME_SCALE = 0.5 

_model: PPO | None = None


def load_model() -> PPO:
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")
        _model = PPO.load(MODEL_PATH)
    return _model


def predict_action(observation: list[float]) -> tuple[int, list[float]]:
    model = load_model()
    obs = np.array(observation, dtype=np.float32)

    action, _ = model.predict(obs, deterministic=True)
    action = int(action)

    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    with th.no_grad():
        distribution = model.policy.get_distribution(obs_tensor)
        action_probs = distribution.distribution.probs
    action_probs = action_probs.squeeze(0).tolist()

    return action, action_probs


@dataclass
class EpisodeResult:
    total_reward: float
    length: int
    action_counts: dict[str, int]
    steps: list[tuple[int, list[float], int, float]]
    frames: list[Image.Image] = field(repr=False)


def play_episode(seed: int | None = None) -> EpisodeResult:
    model = load_model()
    env = gym.make(ENV_ID, render_mode="rgb_array")

    obs, _info = env.reset(seed=seed)
    total_reward = 0.0
    action_counts: dict[str, int] = defaultdict(int)
    steps: list[tuple[int, list[float], int, float]] = []
    frames: list[Image.Image] = []

    step_idx = 0
    terminated = truncated = False
    while not terminated and not truncated:
        if step_idx % FRAME_STRIDE == 0:
            frame = env.render()
            img = Image.fromarray(frame)
            if FRAME_SCALE != 1.0:
                img = img.resize((int(img.width * FRAME_SCALE), int(img.height * FRAME_SCALE)))
            frames.append(img)

        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        next_obs, reward, terminated, truncated, _info = env.step(action)

        steps.append((step_idx, obs.tolist(), action, float(reward)))
        action_counts[ACTION_NAMES[action]] += 1
        total_reward += reward

        obs = next_obs
        step_idx += 1

    env.close()

    return EpisodeResult(
        total_reward=total_reward,
        length=step_idx,
        action_counts=dict(action_counts),
        steps=steps,
        frames=frames,
    )


def save_gif(frames: list[Image.Image], episode_id: int) -> Path:
    if not frames:
        raise ValueError("Aucune frame à sauvegarder")
    path = GIFS_DIR / f"{episode_id}.gif"
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=1000 // 30 * FRAME_STRIDE,
        loop=0,
        optimize=True,
    )
    return path


@dataclass
class BatchResult:
    mean_reward: float
    std_reward: float
    n_episodes: int
    episode_rewards: list[float]
    episode_lengths: list[int]


def run_batch(n_episodes: int) -> BatchResult:
    model = load_model()
    env = gym.make(ENV_ID)

    rewards: list[float] = []
    lengths: list[int] = []
    for _ in range(n_episodes):
        obs, _info = env.reset()
        total_reward = 0.0
        length = 0
        terminated = truncated = False
        while not terminated and not truncated:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _info = env.step(int(action))
            total_reward += reward
            length += 1
        rewards.append(total_reward)
        lengths.append(length)

    env.close()

    rewards_arr = np.array(rewards)
    return BatchResult(
        mean_reward=float(rewards_arr.mean()),
        std_reward=float(rewards_arr.std()),
        n_episodes=n_episodes,
        episode_rewards=rewards,
        episode_lengths=lengths,
    )


def classify_circumstance(observation: list[float]) -> str:
    vy = observation[3]
    leg_left, leg_right = observation[6], observation[7]

    if leg_left or leg_right:
        return "Contact au sol"
    if vy < -0.5:
        return "Descente rapide"
    if vy > 0.1:
        return "Ascension"
    return "Descente lente / stationnaire"
