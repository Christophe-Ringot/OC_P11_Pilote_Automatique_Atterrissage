from collections import defaultdict
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from api import model_service, storage
from api.schemas import (
    EpisodeDetail,
    EpisodeRequest,
    EpisodeResponse,
    EpisodeSummary,
    EvaluateRequest,
    EvaluateResponse,
    PlayRequest,
    PlayResponse,
    StatsSummary,
    Step,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage.init_db()
    model_service.load_model()
    yield


app = FastAPI(
    title="Eagle-1 LunarLander API",
    description=(
        "Sert l'agent PPO entraîné (étape 2, retenu après comparaison avec DQN) : "
        "inférence, parties jouées, évaluation, statistiques."
    ),
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_path": str(model_service.MODEL_PATH),
        "model_loaded": model_service._model is not None,
    }


@app.post("/play", response_model=PlayResponse)
def play(request: PlayRequest):
    action, action_probabilities = model_service.predict_action(request.observation)
    return PlayResponse(
        action=action,
        action_name=model_service.ACTION_NAMES[action],
        action_probabilities=action_probabilities,
    )


@app.post("/episodes", response_model=EpisodeResponse)
def create_episode(request: EpisodeRequest):
    result = model_service.play_episode(seed=request.seed)

    episode_id = storage.insert_episode(
        source="gui",
        total_reward=result.total_reward,
        length=result.length,
        action_counts=result.action_counts,
    )
    gif_path = model_service.save_gif(result.frames, episode_id)
    storage.update_gif_path(episode_id, str(gif_path))
    storage.insert_steps(episode_id, result.steps)

    episode = storage.get_episode(episode_id)
    return EpisodeResponse(
        episode_id=episode["episode_id"],
        created_at=episode["created_at"],
        source=episode["source"],
        total_reward=episode["total_reward"],
        length=episode["length"],
        action_counts=episode["action_counts"],
        gif_url=f"/episodes/{episode_id}/gif",
    )


@app.get("/episodes", response_model=list[EpisodeSummary])
def list_episodes(source: str | None = None):
    return [EpisodeSummary(**e) for e in storage.list_episodes(source=source)]


@app.get("/episodes/{episode_id}", response_model=EpisodeDetail)
def get_episode(episode_id: int):
    episode = storage.get_episode(episode_id)
    if episode is None:
        raise HTTPException(status_code=404, detail="Épisode introuvable")
    steps = [Step(**s) for s in storage.get_steps(episode_id)]
    return EpisodeDetail(**episode, steps=steps)


@app.get("/episodes/{episode_id}/gif")
def get_episode_gif(episode_id: int):
    episode = storage.get_episode(episode_id)
    if episode is None or not episode.get("gif_path"):
        raise HTTPException(status_code=404, detail="GIF introuvable pour cet épisode")
    return FileResponse(episode["gif_path"], media_type="image/gif")


@app.post("/evaluate", response_model=EvaluateResponse)
def evaluate(request: EvaluateRequest):
    result = model_service.run_batch(request.n_episodes)
    for reward, length in zip(result.episode_rewards, result.episode_lengths):
        storage.insert_episode(source="batch", total_reward=reward, length=length)
    return EvaluateResponse(
        mean_reward=result.mean_reward,
        std_reward=result.std_reward,
        n_episodes=result.n_episodes,
    )


@app.get("/stats/summary", response_model=StatsSummary)
def stats_summary():
    episodes = storage.list_episodes()
    if not episodes:
        return StatsSummary(
            n_episodes=0,
            mean_reward=0.0,
            std_reward=0.0,
            success_rate_pct=0.0,
            rewards_by_episode=[],
            action_names=model_service.ACTION_NAMES,
            circumstance_action_counts={},
        )

    rewards = np.array([e["total_reward"] for e in episodes])

    circumstance_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for step in storage.get_all_steps_with_source("gui"):
        circumstance = model_service.classify_circumstance(step["observation"])
        action_name = model_service.ACTION_NAMES[step["action"]]
        circumstance_counts[circumstance][action_name] += 1

    return StatsSummary(
        n_episodes=len(episodes),
        mean_reward=float(rewards.mean()),
        std_reward=float(rewards.std()),
        success_rate_pct=float((rewards >= 200).mean() * 100),
        rewards_by_episode=[
            {"episode_id": e["episode_id"], "created_at": e["created_at"], "total_reward": e["total_reward"]}
            for e in episodes
        ],
        action_names=model_service.ACTION_NAMES,
        circumstance_action_counts={k: dict(v) for k, v in circumstance_counts.items()},
    )
