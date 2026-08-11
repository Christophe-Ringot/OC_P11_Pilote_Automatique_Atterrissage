from pydantic import BaseModel, Field


class PlayRequest(BaseModel):
    observation: list[float] = Field(min_length=8, max_length=8)


class PlayResponse(BaseModel):
    action: int
    action_name: str
    action_probabilities: list[float]


class EpisodeRequest(BaseModel):
    seed: int | None = None


class EpisodeSummary(BaseModel):
    episode_id: int
    created_at: str
    source: str
    total_reward: float
    length: int


class EpisodeResponse(EpisodeSummary):
    action_counts: dict[str, int]
    gif_url: str


class Step(BaseModel):
    step_idx: int
    observation: list[float]
    action: int
    reward: float


class EpisodeDetail(EpisodeSummary):
    steps: list[Step]


class EvaluateRequest(BaseModel):
    n_episodes: int = Field(default=20, ge=1, le=100)


class EvaluateResponse(BaseModel):
    mean_reward: float
    std_reward: float
    n_episodes: int


class StatsSummary(BaseModel):
    n_episodes: int
    mean_reward: float
    std_reward: float
    success_rate_pct: float
    rewards_by_episode: list[dict]
    action_names: dict[int, str]
    circumstance_action_counts: dict[str, dict[str, int]]
