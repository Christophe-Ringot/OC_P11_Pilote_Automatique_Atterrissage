import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
GIFS_DIR = DATA_DIR / "gifs"
DB_PATH = DATA_DIR / "episodes.db"


def init_db() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    GIFS_DIR.mkdir(parents=True, exist_ok=True)
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                total_reward REAL NOT NULL,
                length INTEGER NOT NULL,
                action_counts_json TEXT,
                gif_path TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS steps (
                episode_id INTEGER NOT NULL,
                step_idx INTEGER NOT NULL,
                observation_json TEXT NOT NULL,
                action INTEGER NOT NULL,
                reward REAL NOT NULL,
                FOREIGN KEY (episode_id) REFERENCES episodes (id)
            )
            """
        )


@contextmanager
def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def insert_episode(
    source: str,
    total_reward: float,
    length: int,
    action_counts: dict[str, int] | None = None,
    gif_path: str | None = None,
) -> int:
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO episodes (created_at, source, total_reward, length, action_counts_json, gif_path) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(),
                source,
                total_reward,
                length,
                json.dumps(action_counts or {}),
                gif_path,
            ),
        )
        return cur.lastrowid


def insert_steps(episode_id: int, steps: list[tuple[int, list[float], int, float]]) -> None:
    if not steps:
        return
    with _connect() as conn:
        conn.executemany(
            "INSERT INTO steps (episode_id, step_idx, observation_json, action, reward) VALUES (?, ?, ?, ?, ?)",
            [(episode_id, idx, json.dumps(obs), action, reward) for idx, obs, action, reward in steps],
        )


def update_gif_path(episode_id: int, gif_path: str) -> None:
    with _connect() as conn:
        conn.execute("UPDATE episodes SET gif_path = ? WHERE id = ?", (gif_path, episode_id))


def list_episodes(source: str | None = None) -> list[dict]:
    with _connect() as conn:
        if source:
            rows = conn.execute(
                "SELECT * FROM episodes WHERE source = ? ORDER BY id ASC", (source,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM episodes ORDER BY id ASC").fetchall()
        return [_row_to_episode_summary(row) for row in rows]


def get_episode(episode_id: int) -> dict | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM episodes WHERE id = ?", (episode_id,)).fetchone()
        return _row_to_episode_summary(row) if row else None


def get_steps(episode_id: int) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM steps WHERE episode_id = ? ORDER BY step_idx ASC", (episode_id,)
        ).fetchall()
        return [
            {
                "step_idx": row["step_idx"],
                "observation": json.loads(row["observation_json"]),
                "action": row["action"],
                "reward": row["reward"],
            }
            for row in rows
        ]


def get_all_steps_with_source(source: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT s.observation_json, s.action
            FROM steps s
            JOIN episodes e ON e.id = s.episode_id
            WHERE e.source = ?
            """,
            (source,),
        ).fetchall()
        return [{"observation": json.loads(row["observation_json"]), "action": row["action"]} for row in rows]


def _row_to_episode_summary(row: sqlite3.Row) -> dict:
    return {
        "episode_id": row["id"],
        "created_at": row["created_at"],
        "source": row["source"],
        "total_reward": row["total_reward"],
        "length": row["length"],
        "action_counts": json.loads(row["action_counts_json"]) if row["action_counts_json"] else {},
        "gif_path": row["gif_path"],
    }
