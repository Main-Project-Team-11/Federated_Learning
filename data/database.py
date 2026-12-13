"""
data/database.py
FedMed SQLite Experiment Tracking & Model Registry Database (75% Milestone).

Creates and manages `fedmed_registry.db` with three tables:
  - rounds_history: Global round loss, accuracy, and aggregation metadata
  - client_metrics: Per-hospital client training loss and sample counts
  - model_registry: Versioned global checkpoints, test metrics, and active flag
"""
from contextlib import contextmanager
import os
import pathlib
import sqlite3
from typing import Any, Iterator


DEFAULT_DB_PATH = os.environ.get(
    "FEDMED_DB_PATH",
    str(pathlib.Path(__file__).resolve().parent.parent / "fedmed_registry.db"),
)


@contextmanager
def _db_session(db_path: str) -> Iterator[sqlite3.Connection]:
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Create database tables if they do not already exist."""
    with _db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS rounds_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                round_number INTEGER NOT NULL,
                aggregation_method TEXT NOT NULL DEFAULT 'FedAvg',
                distribution_type TEXT NOT NULL DEFAULT 'IID',
                global_loss REAL NOT NULL,
                global_accuracy REAL NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS client_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                client_id INTEGER NOT NULL,
                round_number INTEGER NOT NULL,
                local_loss REAL NOT NULL,
                sample_count INTEGER NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS model_registry (
                version_id TEXT PRIMARY KEY,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                round_number INTEGER,
                aggregation_method TEXT,
                distribution_type TEXT,
                test_accuracy REAL,
                test_roc_auc REAL,
                test_sensitivity REAL,
                test_specificity REAL,
                checkpoint_path TEXT,
                is_active INTEGER DEFAULT 0
            );
            """
        )


def log_round(
    round_number: int,
    global_loss: float,
    global_accuracy: float,
    aggregation_method: str = "FedAvg",
    distribution_type: str = "IID",
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Insert a global federated round record."""
    init_db(db_path)
    with _db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO rounds_history
                (round_number, aggregation_method, distribution_type, global_loss, global_accuracy)
            VALUES (?, ?, ?, ?, ?)
            """,
            (int(round_number), aggregation_method, distribution_type, float(global_loss), float(global_accuracy)),
        )


def log_client_metric(
    client_id: int,
    round_number: int,
    local_loss: float,
    sample_count: int,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Insert a per-client local training metric record."""
    init_db(db_path)
    with _db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO client_metrics (client_id, round_number, local_loss, sample_count)
            VALUES (?, ?, ?, ?)
            """,
            (int(client_id), int(round_number), float(local_loss), int(sample_count)),
        )


def register_checkpoint(
    version_id: str,
    round_number: int,
    aggregation_method: str,
    distribution_type: str,
    test_accuracy: float,
    test_roc_auc: float,
    test_sensitivity: float,
    test_specificity: float,
    checkpoint_path: str,
    is_active: bool = False,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Register or update a model checkpoint in model_registry."""
    init_db(db_path)
    with _db_session(db_path) as conn:
        if is_active:
            conn.execute("UPDATE model_registry SET is_active = 0")
        conn.execute(
            """
            INSERT INTO model_registry (
                version_id, round_number, aggregation_method, distribution_type,
                test_accuracy, test_roc_auc, test_sensitivity, test_specificity,
                checkpoint_path, is_active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(version_id) DO UPDATE SET
                round_number = excluded.round_number,
                aggregation_method = excluded.aggregation_method,
                distribution_type = excluded.distribution_type,
                test_accuracy = excluded.test_accuracy,
                test_roc_auc = excluded.test_roc_auc,
                test_sensitivity = excluded.test_sensitivity,
                test_specificity = excluded.test_specificity,
                checkpoint_path = excluded.checkpoint_path,
                is_active = excluded.is_active
            """,
            (
                version_id,
                int(round_number),
                aggregation_method,
                distribution_type,
                float(test_accuracy),
                float(test_roc_auc),
                float(test_sensitivity),
                float(test_specificity),
                checkpoint_path,
                1 if is_active else 0,
            ),
        )


def set_active_checkpoint(version_id: str, db_path: str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Mark a registered checkpoint as active (used by rollback engine)."""
    init_db(db_path)
    with _db_session(db_path) as conn:
        row = conn.execute("SELECT * FROM model_registry WHERE version_id = ?", (version_id,)).fetchone()
        if row is None:
            raise KeyError(f"Checkpoint version_id not found: {version_id}")
        conn.execute("UPDATE model_registry SET is_active = 0")
        conn.execute("UPDATE model_registry SET is_active = 1 WHERE version_id = ?", (version_id,))
        updated = conn.execute("SELECT * FROM model_registry WHERE version_id = ?", (version_id,)).fetchone()
        return dict(updated)


def get_active_checkpoint(db_path: str = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Return the currently active model checkpoint metadata, or None."""
    init_db(db_path)
    with _db_session(db_path) as conn:
        row = conn.execute("SELECT * FROM model_registry WHERE is_active = 1 LIMIT 1").fetchone()
        return dict(row) if row is not None else None


def list_checkpoints(db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return all registered checkpoints ordered newest first."""
    init_db(db_path)
    with _db_session(db_path) as conn:
        rows = conn.execute("SELECT * FROM model_registry ORDER BY created_at DESC, rowid DESC").fetchall()
        return [dict(r) for r in rows]


def get_rounds_history(db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return all global round records ordered by round_number."""
    init_db(db_path)
    with _db_session(db_path) as conn:
        rows = conn.execute("SELECT * FROM rounds_history ORDER BY round_number ASC, id ASC").fetchall()
        return [dict(r) for r in rows]


def get_client_metrics(db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return all per-client metric records."""
    init_db(db_path)
    with _db_session(db_path) as conn:
        rows = conn.execute("SELECT * FROM client_metrics ORDER BY round_number ASC, client_id ASC").fetchall()
        return [dict(r) for r in rows]

