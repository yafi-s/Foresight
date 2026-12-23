"""SQLite engine and sessions. The file lives in the git-ignored backend/var/ folder."""
import os
from pathlib import Path

from sqlalchemy import event
from sqlmodel import Session, SQLModel, create_engine

DEFAULT_PATH = Path(__file__).resolve().parent / "var" / "foresight.db"


def open_engine(path=None):
    path = Path(path or os.environ.get("FORESIGHT_DB", DEFAULT_PATH))
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def configure(connection, _):
        # WAL lets reads continue during a write. A second writer waits instead of failing.
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=5000")

    import models  # noqa: F401  registers the tables

    SQLModel.metadata.create_all(engine)
    return engine


def session(engine):
    return Session(engine)
