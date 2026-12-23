"""SQLite tables."""
from datetime import date, datetime

from sqlmodel import Field, SQLModel


class Bar(SQLModel, table=True):
    """One completed daily session. The key makes duplicate days impossible."""
    symbol: str = Field(primary_key=True)
    day: date = Field(primary_key=True)
    # NULL when the provider listed the session without prices.
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    volume: float | None


class Refresh(SQLModel, table=True):
    """When a symbol's bars were last downloaded."""
    symbol: str = Field(primary_key=True)
    fetched_at: datetime


class Forecast(SQLModel, table=True):
    """One forecast. The key makes repeated requests for the same origin idempotent.

    The return is stored, not only a price, so a later split cannot corrupt its score.
    """
    symbol: str = Field(primary_key=True)
    origin: date = Field(primary_key=True)
    horizon: int = Field(primary_key=True)
    model_id: str = Field(primary_key=True)
    log_return: float
