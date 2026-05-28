from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    ticker: str
    date: str


class GraphSnapshotRequest(BaseModel):
    date: str
    tickers: list[str] | None = None


class PortfolioPosition(BaseModel):
    ticker: str
    shares: float = 0.0
    average_cost: float | None = None


class PortfolioPredictRequest(BaseModel):
    as_of_date: str | None = None
    portfolio_positions: list[PortfolioPosition] = Field(default_factory=list)
    candidate_tickers: list[str] = Field(default_factory=list)
