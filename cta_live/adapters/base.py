from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class MarketSpec:
    symbol: str
    market_id: int
    vol_24h_usd: float
    spread_bps: float
    max_1k_slip_bps: float
    size_decimals: int
    price_decimals: int
    min_base_amount: float
    min_quote_amount: float


@dataclass(frozen=True)
class Candle4H:
    ts_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class BBO:
    best_bid: float
    best_ask: float

    @property
    def mid(self) -> float:
        return 0.5 * (self.best_bid + self.best_ask)


@dataclass(frozen=True)
class AccountState:
    equity_usd: float
    positions: dict[str, float]            # symbol -> signed base qty (+long / -short)
    is_paper: bool = False


@dataclass(frozen=True)
class OrderResult:
    ok: bool
    status: str                            # "DRY_RUN" | "SUBMITTED" | "ERROR"
    detail: str


class PerpDexAdapter(Protocol):
    """未来接入新积分 Perp DEX 时，只需实现此异步协议。"""

    async def connect(self) -> None: ...
    async def close(self) -> None: ...
    async def discover_universe(self) -> list[MarketSpec]: ...
    async def fetch_market_specs_by_symbols(self, symbols: list[str]) -> dict[str, MarketSpec]: ...
    async def fetch_closed_candles_4h(self, spec: MarketSpec, end_closed_ts_ms: int, limit: int = 150) -> list[Candle4H]: ...
    async def fetch_funding_means(self, spec: MarketSpec, end_ts_ms: int) -> tuple[float, float]: ...
    async def fetch_bbo(self, spec: MarketSpec) -> BBO | None: ...
    async def get_account_state(self, id_to_symbol: dict[int, str], fallback_positions: dict[str, float]) -> AccountState: ...
    async def place_ioc_order(
        self,
        spec: MarketSpec,
        side: Literal["BUY", "SELL"],
        qty: float,
        limit_px: float,
        reduce_only: bool,
        client_order_index: int,
    ) -> OrderResult: ...
