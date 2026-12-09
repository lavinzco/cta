from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from adapters.base import BBO, Candle4H, MarketSpec, OrderResult
from config import RuntimeConfig, StrategyV12BConfig, load_runtime_config
from core.reconciler import execute_reconciliation
from core.strategy_v12 import BarIndicators, compute_indicators, step_v12_portfolio
from storage import SleevePos, StateStore


class DummyAdapter:
    def __init__(self, bbo_map: dict[str, BBO]) -> None:
        self.bbo_map = bbo_map
        self.sent: list[dict] = []

    async def fetch_bbo(self, spec: MarketSpec) -> BBO | None:
        return self.bbo_map.get(spec.symbol)

    async def place_ioc_order(self, spec, side, qty, limit_px, reduce_only, client_order_index) -> OrderResult:
        self.sent.append({
            "symbol": spec.symbol,
            "side": side,
            "qty": qty,
            "limit_px": limit_px,
            "reduce_only": reduce_only,
            "coid": client_order_index,
        })
        return OrderResult(ok=True, status="DRY_RUN", detail="ok")


def _spec(sym: str, mid: int, vol: float = 10_000_000.0) -> MarketSpec:
    return MarketSpec(
        symbol=sym, market_id=mid, vol_24h_usd=vol, spread_bps=1.0, max_1k_slip_bps=1.0,
        size_decimals=4, price_decimals=2, min_base_amount=0.0001, min_quote_amount=10.0,
    )


class TestCTAV12Core(unittest.TestCase):
    def test_triple_live_safety_gate(self):
        with self.assertRaises(RuntimeError):
            load_runtime_config(cli_live=True)

    def test_compute_indicators_strictly_excludes_current_bar_from_donchian(self):
        candles = [
            Candle4H(i * 14400_000, 100.0, 102.0, 98.0, 100.0, 10.0)
            for i in range(105)
        ]
        candles[-1] = Candle4H(104 * 14400_000, 100.0, 125.0, 99.0, 120.0, 50.0)
        ind = compute_indicators(candles, dc_lens=[60, 100], atr_len=20)
        self.assertIsNotNone(ind)
        self.assertAlmostEqual(ind.dc_hi[60], 102.0)
        self.assertAlmostEqual(ind.dc_hi[100], 102.0)
        self.assertGreater(ind.close, ind.dc_hi[60])

    def test_alt_short_blocked_and_alt_caps_enforced(self):
        cfg = StrategyV12BConfig()
        universe = [_spec("BTC", 1, 900e6)] + [_spec(f"ALT{i}", 10 + i, 20e6 - i * 1e6) for i in range(6)]
        indicators = {
            "BTC": BarIndicators(close=90.0, high=92.0, low=89.0, atr=2.0, dc_hi={60: 110.0, 100: 110.0}, dc_lo={60: 95.0, 100: 95.0}),
            "ALT0": BarIndicators(close=8.0, high=9.0, low=7.5, atr=0.3, dc_hi={60: 12.0, 100: 12.0}, dc_lo={60: 9.5, 100: 9.5}),
        }
        for i in range(1, 6):
            indicators[f"ALT{i}"] = BarIndicators(close=12.0, high=12.2, low=11.0, atr=0.2, dc_hi={60: 11.5, 100: 11.5}, dc_lo={60: 9.0, 100: 9.0})

        dec = step_v12_portfolio(
            cfg=cfg, bar_ts_ms=1_000_000, total_equity=2500.0, prev_hwm=2500.0,
            prev_cb_state="NORMAL", prev_sleeves={}, universe_ranked=universe,
            indicators=indicators, funding_means={"BTC": (0.00001, 0.00001)},
        )
        self.assertLess(dec.net_targets.get("BTC", 0.0), 0.0)
        self.assertNotIn("ALT0", dec.net_targets)
        for sname in ("S60", "S100"):
            alt_cnt = sum(1 for sym in dec.new_sleeves[sname] if sym != "BTC")
            self.assertLessEqual(alt_cnt, cfg.max_alt_positions)

    def test_circuit_breaker_half_and_halt(self):
        cfg = StrategyV12BConfig()
        prev = {
            "S60": {"BTC": SleevePos("S60", "BTC", 0.02, 50000.0, 50000.0, 45000.0, 1)},
            "S100": {"BTC": SleevePos("S100", "BTC", 0.02, 50000.0, 50000.0, 45000.0, 1)},
        }
        # atr=1000 -> 吊灯止损线 = 50000 - 3*1000 = 47000 < close 48000，仅测熔断不触发止损
        ind = {"BTC": BarIndicators(close=48000.0, high=49000.0, low=47500.0, atr=1000.0, dc_hi={60: 52000.0, 100: 52000.0}, dc_lo={60: 44000.0, 100: 44000.0})}
        d_half = step_v12_portfolio(cfg, 2, 1600.0, 2500.0, "NORMAL", prev, [_spec("BTC", 1)], ind, {})
        self.assertEqual(d_half.cb_state, "HALF")
        self.assertAlmostEqual(d_half.net_targets["BTC"], 0.02)

        d_halt = step_v12_portfolio(cfg, 3, 1350.0, 2500.0, "HALF", d_half.new_sleeves, [_spec("BTC", 1)], ind, {})
        self.assertEqual(d_halt.cb_state, "HALTED")
        self.assertEqual(d_halt.net_targets, {})

    def test_reconciler_reduce_before_open_and_sqlite_persistence(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "state.sqlite3"
            store = StateStore(db)
            rt = RuntimeConfig(
                venue="lighter", network="mainnet", dry_run=True, paper_equity_usd=2500.0,
                db_path=db, lighter_account_index=None, lighter_api_key_index=None, lighter_api_private_key="",
            )
            specs = {"BTC": _spec("BTC", 1), "ETH": _spec("ETH", 0)}
            adapter = DummyAdapter({"BTC": BBO(99990.0, 100010.0), "ETH": BBO(2999.0, 3001.0)})
            run_id = store.log_reconcile_run(1000, "DRY_RUN", 2500.0, 2500.0, 0.0, "NORMAL", 0.5, 0, {})
            orders = asyncio.run(
                execute_reconciliation(
                    adapter=adapter, store=store, rt=rt, run_id=run_id,
                    net_targets={"ETH": 0.2}, exchange_positions={"BTC": 0.01}, specs=specs,
                )
            )
            self.assertEqual(len(orders), 2)
            self.assertEqual(adapter.sent[0]["symbol"], "BTC")
            self.assertTrue(adapter.sent[0]["reduce_only"])
            self.assertEqual(adapter.sent[1]["symbol"], "ETH")
            self.assertFalse(adapter.sent[1]["reduce_only"])
            store.update_reconcile_orders_sent(run_id, len(orders))
            row = store.conn.execute("SELECT orders_sent FROM reconcile_runs WHERE id = ?", (run_id,)).fetchone()
            self.assertEqual(row["orders_sent"], 2)
            store.close()


if __name__ == "__main__":
    unittest.main()
