from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class SleevePos:
    sleeve: str
    symbol: str
    qty: float
    entry_px: float
    extreme_px: float
    stop_px: float
    opened_ts_ms: int


class StateStore:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sleeve_positions (
                sleeve TEXT NOT NULL,
                symbol TEXT NOT NULL,
                qty REAL NOT NULL,
                entry_px REAL NOT NULL,
                extreme_px REAL NOT NULL,
                stop_px REAL NOT NULL,
                opened_ts_ms INTEGER NOT NULL,
                PRIMARY KEY (sleeve, symbol)
            );
            CREATE TABLE IF NOT EXISTS universe_cache (
                symbol TEXT PRIMARY KEY,
                market_id INTEGER NOT NULL,
                vol_24h_usd REAL NOT NULL,
                spread_bps REAL NOT NULL,
                max_1k_slip_bps REAL NOT NULL,
                size_decimals INTEGER NOT NULL,
                price_decimals INTEGER NOT NULL,
                min_base_amount REAL NOT NULL,
                min_quote_amount REAL NOT NULL,
                updated_ts_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reconcile_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_ts_ms INTEGER NOT NULL,
                bar_ts_ms INTEGER NOT NULL,
                mode TEXT NOT NULL,
                equity REAL NOT NULL,
                hwm REAL NOT NULL,
                dd_pct REAL NOT NULL,
                cb_state TEXT NOT NULL,
                gross_lev REAL NOT NULL,
                orders_sent INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS order_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                ts_ms INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                qty REAL NOT NULL,
                limit_px REAL NOT NULL,
                reduce_only INTEGER NOT NULL,
                status TEXT NOT NULL,
                detail TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else default

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        self.conn.commit()

    def next_client_order_index(self) -> int:
        cur = int(self.get_meta("client_order_seq", "100000") or "100000")
        nxt = cur + 1
        self.set_meta("client_order_seq", str(nxt))
        return nxt

    def load_sleeve_positions(self) -> dict[str, dict[str, SleevePos]]:
        out: dict[str, dict[str, SleevePos]] = {}
        rows = self.conn.execute("SELECT * FROM sleeve_positions").fetchall()
        for r in rows:
            sp = SleevePos(
                sleeve=r["sleeve"],
                symbol=r["symbol"],
                qty=float(r["qty"]),
                entry_px=float(r["entry_px"]),
                extreme_px=float(r["extreme_px"]),
                stop_px=float(r["stop_px"]),
                opened_ts_ms=int(r["opened_ts_ms"]),
            )
            out.setdefault(sp.sleeve, {})[sp.symbol] = sp
        return out

    def save_sleeve_positions(self, sleeves: dict[str, dict[str, SleevePos]]) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM sleeve_positions")
            rows = [
                (sp.sleeve, sp.symbol, sp.qty, sp.entry_px, sp.extreme_px, sp.stop_px, sp.opened_ts_ms)
                for sym_map in sleeves.values()
                for sp in sym_map.values()
                if abs(sp.qty) > 1e-12
            ]
            if rows:
                self.conn.executemany(
                    "INSERT INTO sleeve_positions "
                    "(sleeve, symbol, qty, entry_px, extreme_px, stop_px, opened_ts_ms) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )

    def save_universe(self, items: list[dict[str, Any]]) -> None:
        now_ms = int(time.time() * 1000)
        with self.conn:
            self.conn.execute("DELETE FROM universe_cache")
            self.conn.executemany(
                "INSERT INTO universe_cache "
                "(symbol, market_id, vol_24h_usd, spread_bps, max_1k_slip_bps, "
                "size_decimals, price_decimals, min_base_amount, min_quote_amount, updated_ts_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        x["symbol"], x["market_id"], x["vol_24h_usd"], x["spread_bps"],
                        x["max_1k_slip_bps"], x["size_decimals"], x["price_decimals"],
                        x["min_base_amount"], x["min_quote_amount"], now_ms,
                    )
                    for x in items
                ],
            )
        self.set_meta("last_universe_ts_ms", str(now_ms))

    def load_universe(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM universe_cache ORDER BY vol_24h_usd DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def log_reconcile_run(
        self,
        bar_ts_ms: int,
        mode: str,
        equity: float,
        hwm: float,
        dd_pct: float,
        cb_state: str,
        gross_lev: float,
        orders_sent: int,
        payload: dict[str, Any],
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO reconcile_runs "
            "(run_ts_ms, bar_ts_ms, mode, equity, hwm, dd_pct, cb_state, gross_lev, orders_sent, payload_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                int(time.time() * 1000), bar_ts_ms, mode, equity, hwm,
                dd_pct, cb_state, gross_lev, orders_sent,
                json.dumps(payload, ensure_ascii=False),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def update_reconcile_orders_sent(self, run_id: int, orders_sent: int) -> None:
        self.conn.execute(
            "UPDATE reconcile_runs SET orders_sent = ? WHERE id = ?",
            (orders_sent, run_id),
        )
        self.conn.commit()

    def log_order(
        self,
        run_id: int,
        symbol: str,
        side: str,
        qty: float,
        limit_px: float,
        reduce_only: bool,
        status: str,
        detail: str,
    ) -> None:
        self.conn.execute(
            "INSERT INTO order_logs "
            "(run_id, ts_ms, symbol, side, qty, limit_px, reduce_only, status, detail) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, int(time.time() * 1000), symbol, side, qty, limit_px, int(reduce_only), status, detail[:500]),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
