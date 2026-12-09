from __future__ import annotations

import copy
import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl


def load_v1_module():
    path = Path(__file__).parent / "03_backtest_cta_v1.py"
    spec = importlib.util.spec_from_file_location("cta_v1", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"未找到 {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def eval_curve(eq: np.ndarray, initial_capital: float, bars_per_year: float) -> dict:
    rets = np.diff(eq) / np.maximum(eq[:-1], 1e-9)
    tot_ret = eq[-1] / initial_capital - 1.0
    years = max(len(eq) / bars_per_year, 1e-6)
    cagr = (eq[-1] / initial_capital) ** (1.0 / years) - 1.0 if eq[-1] > 0 else -1.0
    sd = float(np.std(rets, ddof=1)) if rets.size > 1 else 0.0
    sr = (float(np.mean(rets)) / sd * math.sqrt(bars_per_year)) if sd > 1e-12 else 0.0
    mdd = float(np.max(1.0 - eq / np.maximum(np.maximum.accumulate(eq), 1e-9)))
    return {"tot_ret%": round(tot_ret * 100.0, 2), "cagr%": round(cagr * 100.0, 2), "sharpe": round(sr, 2), "max_dd%": round(mdd * 100.0, 2), "calmar": round(cagr / mdd, 2) if mdd > 1e-6 else 0.0}


def run_sleeve_blend(v1, md, cfgs: list, start_idx=None, end_idx=None) -> dict:
    total_cap = cfgs[0].initial_capital
    sub_cap = total_cap / len(cfgs)
    sub_res = [v1.run_backtest(md, replace(c, initial_capital=sub_cap), start_idx=start_idx, end_idx=end_idx) for c in cfgs]
    eq = np.sum([r["eq_curve"] for r in sub_res], axis=0)
    return {**eval_curve(eq, total_cap, v1.BARS_PER_YEAR_4H), "trades": sum(r["trades"] for r in sub_res), "eq_curve": eq}


def main() -> None:
    v1 = load_v1_module()
    md = v1.load_market_data()
    base = v1.CTAConfig(initial_capital=2500.0, alt_short_scale=0.0, risk_per_trade=0.015)
    r = run_sleeve_blend(v1, md, [replace(base, dc_len=60), replace(base, dc_len=100)])
    print("B1 (N60+N100, altS=0, r=1.5%):", {k: v for k, v in r.items() if k != "eq_curve"})


if __name__ == "__main__":
    main()
