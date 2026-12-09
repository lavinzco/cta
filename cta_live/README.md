# Lighter CTA V1.2-B 实盘与对账执行框架

## 策略契约（V1.2-B 冻结参数）
- **双速等权通道**：`Sleeve_60` (`dc_len=60, atr_len=20, k=3.0`) + `Sleeve_100` (`dc_len=100, atr_len=20, k=3.0`)，每 4H 收盘合并净目标仓位由对账器统一轧差执行。
- **标的池**：每周动态刷新纯加密永续白名单（点差 < 5 bps、$1,000 吃单滑点 < 8 bps、上市满 60 天）；跌出白名单的已有持仓切为 `reduce_only` 只平不开。
- **方向与主次分层**：
  - 主流核心（`BTC/ETH/SOL`）：多空双向、单笔风险 `1.5%`、单币上限 `35%`（极端负费率拦截开空）。
  - 山寨卫星（其余纯加密）：纯多（`alt_short_scale=0.0`）、单笔风险 `0.6%`（`0.40x`）、单币上限 `20%`、单通道山寨并发上限 `4` 币、单通道山寨合计杠杆上限 `0.65x`。
- **组合风控**：单通道总并发上限 `8` 币、开仓杠杆上限 `1.80x`、漂移超过 `2.00x` 自动等比缩回 `1.80x`。
- **代码级硬熔断**：净值回撤 `>= 35%` 仓位减半（回撤修复至 `<= 20%` 恢复满仓）；回撤 `>= 45%` 强制全平并写入 `HALTED` 停机锁（需人工排查后执行 `--unlock-halt` 解锁）。

## 四步安全落地流程

### 0. 安装依赖与运行离线单测
```bash
cd cta_live
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### 1. 阶段 0：零密钥主网 Dry-Run 冒烟
```bash
python runner.py --once --refresh-universe
```

### 2. 阶段 1：Lighter Testnet 鉴权与实单联调
```bash
# 只读查账自检
LIGHTER_NETWORK=testnet LIGHTER_ACCOUNT_INDEX="<子账户索引>" \
python runner.py --check-account

# Testnet 单次实单对账
LIGHTER_NETWORK=testnet CTA_DRY_RUN=false CONFIRM_LIVE_CTA=YES_I_UNDERSTAND \
LIGHTER_ACCOUNT_INDEX="<子账户索引>" LIGHTER_API_KEY_INDEX="4" \
LIGHTER_API_PRIVATE_KEY="<测试网API私钥>" \
python runner.py --live --once --refresh-universe
```

### 3. 阶段 2 & 3：Docker 守护进程（主网 $300–$500 灰度 -> $2,500 全额）
```bash
cp .env.example .env
# 在 .env 中填入密钥与告警配置，灰度确认无误后再放开实盘开关
docker compose up -d --build
docker compose logs -f
```

## 未来扩展积分 Perp DEX
核心策略状态机（`core/strategy_v12.py`）、SQLite 账本（`storage.py`）与对账引擎（`core/reconciler.py`）均与交易所彻底解耦。后续接入其他 CLOB Perp DEX 时，仅需实现 `adapters/base.py` 中的 `PerpDexAdapter` 协议并新增 `adapters/<venue>.py` 即可复用。
