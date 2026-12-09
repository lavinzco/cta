from __future__ import annotations

import time
from typing import Any
import httpx

BASE_URL = "https://mainnet.zklighter.elliot.ai"


class WafBlockedError(RuntimeError):
    """连续触发 405 WAF 质询时抛出，提醒外部中止并冷却。"""


class LighterPublicClient:
    def __init__(self, min_interval_sec: float = 1.15, timeout: float = 20.0):
        self.min_interval_sec = min_interval_sec
        self._last_req_ts = 0.0
        self.client = httpx.Client(
            base_url=BASE_URL,
            timeout=timeout,
            headers={
                "Accept": "application/json",
                "User-Agent": "lighter-cta-research/1.0 (+https://mainnet.zklighter.elliot.ai)",
            },
        )

    def get(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        max_retries: int = 5,
    ) -> dict[str, Any]:
        waf_hits = 0
        for attempt in range(max_retries):
            elapsed = time.monotonic() - self._last_req_ts
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)

            self._last_req_ts = time.monotonic()
            try:
                resp = self.client.get(path, params=params)
                code = resp.status_code

                if code == 400:
                    raise httpx.HTTPStatusError(
                        f"HTTP 400 Bad Request on {path} params={params} body={resp.text[:240]}",
                        request=resp.request,
                        response=resp,
                    )

                if code == 405:
                    waf_hits += 1
                    if waf_hits >= 3:
                        raise WafBlockedError(
                            f"连续 {waf_hits} 次触发 HTTP 405 (WAF 拦截): {path}，请冷却数分钟后用 --skip-existing 续跑"
                        )
                    cooldown = 60.0 * waf_hits
                    print(f"[WARN] HTTP 405 WAF challenge on {path}, cooling down {cooldown:.0f}s...")
                    time.sleep(cooldown)
                    continue

                if code == 429 or code >= 500:
                    retry_after = resp.headers.get("Retry-After")
                    wait = float(retry_after) if retry_after and retry_after.isdigit() else min(45.0, 2.5 ** (attempt + 1))
                    print(f"[WARN] HTTP {code} on {path}, retry {attempt + 1}/{max_retries} in {wait:.1f}s...")
                    time.sleep(wait)
                    continue

                resp.raise_for_status()
                return resp.json()
            except WafBlockedError:
                raise
            except httpx.HTTPStatusError:
                raise
            except httpx.HTTPError as exc:
                if attempt == max_retries - 1:
                    raise
                wait = min(30.0, 2.0 ** (attempt + 1))
                print(f"[WARN] Network error ({exc}), retry {attempt + 1}/{max_retries} in {wait:.1f}s...")
                time.sleep(wait)

        raise RuntimeError(f"Failed GET {path} after {max_retries} retries")

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "LighterPublicClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
