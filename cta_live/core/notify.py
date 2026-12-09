from __future__ import annotations

import logging
import httpx
from config import RuntimeConfig

logger = logging.getLogger("cta.notify")


async def send_alert(rt: RuntimeConfig, title: str, body: str) -> None:
    text = f"**{title}**\n{body}"
    async with httpx.AsyncClient(timeout=10.0) as client:
        if rt.discord_webhook_url:
            try:
                await client.post(rt.discord_webhook_url, json={"content": text[:1900]})
            except Exception as exc:
                logger.warning("Discord 推送失败: %s", exc)
        if rt.telegram_bot_token and rt.telegram_chat_id:
            try:
                url = f"https://api.telegram.org/bot{rt.telegram_bot_token}/sendMessage"
                await client.post(url, json={"chat_id": rt.telegram_chat_id, "text": f"{title}\n{body}"[:3900]})
            except Exception as exc:
                logger.warning("Telegram 推送失败: %s", exc)


async def ping_healthcheck(rt: RuntimeConfig, ok: bool = True) -> None:
    if not rt.healthcheck_url:
        return
    url = rt.healthcheck_url if ok else f"{rt.healthcheck_url.rstrip('/')}/fail"
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            await client.get(url)
    except Exception as exc:
        logger.warning("Healthchecks.io Ping 失败: %s", exc)
