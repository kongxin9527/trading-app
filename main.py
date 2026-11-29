import asyncio
import json
import logging
import os
import time
from collections import deque
from datetime import datetime, timedelta, timezone

import aiohttp
from dotenv import load_dotenv

# ==================== 配置参数 ====================
load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

EXCLUDE_SYMBOLS = {"BTCUSDT", "ETHUSDT"}
ENTRY_24H_CHANGE_PCT = 5.0          # 入池门槛：24h 官方涨幅 > 5%
ALERT_4H_GAIN_PCT = 15.0            # 报警门槛：滚动 4h 涨幅 > 15%
TIMEOUT_SECONDS = 48 * 3600         # 观察池超时清理：48 小时
COOLDOWN_SECONDS = 120 * 60         # 报警静音期：120 分钟
ROLLING_WINDOW_MS = 4 * 3600 * 1000 # 滚动窗口：4 小时（毫秒）

STATE_FILE = "state.json"
REST_BASE_URL = "https://fapi.binance.com"
WS_URL = "wss://fstream.binance.com/ws/!ticker@arr"
BEIJING_TZ = timezone(timedelta(hours=8))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("binance-monitor")


def format_price(price: float) -> str:
    """避免极低价山寨币显示为科学计数法"""
    return f"{price:.10f}".rstrip("0").rstrip(".")


class BinanceAltcoinMonitor:
    def __init__(self):
        self.valid_symbols: set[str] = set()
        # watchlist[symbol] = {"baseline_low": float, "last_active_ts": float}
        self.watchlist: dict[str, dict] = {}
        # cooldowns[symbol] = cooldown_until_timestamp (float)
        self.cooldowns: dict[str, float] = {}
        # windows_4h[symbol] = deque([[minute_ts_ms, min_low_price], ...])
        self.windows_4h: dict[str, deque] = {}

        self.initializing: set[str] = set()
        self.init_retry_after: dict[str, float] = {}
        self.rest_semaphore = asyncio.Semaphore(5)

    # ==================== 状态持久化 ====================
    def load_state(self):
        if not os.path.exists(STATE_FILE):
            return
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            now = time.time()
            self.watchlist = data.get("watchlist", {})
            raw_cooldowns = data.get("cooldowns", {})
            self.cooldowns = {k: v for k, v in raw_cooldowns.items() if v > now}
            logger.info(
                "已从 %s 恢复状态：观察池 %d 个，冷却中 %d 个",
                STATE_FILE,
                len(self.watchlist),
                len(self.cooldowns),
            )
        except Exception as e:
            logger.error("读取状态文件失败，将使用空状态启动: %s", e)

    def save_state(self):
        now = time.time()
        payload = {
            "watchlist": self.watchlist,
            "cooldowns": {k: v for k, v in self.cooldowns.items() if v > now},
        }
        tmp_file = f"{STATE_FILE}.tmp"
        try:
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_file, STATE_FILE)
        except Exception as e:
            logger.error("保存状态文件失败: %s", e)

    # ==================== 币安 REST 接口 ====================
    async def fetch_valid_symbols(self, session: aiohttp.ClientSession):
        url = f"{REST_BASE_URL}/fapi/v1/exchangeInfo"
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                resp.raise_for_status()
                data = await resp.json()
            symbols = {
                s["symbol"]
                for s in data.get("symbols", [])
                if s.get("contractType") == "PERPETUAL"
                and s.get("status") == "TRADING"
                and s.get("quoteAsset") == "USDT"
                and s["symbol"] not in EXCLUDE_SYMBOLS
            }
            if symbols:
                self.valid_symbols = symbols
                logger.info("已更新 U 本位永续合约标的池：共 %d 个山寨币", len(symbols))
        except Exception as e:
            logger.error("获取合约标的列表失败: %s", e)

    async def init_4h_window(self, session: aiohttp.ClientSession, symbol: str):
        """拉取过去 4 小时的 1 分钟 K 线初始化滚动窗口（单次权重仅 2）"""
        if symbol in self.initializing:
            return
        self.initializing.add(symbol)
        url = f"{REST_BASE_URL}/fapi/v1/klines"
        params = {"symbol": symbol, "interval": "1m", "limit": 240}
        try:
            async with self.rest_semaphore:
                async with session.get(
                    url, params=params, timeout=aiohttp.ClientTimeout(total=10)
                ) as resp:
                    resp.raise_for_status()
                    klines = await resp.json()

            if symbol not in self.watchlist:
                return

            dq = deque()
            for k in klines:
                # k[0]: open_time(ms), k[3]: low_price
                dq.append([int(k[0]), float(k[3])])
            self.windows_4h[symbol] = dq
            self.init_retry_after.pop(symbol, None)
        except Exception as e:
            logger.warning("初始化 %s 4h K 线失败，30秒后重试: %s", symbol, e)
            self.init_retry_after[symbol] = time.time() + 30
        finally:
            self.initializing.discard(symbol)

    def update_4h_window(self, symbol: str, now_ms: int, price: float) -> float | None:
        """按分钟聚合实时低点并清理超出 4 小时的过期数据"""
        dq = self.windows_4h.get(symbol)
        if dq is None:
            return None

        cutoff = now_ms - ROLLING_WINDOW_MS
        while dq and dq[0][0] < cutoff:
            dq.popleft()

        current_min_ms = (now_ms // 60000) * 60000
        if dq and dq[-1][0] == current_min_ms:
            if price < dq[-1][1]:
                dq[-1][1] = price
        else:
            dq.append([current_min_ms, price])

        if not dq:
            return None
        return min(item[1] for item in dq)

    # ==================== 电报推送 ====================
    async def send_telegram_alert(
        self,
        session: aiohttp.ClientSession,
        symbol: str,
        price: float,
        gain_4h_pct: float,
    ):
        if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
            logger.warning("未配置电报参数，跳过推送: %s (+%.2f%%)", symbol, gain_4h_pct)
            return

        trigger_time = datetime.now(BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S")
        text = (
            f"币种：{symbol}\n"
            f"当前价格：{format_price(price)}\n"
            f"4h 涨幅：+{gain_4h_pct:.2f}%\n"
            f"触发时间：{trigger_time}"
        )
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text}

        try:
            async with session.post(
                url, json=payload, timeout=aiohttp.ClientTimeout(total=10)
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    logger.error("电报发送失败 (%d): %s", resp.status, body)
                else:
                    logger.info("已发送电报警报: %s | 现价 %s | 4h涨幅 +%.2f%%", symbol, format_price(price), gain_4h_pct)
        except Exception as e:
            logger.error("电报请求异常: %s", e)

    # ==================== 核心行情处理 ====================
    def process_tickers(self, session: aiohttp.ClientSession, tickers: list[dict]):
        now_sec = time.time()
        now_ms = int(now_sec * 1000)
        state_changed = False

        for t in tickers:
            symbol = t.get("s")
            if symbol not in self.valid_symbols:
                continue

            try:
                price = float(t["c"])
                low_24h = float(t["l"])
                change_pct_24h = float(t["P"])
            except (KeyError, ValueError, TypeError):
                continue

            if price <= 0 or low_24h <= 0:
                continue

            if symbol in self.watchlist:
                info = self.watchlist[symbol]

                # 退池条件 1：跌破入池记录的 24h 最低价
                if price < info["baseline_low"]:
                    logger.info(
                        "[退池-跌破低点] %s 现价 %s < 基准低点 %s",
                        symbol,
                        format_price(price),
                        format_price(info["baseline_low"]),
                    )
                    self.watchlist.pop(symbol, None)
                    self.windows_4h.pop(symbol, None)
                    state_changed = True
                    continue

                # 退池条件 2：入池超过 48 小时未触发警报
                if now_sec - info["last_active_ts"] > TIMEOUT_SECONDS:
                    logger.info("[退池-48h超时] %s", symbol)
                    self.watchlist.pop(symbol, None)
                    self.windows_4h.pop(symbol, None)
                    state_changed = True
                    continue

                # 若 4h 窗口尚未初始化，异步拉取 K 线
                if symbol not in self.windows_4h:
                    if symbol not in self.initializing and now_sec >= self.init_retry_after.get(symbol, 0):
                        asyncio.create_task(self.init_4h_window(session, symbol))
                    continue

                # 计算滚动 4h 涨幅
                low_4h = self.update_4h_window(symbol, now_ms, price)
                if low_4h and low_4h > 0:
                    gain_4h_pct = (price - low_4h) / low_4h * 100.0
                    if gain_4h_pct > ALERT_4H_GAIN_PCT:
                        if now_sec >= self.cooldowns.get(symbol, 0):
                            self.cooldowns[symbol] = now_sec + COOLDOWN_SECONDS
                            info["last_active_ts"] = now_sec
                            state_changed = True
                            asyncio.create_task(
                                self.send_telegram_alert(session, symbol, price, gain_4h_pct)
                            )
            else:
                # 入池条件：24h 官方涨幅 > 5%
                if change_pct_24h > ENTRY_24H_CHANGE_PCT:
                    self.watchlist[symbol] = {
                        "baseline_low": low_24h,
                        "last_active_ts": now_sec,
                    }
                    state_changed = True
                    logger.info(
                        "[入池] %s 24h涨幅 +%.2f%% | 基准低点 %s",
                        symbol,
                        change_pct_24h,
                        format_price(low_24h),
                    )
                    asyncio.create_task(self.init_4h_window(session, symbol))

        if state_changed:
            self.save_state()

    # ==================== 后台定时任务与主循环 ====================
    async def periodic_refresh_symbols(self, session: aiohttp.ClientSession):
        """每小时刷新一次有效永续合约列表，自动纳入新上线币种"""
        while True:
            await asyncio.sleep(3600)
            await self.fetch_valid_symbols(session)

    async def run(self):
        if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
            logger.warning("警告：.env 中未检测到 TELEGRAM_BOT_TOKEN 或 TELEGRAM_CHAT_ID")

        self.load_state()

        async with aiohttp.ClientSession() as session:
            # 启动时先拉取合约标的池
            while not self.valid_symbols:
                await self.fetch_valid_symbols(session)
                if not self.valid_symbols:
                    await asyncio.sleep(5)

            # 清理已下架的恢复标的，并为观察池中的币种补拉 4h K 线
            invalid = [s for s in self.watchlist if s not in self.valid_symbols]
            for s in invalid:
                self.watchlist.pop(s, None)
            if invalid:
                self.save_state()

            for s in list(self.watchlist.keys()):
                asyncio.create_task(self.init_4h_window(session, s))

            asyncio.create_task(self.periodic_refresh_symbols(session))

            # WebSocket 断线自动重连循环
            backoff = 2
            while True:
                try:
                    logger.info("正在连接币安期货全市场 WebSocket...")
                    async with session.ws_connect(WS_URL, heartbeat=20) as ws:
                        logger.info("WebSocket 连接成功，开始实时监控。")
                        backoff = 2
                        async for msg in ws:
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                data = json.loads(msg.data)
                                if isinstance(data, list):
                                    self.process_tickers(session, data)
                            elif msg.type in (
                                aiohttp.WSMsgType.CLOSED,
                                aiohttp.WSMsgType.ERROR,
                            ):
                                logger.warning("WebSocket 连接中断: %s", msg.data)
                                break
                except Exception as e:
                    logger.error("WebSocket 异常: %s", e)

                logger.info("%d 秒后重连 WebSocket...", backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)


if __name__ == "__main__":
    try:
        asyncio.run(BinanceAltcoinMonitor().run())
    except KeyboardInterrupt:
        logger.info("程序已手动停止。")
