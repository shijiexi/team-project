# -*- coding: utf-8 -*-
"""B站公开网页接口的最小客户端：搜索视频、读取视频详情与完整互动数据。

只访问公开的网页接口，不登录、不绕过大模型验证；遇到限流会退避重试。
"""

from __future__ import annotations

import html
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

from config import MAX_RETRIES, REQUEST_TIMEOUT

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
CST = timezone(timedelta(hours=8))
TAG_RE = re.compile(r"<[^>]+>")


class BilibiliError(RuntimeError):
    """接口请求失败（网络异常、限流或返回非 JSON）。"""


def clean_title(text: Any) -> str:
    """去掉搜索接口返回标题里的 <em> 高亮标签。"""
    return html.unescape(TAG_RE.sub("", str(text or ""))).strip()


def normalize_url(url: Any) -> str:
    url = str(url or "").strip()
    if url.startswith("//"):
        return "https:" + url
    if url.startswith("http://"):
        return "https://" + url[len("http://"):]
    return url


def parse_duration(value: Any) -> int:
    """把 '7:39' / '1:02:03' / 459 统一成秒。"""
    if isinstance(value, (int, float)):
        return int(value)
    parts = str(value or "0").split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return 0
    seconds = 0
    for n in nums:
        seconds = seconds * 60 + n
    return seconds


def publish_time(ts: Any) -> str:
    try:
        return datetime.fromtimestamp(int(ts), tz=CST).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return ""


class BilibiliClient:
    """线程安全的轻量客户端：每个线程独立 Session，并共享请求节流。"""

    def __init__(self, min_interval: float = 0.06, timeout: int = REQUEST_TIMEOUT, max_retries: int | None = None):
        self.min_interval = min_interval
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries or MAX_RETRIES))
        self._local = threading.local()
        self._pace_lock = threading.Lock()
        self._next_allowed = 0.0

    # ------------------------------------------------------------------ HTTP
    def _new_session(self) -> requests.Session:
        s = requests.Session()
        s.headers.update({
            "User-Agent": UA,
            "Referer": "https://www.bilibili.com/",
            "Origin": "https://www.bilibili.com",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-CN,zh;q=0.9",
        })
        # 先访问首页，拿到 buvid3 等匿名 Cookie，降低被 412 风控的概率。
        try:
            s.get("https://www.bilibili.com/", timeout=self.timeout)
        except requests.RequestException:
            pass
        return s

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = self._new_session()
            self._local.session = session
        return session

    def _pace(self) -> None:
        with self._pace_lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0:
                time.sleep(wait)
            self._next_allowed = max(now, self._next_allowed) + self.min_interval

    def _get_json(self, url: str, params: dict[str, Any], referer: str | None = None) -> dict[str, Any]:
        last_error = ""
        for attempt in range(1, self.max_retries + 1):
            self._pace()
            try:
                headers = {"Referer": referer} if referer else None
                resp = self._session().get(url, params=params, headers=headers, timeout=self.timeout)
                if resp.status_code in (403, 412, 429, 500, 502, 503, 504):
                    last_error = f"HTTP {resp.status_code}"
                    # 触发风控时丢弃旧 Cookie，下一次重建会话。
                    self._local.session = None
                else:
                    payload = resp.json()
                    code = payload.get("code")
                    if code == 0:
                        return payload
                    # -404 / 62002 等是视频已删除或不可见，不必重试。
                    if code in (-404, 62002, 62004, -400):
                        return payload
                    last_error = f"code={code} message={payload.get('message')}"
                    if code == -412:
                        self._local.session = None
            except (requests.RequestException, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                self._local.session = None
            # 退避重试：给实时诊断设置较短上限，避免某个接口异常拖慢整次回车体验
            time.sleep(min(3.0, (0.5 * attempt + random.uniform(0.1, 0.4)) * attempt))
        raise BilibiliError(f"请求失败（{url}）：{last_error}")

    # ---------------------------------------------------------------- 搜索
    def search_page(
        self,
        keyword: str,
        page: int = 1,
        order: str = "totalrank",
        pubtime_begin_s: int | None = None,
        pubtime_end_s: int | None = None,
    ) -> list[dict[str, Any]]:
        """搜索视频，返回当前页的视频条目列表（每页 20 条）。

        可选按发布时间区间过滤（Unix 秒，闭区间），用于定向补充某段时间的样本。
        """
        params: dict[str, Any] = {
            "search_type": "video",
            "keyword": keyword,
            "page": page,
            "page_size": 20,
            "order": order,
        }
        if pubtime_begin_s is not None:
            params["pubtime_begin_s"] = int(pubtime_begin_s)
        if pubtime_end_s is not None:
            params["pubtime_end_s"] = int(pubtime_end_s)
        payload = self._get_json(
            "https://api.bilibili.com/x/web-interface/search/type",
            params,
        )
        data = payload.get("data") or {}
        result = data.get("result") or []
        if not isinstance(result, list):
            return []
        return [x for x in result if isinstance(x, dict) and x.get("bvid")]

    # ---------------------------------------------------------------- 详情
    def get_video(self, bvid: str) -> dict[str, Any] | None:
        """读取单条视频详情；视频不存在/不可见返回 None。"""
        bvid = str(bvid).strip()
        payload = self._get_json(
            "https://api.bilibili.com/x/web-interface/view",
            {"bvid": bvid},
            referer=f"https://www.bilibili.com/video/{bvid}",
        )
        if payload.get("code") != 0:
            return None
        return payload.get("data") or None

    def get_videos(self, bvids: list[str], workers: int = 4) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
        """并发读取多条视频详情，返回 (成功字典, 失败列表)。"""
        unique = list(dict.fromkeys(str(b).strip() for b in bvids if str(b).strip()))
        ok: dict[str, dict[str, Any]] = {}
        errors: list[dict[str, str]] = []
        if not unique:
            return ok, errors
        workers = max(1, min(workers, len(unique)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {pool.submit(self.get_video, b): b for b in unique}
            for future in as_completed(future_map):
                bvid = future_map[future]
                try:
                    data = future.result()
                    if data:
                        ok[bvid] = data
                except Exception as exc:  # 单条失败不打断整批
                    errors.append({"bvid": bvid, "error": str(exc)[:200]})
        return ok, errors


# ---------------------------------------------------------------- 数据整形
def record_from_view(
    view: dict[str, Any],
    *,
    category: str,
    source_keyword: str,
    search_item: dict[str, Any] | None = None,
    search_order: str = "",
    search_rank: int = 0,
    collected_at: str | None = None,
) -> dict[str, Any]:
    """把视频详情 + 搜索上下文整理成统一的数据行。"""
    stat = view.get("stat") or {}
    owner = view.get("owner") or {}
    bvid = str(view.get("bvid") or (search_item or {}).get("bvid") or "")
    search_item = search_item or {}
    collected_at = collected_at or datetime.now(tz=CST).strftime("%Y-%m-%d %H:%M:%S")
    pubdate = view.get("pubdate") or search_item.get("pubdate") or 0
    return {
        "category": category,
        "source_keyword": source_keyword or category,
        "bvid": bvid,
        "aid": view.get("aid") or search_item.get("aid") or 0,
        "title": clean_title(view.get("title") or search_item.get("title")),
        "author": str(owner.get("name") or search_item.get("author") or "").strip(),
        "author_mid": owner.get("mid") or search_item.get("mid") or 0,
        "source_url": f"https://www.bilibili.com/video/{bvid}",
        "cover_url": normalize_url(view.get("pic") or search_item.get("pic")),
        "description": str(view.get("desc") or "").strip()[:300],
        "search_typename": clean_title(search_item.get("typename") or view.get("tname") or ""),
        "pubdate": int(pubdate or 0),
        "publish_time": publish_time(pubdate),
        "duration_sec": parse_duration(view.get("duration") or search_item.get("duration")),
        "play_count": int(stat.get("view") or 0),
        "like_count": int(stat.get("like") or 0),
        "reply_count": int(stat.get("reply") or 0),
        "favorite_count": int(stat.get("favorite") or 0),
        "coin_count": int(stat.get("coin") or 0),
        "share_count": int(stat.get("share") or 0),
        "danmaku_count": int(stat.get("danmaku") or 0),
        "search_order": search_order,
        "search_rank": int(search_rank or 0),
        "collected_at": collected_at,
    }
