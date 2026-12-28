# -*- coding: utf-8 -*-
"""B站视频内容质量诊断台 · 网页入口（Flask）。

运行：
    python app.py                 # 启动并自动打开浏览器
    python app.py --no-browser    # 只启动服务，不自动打开浏览器
    python app.py --port 5001     # 换端口（5000 被占用时会自动往后找一个空闲端口）

接口：
    GET /                 网页
    GET /api/meta         默认关键词、档位规则、数据概况、模型评估指标
    GET /api/search?q=    输入 BV 号 → 单条诊断；输入关键词 → 实时抓取并批量诊断
    GET /api/prescreen?   发布前分流：领域 / 标题 / 时长（分钟）/ 计划发布时间 / 形态（可选）
    GET /api/recheck?     发布后回填复判：领域 / 标题 / 时长（秒）/ 发布时间 + 早期互动数据
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import traceback
import webbrowser

from flask import Flask, jsonify, request, send_from_directory

import config as C
from predictor import PredictionError, QualityPredictor
from prescreen import PrescreenError, PrescreenRouter

app = Flask(__name__, static_folder=str(C.STATIC_DIR), static_url_path="")
app.config["JSON_AS_ASCII"] = False
try:
    app.json.ensure_ascii = False
except Exception:
    pass

_predictor: QualityPredictor | None = None
_init_error: str | None = None
try:
    _predictor = QualityPredictor()
except Exception as exc:  # 缺少模型时给出清晰提示，而不是启动即崩溃
    _init_error = str(exc)

_router: PrescreenRouter | None = None
_router_error: str | None = None
try:
    _router = PrescreenRouter()
except Exception as exc:
    _router_error = str(exc)


def get_predictor() -> QualityPredictor:
    if _predictor is None:
        raise PredictionError(
            _init_error or "模型尚未就绪：请先运行 python train.py 训练模型。"
        )
    return _predictor


@app.after_request
def add_headers(resp):
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/")
def index():
    return send_from_directory(str(C.STATIC_DIR), "index.html")


@app.get("/favicon.ico")
def favicon():
    return ("", 204)


@app.get("/api/health")
def health():
    return jsonify({
        "ok": _predictor is not None,
        "default_keyword": C.DEFAULT_KEYWORD,
        "error": _init_error,
    })


def get_router() -> PrescreenRouter:
    if _router is None:
        raise PrescreenError(
            _router_error or "发布前分流模型尚未就绪：请先运行 python prescreen.py train（或重新双击 start.bat）。"
        )
    return _router


@app.get("/api/meta")
def meta():
    try:
        payload = get_predictor().get_meta()
    except PredictionError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503
    if _router is not None:
        payload["prescreen"] = _router.get_meta()
    else:
        payload["prescreen"] = {"available": False, "error": _router_error}
    return jsonify(payload)


@app.get("/api/prescreen")
def prescreen():
    domain = (request.args.get("domain") or "").strip()
    title = (request.args.get("title") or "").strip()
    duration_min = (request.args.get("duration_min") or "").strip()
    publish_at = (request.args.get("publish_at") or "").strip()
    form = (request.args.get("form") or "").strip()
    try:
        return jsonify(get_router().route(domain, title, duration_min, publish_at, form))
    except PrescreenError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 200
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"ok": False, "error": f"发布前分流出现异常：{type(exc).__name__}: {exc}"}), 200


@app.get("/api/recheck")
def recheck():
    args = request.args
    data = {
        "domain": (args.get("domain") or "").strip(),
        "title": (args.get("title") or "").strip(),
        "duration_sec": (args.get("duration_sec") or "").strip(),
        "publish_at": (args.get("publish_at") or "").strip(),
        "play_count": args.get("play"),
        "like_count": args.get("like"),
        "reply_count": args.get("reply"),
        "favorite_count": args.get("favorite"),
        "share_count": args.get("share"),
        "coin_count": args.get("coin"),
        "danmaku_count": args.get("danmaku"),
    }
    prescreen_label = (args.get("prescreen_label") or "").strip()
    try:
        return jsonify(get_predictor().diagnose_draft(data, prescreen_label=prescreen_label))
    except PredictionError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 200
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"ok": False, "error": f"回填复判出现异常：{type(exc).__name__}: {exc}"}), 200


@app.get("/api/search")
def search():
    query = (request.args.get("q") or "").strip()
    if not query:
        return jsonify({"ok": False, "error": "请输入 BV 号或关键词：例如 BV1cgCMzDEoL、美食、数码、健身。"}), 400
    if len(query) > 60:
        return jsonify({"ok": False, "error": "输入太长了：请控制在 60 个字符以内。"}), 400
    refresh = request.args.get("refresh") in ("1", "true", "yes")
    try:
        return jsonify(get_predictor().diagnose(query, force_refresh=refresh))
    except PredictionError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 200
    except Exception as exc:  # 兜底：返回可读错误，同时把堆栈打到终端便于排查
        traceback.print_exc()
        return jsonify({"ok": False, "error": f"诊断过程出现异常：{type(exc).__name__}: {exc}"}), 200


def _pick_port(host: str, preferred: int) -> int:
    """从 preferred 开始找一个没被占用的端口，避免旧进程占着 5000 导致启动失败。"""
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex((host, port)) != 0:
                return port
    return preferred


def main() -> None:
    parser = argparse.ArgumentParser(description="B站视频内容质量诊断台（网页版）")
    parser.add_argument("--host", default=C.WEB_HOST)
    parser.add_argument("--port", type=int, default=C.WEB_PORT)
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    args = parser.parse_args()

    port = _pick_port(args.host, args.port)
    url = f"http://{args.host}:{port}/"
    model_info = "（模型未就绪）"
    if _predictor is not None:
        snapshot = _predictor.artifact
        model_info = (
            f"{snapshot.get('model_name', '')} / 通用：{snapshot.get('generic_model_name', '')} "
            f"| 训练样本 {len(_predictor.full_df)} 条"
        )
    print("=" * 64)
    print("  B站视频内容质量诊断台 · 优质 / 达标 / 待优化")
    print(f"  模型：{model_info}")
    if _predictor is None:
        print(f"  [未就绪] {_init_error}")
    print(f"  默认关键词：{C.DEFAULT_KEYWORD}  （在 config.py 第 14 行修改 DEFAULT_KEYWORD）")
    if port != args.port:
        print(f"  提示：{args.port} 端口被占用，已自动改用 {port}")
    print(f"  访问地址：{url}")
    if _router is not None:
        info = _router.metrics.get("model", {})
        print(
            f"  发布前分流模型：{info.get('algorithm', '')} | 留出准确率 "
            f"{info.get('holdout', {}).get('accuracy', 0) * 100:.1f}%（低置信，仅作分流参考）"
        )
    else:
        print(f"  [发布前分流未就绪] {_router_error}")
    print("  在网页输入框输入 BV 号或关键词，按 Enter 即可出结果；按 Ctrl+C 停止服务。")
    print("=" * 64)
    if not args.no_browser:
        target = f"{url}?run={int(time.time())}"
        threading.Timer(1.0, lambda: webbrowser.open(target)).start()
    app.run(host=args.host, port=port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
