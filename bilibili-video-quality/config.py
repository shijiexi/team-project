# -*- coding: utf-8 -*-
"""全局配置：默认关键词、领域、质量三档、特征与路径。

╔══════════════════════════════════════════════════════════════════════╗
║  ★ 换关键词：只改下面第 14 行这一行，保存后双击 start.bat 即可       ║
║    DEFAULT_KEYWORD = "健身"                                          ║
║    可改成：数码 / 游戏 / 美妆 / 健身 / 旅行 / 科普 / 影视解说，      ║
║    也可以写任意词（咖啡、露营、考研…）；输入框里临时换词不用改这里。 ║
╚══════════════════════════════════════════════════════════════════════╝
"""

from pathlib import Path
# ★★★【在这里换关键词】第 14 行，只改下面这一行 ★★★
DEFAULT_KEYWORD = "健身"          # 例如："数码" / "健身" / "科普"

# 网页输入框下方的「示例视频」快捷按钮（分别对应 优质 / 达标 / 待优化，均来自采集数据）
EXAMPLE_BVS = [
    ("优质", "BV1cgCMzDEoL"),     # 数码 · 互动质量 91.6 分
    ("达标", "BV1bQULzYEcK"),     # 美食 · 互动质量 39.9 分
    ("待优化", "BV1X6UizhEfq"),   # 美食 · 互动质量 5.1 分
]

# ============================================================================
# 采集与训练覆盖的 8 个领域（搜索关键词即领域名）。重新采集时会用到。
CATEGORIES = ["数码", "美食", "游戏", "美妆", "健身", "旅行", "科普", "影视解说"]

# 数据采集规模与过滤条件（采集脚本 collect.py 使用）
TARGET_PER_CATEGORY = 400         # 每个领域目标样本数（实际采集 400 条/领域）
MIN_PLAY = 500                    # 过滤播放量过低的视频
# 采样顺序：先按综合排序翻页；若该领域有效视频不足 400，再用其它排序补齐。
# 每项为 (排序方式, 最多翻页数, 位次偏移)，偏移用于让不同排序的位次不冲突。
SEARCH_PLAN = [
    ("totalrank", 50, 0),         # 综合排序（主采样）
    ("click", 25, 2000),          # 播放最多（补样）
    ("stow", 25, 3000),           # 收藏最多（补样）
    ("dm", 15, 4000),             # 弹幕最多（补样）
]
MAX_SEARCH_PAGES = 50
DETAIL_WORKERS = 4                # 视频详情并发请求数
SEARCH_DELAY = 0.35               # 搜索翻页间隔（秒）
REQUEST_TIMEOUT = 15
MAX_RETRIES = 5

# 实时诊断（predictor.py 使用）
LIVE_PAGES = 2                    # 关键词实时诊断取综合排序前 2 页（最多 40 条）
LIVE_MIN_PLAY = 500               # 实时诊断的最低播放量门槛（与训练集清洗口径一致）
LIVE_CACHE_SECONDS = 180          # 同一关键词/ BV 的缓存时长（秒）

# ============================================================================
# 质量标签：不按播放量，而按“同领域内的互动效率”
#   质量指数 quality_index = 100 × Σ(权重 × 该互动率在同领域内的百分位)
#   后 30% 待优化 ｜ 中间 40% 达标 ｜ 前 30% 优质
WEIGHTS = {
    "like_rate": 0.25,            # 点赞率
    "comment_rate": 0.25,         # 评论率
    "favorite_rate": 0.30,        # 收藏率
    "share_rate": 0.20,           # 转发率
}
CORE_RATE_FIELDS = list(WEIGHTS.keys())
QUALITY_QUANTILES = (0.30, 0.70)
LABEL_ORDER = ["待优化", "达标", "优质"]   # 由低到高（训练打标签用）
LABELS = ["优质", "达标", "待优化"]        # 由高到低（展示用）

# ============================================================================
# 模型特征（领域模型 16 维 / 通用模型 8 维；播放量 play_count 只做分母，不进入特征）
#   互动规模 SCALE：点赞量、收藏量的 log1p 计数（2 维）
#   互动效率 RATE ：6 个互动率 = 对应计数 ÷ 播放量（6 维）
#   领域 DOMAIN   ：8 个领域 one-hot，仅领域模型使用（8 维）
SCALE_FEATURES = ["log_like", "log_favorite"]
RATE_FEATURES = [
    "like_rate", "comment_rate", "favorite_rate",
    "share_rate", "coin_rate", "danmaku_rate",
]
ENGAGEMENT_FEATURES = SCALE_FEATURES + RATE_FEATURES
FULL_FEATURES = ENGAGEMENT_FEATURES + [f"cat_{c}" for c in CATEGORIES]
# 通用模型：不依赖领域 one-hot，用于没见过的领域/关键词
GENERIC_FEATURES = list(ENGAGEMENT_FEATURES)

# 原始计数字段（用于计算互动率 / 对数值）
RATE_SOURCES = {
    "like_rate": "like_count",
    "comment_rate": "reply_count",
    "favorite_rate": "favorite_count",
    "share_rate": "share_count",
    "coin_rate": "coin_count",
    "danmaku_rate": "danmaku_count",
}
LOG_SOURCES = {
    "log_like": "like_count",
    "log_favorite": "favorite_count",
}

# 展示层：特征中文名（顺序与 FULL_FEATURES 一致）
FEATURE_NAMES_ZH = {
    "log_like": "点赞量（对数）",
    "log_favorite": "收藏量（对数）",
    "like_rate": "点赞率",
    "comment_rate": "评论率",
    "favorite_rate": "收藏率",
    "share_rate": "转发率",
    "coin_rate": "投币率",
    "danmaku_rate": "弹幕率",
}
for _cat in CATEGORIES:
    FEATURE_NAMES_ZH[f"cat_{_cat}"] = f"领域：{_cat}"

# 6 个互动率的中文名与展示顺序（报告里的“互动率画像”用）
RATE_NAMES = {
    "like_rate": "点赞率",
    "comment_rate": "评论率",
    "favorite_rate": "收藏率",
    "share_rate": "转发率",
    "coin_rate": "投币率",
    "danmaku_rate": "弹幕率",
}
RATE_ORDER = ["like_rate", "comment_rate", "favorite_rate", "share_rate", "coin_rate", "danmaku_rate"]
# 原始计数对应的中文名（报告 KPI 用）
COUNT_NAMES = {
    "play_count": "播放",
    "like_count": "点赞",
    "reply_count": "评论",
    "favorite_count": "收藏",
    "share_count": "转发",
    "coin_count": "投币",
    "danmaku_count": "弹幕",
}

RANDOM_STATE = 42
WEB_HOST = "127.0.0.1"
WEB_PORT = 5000

# 路径
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"

RAW_CSV = DATA_DIR / "bilibili_videos.csv"
CHECKPOINT = RAW_DIR / "checkpoint.jsonl"
META_JSON = DATA_DIR / "meta.json"
PROCESSED_CSV = DATA_DIR / "processed_videos.csv"
MODEL_PATH = ARTIFACTS_DIR / "quality_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "quality_metrics.json"
IMPORTANCE_CSV = ARTIFACTS_DIR / "importance_full.csv"
IMPORTANCE_GENERIC_CSV = ARTIFACTS_DIR / "importance_generic.csv"

# ============================================================================
# 发布前分流（两段式第一段）：只用发布前可见信息训练的低置信潜力模型
PRESCREEN_MODEL_PATH = ARTIFACTS_DIR / "prescreen_model.joblib"
PRESCREEN_METRICS_PATH = ARTIFACTS_DIR / "prescreen_metrics.json"
