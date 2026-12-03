"""应用路径与运行参数配置。

所有路径都可用环境变量覆盖，便于 Docker Compose 挂载和本地测试。
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _path(env_name: str, default: Path) -> Path:
    value = os.environ.get(env_name)
    return Path(value).expanduser() if value else default


WEIGHTS_DIR: Path = _path("WEIGHTS_DIR", PROJECT_ROOT / "weights")
CONFIG_DIR: Path = _path("CONFIG_DIR", PROJECT_ROOT / "config")
REGISTRY_PATH: Path = _path("REGISTRY_PATH", CONFIG_DIR / "adapters.json")
MODEL_CONFIG_PATH: Path = _path("MODEL_CONFIG_PATH", CONFIG_DIR / "model_config.json")
EXAMPLE_FILE: Path = _path("EXAMPLE_FILE", PROJECT_ROOT / "examples" / "mixed_batch.txt")
STATIC_DIR: Path = Path(__file__).resolve().parent / "static"

HOST: str = os.environ.get("HOST", "0.0.0.0")
PORT: int = int(os.environ.get("PORT", "8000"))

# 单次提交允许的最大行数（防止粘贴超大文本拖垮线程池）
MAX_ROWS: int = int(os.environ.get("MAX_ROWS", "2000"))
MAX_TEXT_BYTES: int = int(os.environ.get("MAX_TEXT_BYTES", str(8 * 1024 * 1024)))

# ---- 底模迁移页 ----
# 上传新版 W 的 NPZ 大小上限（W 仅 C×D，给足余量）
MIGRATION_MAX_UPLOAD_BYTES: int = int(
    os.environ.get("MIGRATION_MAX_UPLOAD_BYTES", str(64 * 1024 * 1024))
)
# 仓库自带的“新版 W”示例 NPZ 目录（页面可一键载入，也可供核对脚本上传）
MIGRATION_FIXTURE_DIR: Path = _path(
    "MIGRATION_FIXTURE_DIR", PROJECT_ROOT / "examples" / "migration"
)
# 迁移数值校验阈值：任意两类 logits 差值的最大绝对误差 / softmax 概率最大绝对误差
MIGRATION_PAIRWISE_LOGIT_TOL: float = float(
    os.environ.get("MIGRATION_PAIRWISE_LOGIT_TOL", "1e-9")
)
MIGRATION_PROB_TOL: float = float(os.environ.get("MIGRATION_PROB_TOL", "1e-10"))
# 内存中保留的迁移包数量（下载链接在服务进程内存里，单进程部署足够）
MIGRATION_STORE_KEEP: int = int(os.environ.get("MIGRATION_STORE_KEEP", "16"))
