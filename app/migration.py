"""共享底模换新版 W 时的产线 LoRA 迁移（离线计算 · 整组事务 · 不碰线上权重）。

需求口径
--------
线上已验收产线 = 旧共享底模 ``W_old, b_old``（``weights/base_head.npz``）
+ 注册表中各产线的旧 LoRA。上传新版底模 NPZ（含 ``W_new``）后，为每条勾选产线
在用户给定的**最大 LoRA 秩**内构造新 LoRA，使迁移后模型对同一合法特征向量保持
与旧模型一致的分类概率。题目约定的验收不变量是：

    同一合法特征 x，任意两类 i, j 的 logits 差值
        z_new_i(x) - z_new_j(x)  ==  z_old_i(x) - z_old_j(x)
    （允许浮点舍入）

softmax 概率只由类间 logits 差决定（给所有类 logits 加同一常数不改变概率），
所以类间差一致即概率一致。偏置 ``b_old`` 与类别顺序沿用 ``config/model_config.json``
（新上传 NPZ 里即使带 b 也忽略，包内底模写回原 b）。

数学构造
~~~~~~~~
旧产线有效权重矩阵::

    P_old = (alpha_old / r_old) * B_old @ A_old          # (C, D)
    z_old = W_old x + b_old + P_old x

新模型::

    z_new = W_new x + b_old + P_new x,   rank(P_new) <= max_rank

引入中心化对比矩阵 ``K = I - 11^T / C``（秩 C-1，``K z`` 是各类 logits 减均值，
保留全部类间差；且 ``K`` 幂等 ``K² = K``）。类间差一致等价于::

    K P_new = K (W_old + P_old - W_new) = K M,   M = W_old + P_old - W_new

令 ``T = K M``（C×D，秩至多 C-1）。若 ``r_max >= rank(T)``（SVD 机器精度秩），
取 ``r_actual = rank(T)``，对 T 做经济 SVD ``T = U diag(s) Vᵀ``，构造::

    A_new = diag(s) Vᵀ   # (r, D)
    B_new = U            # (C, r)
    alpha_new = r        # 引擎约定 scale = alpha/r = 1

则 ``P_new = B_new A_new = T``，于是 ``K P_new = K T = T = K M``，类间差
严格相等（仅余 BLAS/浮点舍入 ~1e-14）。若 ``r_max < rank(T)``，则
``rank(K P_new) <= rank(P_new) <= r_max < rank(T)``，数学上不可能在秩上限内
保住类间差 —— 该线判 ``MIGRATION_RANK_EXCEEDED``，整组退回。

本模块只做读取/计算/打包：不写 ``weights/``、``config/``，不改变运行中服务的
``InferenceService`` 状态；迁移包以 ZIP 字节返回，由路由层存入内存下载槽。
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import threading
import uuid
import zipfile
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .engine import Adapter, AdapterError, BaseHead, load_adapter_npz, softmax
from .parsing import parse_paste_text

# 数值校验阈值（可由 app.config / 环境变量覆盖）
DEFAULT_PAIRWISE_LOGIT_TOL = 1e-9
DEFAULT_PROB_TOL = 1e-10
# 核对探针数量（另有随仓示例中的合法向量追加在后）
DEFAULT_PROBE_COUNT = 96
PROBE_SEED = 20261203 + 77
CHECK_ROWS_PER_LINE = 4

_MID_RE = re.compile(r"^mig_\d{14}_[0-9a-f]{8}$")


class MigrationError(Exception):
    """迁移输入/上传层面的错误（整组无法开始）。"""

    def __init__(self, code: str, message: str,
                 problems: Optional[list[dict[str, Any]]] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.problems = problems or [
            {"line": None, "stage": "upload", "code": code, "message": message}
        ]


class MigrationGroupRejected(MigrationError):
    """逐条校验后发现一条或多条产线问题：整组退回，不生成包。"""

    def __init__(self, problems: list[dict[str, Any]]):
        codes = sorted({p.get("code", "MIGRATION_FAILED") for p in problems})
        message = (
            f"整组迁移已退回：{len(problems)} 个问题（{', '.join(codes)}）；"
            "未生成迁移包，线上推理仍使用原权重。请按各产线问题修正后重新提交。"
        )
        super().__init__("MIGRATION_GROUP_REJECTED", message, problems=problems)


# ---------------------------------------------------------------- 工具函数
def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def new_migration_id(now: Optional[datetime] = None) -> str:
    ts = (now or datetime.now()).strftime("%Y%m%d%H%M%S")
    return f"mig_{ts}_{uuid.uuid4().hex[:8]}"


def valid_migration_id(mid: str) -> bool:
    return bool(_MID_RE.match(mid or ""))


def save_npz_bytes(**arrays: Any) -> bytes:
    """把数组写成 NPZ 字节（与 scripts/generate_weights.py 同一键约定）。"""
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def slugify_line(line: str) -> str:
    """产线名 -> 可安全出现在 ZIP 路径里的 slug（保留字母数字，中文退化为 hash）。"""
    s = re.sub(r"[^A-Za-z0-9]+", "_", str(line)).strip("_")
    if s:
        return s[:48]
    return "line_" + hashlib.sha1(str(line).encode("utf-8")).hexdigest()[:8]


def contrast_matrix(num_classes: int) -> np.ndarray:
    """中心化对比矩阵 K = I - 11^T/C（幂等，秩 C-1）。"""
    c = num_classes
    return np.eye(c, dtype=np.float64) - np.ones((c, c), dtype=np.float64) / c


def numerical_rank(singular_values: np.ndarray, shape: tuple[int, int]) -> int:
    """迁移所需的最小秩：保留所有“显著”奇异值。

    阈值取 ``max(matrix_rank 的机器精度相对阈值, 1e-12 绝对地板)``：
    权重尺度为 O(0.1~10)，真实秩分量的奇异值远大于 1e-12；而浮点噪声奇异值
    在 1e-15~1e-17。绝对地板还避免“整个 T 近零时相对阈值随 smax 塌缩”导致
    把纯噪声数成满秩。被截掉的尾部对类间 logits 差的贡献远小于校验容差 1e-9。
    """
    if singular_values.size == 0 or singular_values[0] <= 0.0:
        return 0
    eps_tol = max(shape) * np.finfo(np.float64).eps * float(singular_values[0])
    tol = max(eps_tol, 1e-12)
    return int(np.count_nonzero(singular_values > tol))


def default_probe_vectors(dim: int, example_text: Optional[str] = None,
                          n_random: int = DEFAULT_PROBE_COUNT) -> np.ndarray:
    """确定性合法特征探针：固定种子随机向量 + 随仓示例里的全部有效行。

    构造是矩阵恒等式（对任意 x 成立），探针只用于把“构造结果”在真实浮点路径上
    复核一遍；固定种子保证每次迁移的实测误差可复现。
    """
    rng = np.random.default_rng(PROBE_SEED)
    parts = [rng.normal(0.0, 1.0, size=(n_random, dim)).astype(np.float64)]
    if example_text:
        try:
            parsed = parse_paste_text(example_text, dim)
            vecs = [np.asarray(p.features, dtype=np.float64)
                    for p in parsed if p.features is not None]
            if vecs:
                parts.append(np.stack(vecs))
        except Exception:  # noqa: BLE001  示例文本仅作补充探针，失败不影响主流程
            pass
    return np.vstack(parts)


# ---------------------------------------------------------------- 上传解析
def parse_new_base_upload(raw: bytes, *, dim: int, num_classes: int,
                          classes: list[str]) -> dict[str, Any]:
    """解析并校验上传的“新版 W”NPZ。返回 W_new 与上传附带信息。"""
    if not raw:
        raise MigrationError("MIGRATION_UPLOAD_EMPTY", "上传文件为空：请选择含新版 W 的 .npz 文件")
    try:
        zf = np.load(io.BytesIO(raw), allow_pickle=False)
    except (OSError, zipfile.BadZipFile, ValueError, TypeError) as exc:
        raise MigrationError(
            "MIGRATION_UPLOAD_NOT_NPZ",
            f"上传文件不是合法的 NumPy NPZ 压缩包：{exc}",
        ) from exc

    with zf:
        keys = list(zf.files)
        if "W" not in keys:
            raise MigrationError(
                "MIGRATION_W_MISSING",
                f"NPZ 中找不到键 'W'（实际键：{keys}）；新版底模需以 W 保存，形状 (C={num_classes}, D={dim})",
                problems=[{"line": None, "stage": "upload", "code": "MIGRATION_W_MISSING",
                           "message": f"NPZ 键={keys}，缺少 W"}],
            )
        try:
            W = np.asarray(zf["W"], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise MigrationError("MIGRATION_W_INVALID", f"NPZ 中的 W 无法转为 float64 矩阵：{exc}") from exc

        uploaded_classes: Optional[list[str]] = None
        if "classes" in keys:
            try:
                arr = np.asarray(zf["classes"])
                uploaded_classes = [str(v) for v in arr.tolist()]
                if arr.ndim == 0:
                    uploaded_classes = [str(arr.item())]
            except Exception:  # noqa: BLE001
                uploaded_classes = None

        has_b = "b" in keys

    if W.ndim != 2 or W.shape != (num_classes, dim):
        raise MigrationError(
            "MIGRATION_W_SHAPE",
            f"新版 W 形状错误：期望 ({num_classes}, {dim})（类别数 × 特征维），实际 {W.shape}；"
            "请确认上传的是同一 D=16/C=4 分类头的新 W，且行顺序与类别顺序一致",
            problems=[{"line": None, "stage": "upload", "code": "MIGRATION_W_SHAPE",
                       "message": f"W 形状 {W.shape} != ({num_classes},{dim})"}],
        )
    if not np.all(np.isfinite(W)):
        raise MigrationError(
            "MIGRATION_W_NONFINITE",
            "新版 W 含 NaN/Inf 非有限数值，无法用于迁移",
        )
    if uploaded_classes is not None and uploaded_classes != list(classes):
        raise MigrationError(
            "MIGRATION_CLASS_ORDER_MISMATCH",
            f"上传 NPZ 内 classes={uploaded_classes} 与平台类别顺序 {list(classes)} 不一致；"
            "迁移要求新版 W 的行顺序沿用原类别顺序，请勿改变类别排列",
            problems=[{"line": None, "stage": "upload", "code": "MIGRATION_CLASS_ORDER_MISMATCH",
                       "message": f"uploaded={uploaded_classes} configured={list(classes)}"}],
        )
    return {
        "W": W,
        "uploaded_classes": uploaded_classes,
        "has_b": has_b,
        "sha256": sha256_bytes(raw),
        "size_bytes": len(raw),
    }


# ---------------------------------------------------------------- 产线巡检
def inspect_registry_lines(registry_lines: dict[str, dict[str, Any]],
                          weights_dir: Path, dim: int, num_classes: int) -> list[dict[str, Any]]:
    """逐线检查注册表旧权重是否可读/形状合法/数值有限（不触碰单槽驻留与计数）。"""
    out: list[dict[str, Any]] = []
    for line, spec in registry_lines.items():
        rel = spec.get("file") or f"{line}.npz"
        path = Path(rel)
        if not path.is_absolute():
            path = Path(weights_dir) / path
        item: dict[str, Any] = {
            "line": line,
            "label": spec.get("label", ""),
            "role": spec.get("role", ""),
            "file": rel,
            "resolved_path": str(path),
            "rank_hint": spec.get("rank_hint"),
            "file_exists": path.exists(),
            "size_bytes": path.stat().st_size if path.exists() else 0,
            "valid": False,
            "old_rank": None,
            "old_alpha": None,
            "old_scale": None,
            "error_code": None,
            "error": None,
        }
        if not path.exists():
            item.update(error_code="ADAPTER_NOT_FOUND",
                        error=f"旧权重文件不存在：{path}")
            out.append(item)
            continue
        try:
            ad = load_adapter_npz(path, line=line, dim=dim, num_classes=num_classes,
                                  label=spec.get("label"))
        except AdapterError as exc:
            item.update(error_code=exc.code, error=exc.message)
        else:
            item.update(valid=True, old_rank=ad.rank, old_alpha=ad.alpha,
                        old_scale=ad.scale)
        out.append(item)
    return out


# ---------------------------------------------------------------- 数值复核
def _pairwise_diff_max(z_new: np.ndarray, z_old: np.ndarray, c: int) -> float:
    worst = 0.0
    for i in range(c):
        for j in range(i + 1, c):
            d_new = z_new[:, i] - z_new[:, j]
            d_old = z_old[:, i] - z_old[:, j]
            worst = max(worst, float(np.max(np.abs(d_new - d_old))))
    return worst


def verify_migrated_line(*, base: BaseHead, old_adapter: Adapter, W_new: np.ndarray,
                         A_new: np.ndarray, B_new: np.ndarray, alpha_new: float,
                         probes: np.ndarray, check_X: np.ndarray,
                         pair_tol: float, prob_tol: float) -> dict[str, Any]:
    """在探针上沿“真实服务计算路径”复核类间差/概率，并给出核对样例的期望预测。"""
    c = base.num_classes
    b_old = base.b
    new_rank = int(A_new.shape[0])
    new_adapter = Adapter(
        line=old_adapter.line, file="", rank=new_rank, A=A_new, B=B_new,
        alpha=float(alpha_new), scale=float(alpha_new) / new_rank,
        label=old_adapter.label,
    )

    z_old_all = base.forward(probes) + old_adapter.delta_logits(probes)
    z_new_all = probes @ W_new.T + b_old + new_adapter.delta_logits(probes)
    pair_err = _pairwise_diff_max(z_new_all, z_old_all, c)
    p_old = softmax(z_old_all)
    p_new = softmax(z_new_all)
    prob_err = float(np.max(np.abs(p_new - p_old)))
    pred_old = np.argmax(p_old, axis=1)
    pred_new = np.argmax(p_new, axis=1)
    argmax_agreement = float(np.mean(pred_new == pred_old))

    # 核对批样例（取每条线专属的前 CHECK_ROWS_PER_LINE 个探针）的旧模型期望预测
    z_old_check = base.forward(check_X) + old_adapter.delta_logits(check_X)
    p_old_check = softmax(z_old_check)
    check_rows = []
    for k in range(check_X.shape[0]):
        idx = int(np.argmax(p_old_check[k]))
        check_rows.append({
            "features": [float(v) for v in check_X[k]],
            "expected_index": idx,
            "expected": base.classes[idx],
            "expected_zh": base.labels_zh[idx] if idx < len(base.labels_zh) else base.classes[idx],
            "expected_score": float(p_old_check[k, idx]),
        })

    return {
        "probes": int(probes.shape[0]),
        "max_pairwise_logit_diff": pair_err,
        "max_prob_diff": prob_err,
        "argmax_agreement": argmax_agreement,
        "pair_tol": pair_tol,
        "prob_tol": prob_tol,
        "passed": pair_err <= pair_tol and prob_err <= prob_tol,
        "check_rows": check_rows,
    }


# ---------------------------------------------------------------- 包内文件
def _package_readme(mid: str, root: str, line_summaries: list[dict[str, Any]]) -> str:
    lines = "\n".join(
        f"  - {s['line']}（{s.get('label') or s['line']}）：旧秩 {s['old_rank']}，"
        f"上限 {s['max_rank']}，实际秩 {s['actual_rank']}，"
        f"最大类间 logits 差误差 {s['metrics']['max_pairwise_logit_diff']:.2e}"
        for s in line_summaries
    )
    return f"""# 底模新版 W 迁移包 {mid}

本包由「缺陷分类 LoRA 推理平台 · 底模迁移页」生成，用于把以下已验收产线迁移到
新版共享底模 W，同时保持各产线原来的分类概率（同一特征向量下任意两类 logits
差值与旧模型一致，误差为浮点舍入量级；偏置与类别顺序沿用线上原配置）：

{lines}

## 目录结构（解包后）

```
{root}/
├── config/
│   ├── model_config.json      # D=16 / C=4 / 类别顺序 normal,scratch,dent,stain（原样沿用）
│   └── adapters.json          # 仅含本次选中的产线，file 指向包内新 LoRA
├── weights/
│   ├── base_head.npz          # 新底模：W=上传的新版 W；b=线上原偏置 b0
│   └── lora_migrated_*.npz    # 各产线迁移 LoRA（键 A/B/alpha/rank/line，与现服务约定一致）
├── examples/
│   └── migrated_check.txt     # 可直接粘贴到推理页的核对批（含期望预测注释）
├── manifest.json              # 迁移元数据、各线秩/校验误差、全部文件 sha256
└── README_迁移包使用说明.md    # 本文件
```

## 方式一：用现有平台代码 + 包内数据启动（推荐，无需改代码）

在持有本平台代码（含 `app/` 目录、已 `pip install -r requirements.txt`）的机器上：

```bash
unzip {mid}.zip -d /tmp/mig
PKG=/tmp/mig/{root}
cd /path/to/defect-lora-platform
WEIGHTS_DIR="$PKG/weights" \\
REGISTRY_PATH="$PKG/config/adapters.json" \\
MODEL_CONFIG_PATH="$PKG/config/model_config.json" \\
EXAMPLE_FILE="$PKG/examples/migrated_check.txt" \\
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8001
# 打开 http://127.0.0.1:8001 ，载入 examples/migrated_check.txt 提交，
# 所选产线应全部成功，预测类别/概率与迁移前一致。
```

## 方式二：Docker（用平台镜像挂载包内数据）

```bash
# 在平台仓库根目录先构建镜像（只需一次）
docker compose build
# 用包内 config/weights/examples 只读覆盖容器内对应目录，映射到 8001
docker run --rm -p 8001:8000 \\
  -v "$PKG/weights:/app/weights:ro" \\
  -v "$PKG/config:/app/config:ro" \\
  -v "$PKG/examples:/app/examples:ro" \\
  defect-lora-web:1.0.0
```

## 注意

- 本包是**迁移后的新生产线数据**；线上正在运行的服务继续使用原 `weights/` 与
  `config/adapters.json`，不要用本包直接覆盖线上目录，确认验收后再按发布流程切换。
- 包内 LoRA 的实际秩以 `manifest.json` 与 npz 内 A/B 形状为准（可能小于填写的
  最大秩；构造只需要保住类间差所需的最小秩，上界为类别数-1=3）。
- 校验口径与实测误差见 `manifest.json` 的 `lines[].metrics`。
"""


def _build_check_example(text_rows: list[tuple[str, list[dict[str, Any]]]]) -> str:
    out = [
        "# 迁移包自带核对批：每行 = 产线名 + 16 维特征（由迁移校验的固定探针生成）",
        "# 把本文件全文粘贴到推理页提交；注释中的“期望预测”为迁移前旧模型结果，",
        "# 迁移包服务的预测应与之完全相同（概率差为浮点舍入量级）。",
    ]
    for line, checks in text_rows:
        for row in checks:
            vec = ",".join(f"{v:.17g}" for v in row["features"])
            out.append(
                f"# {line} 期望预测: {row['expected_zh']}({row['expected']}) "
                f"score={row['expected_score']:.6f}"
            )
            out.append(f"{line},{vec}")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- 主规划
def plan_migration(*,
                   model_cfg: dict[str, Any],
                   base: BaseHead,
                   registry_lines: dict[str, dict[str, Any]],
                   weights_dir: Path | str,
                   upload_raw: bytes,
                   items: list[dict[str, Any]],
                   probes: np.ndarray,
                   pair_tol: float = DEFAULT_PAIRWISE_LOGIT_TOL,
                   prob_tol: float = DEFAULT_PROB_TOL,
                   migration_id: Optional[str] = None,
                   now: Optional[datetime] = None) -> dict[str, Any]:
    """执行整组迁移规划。

    成功返回含 ``zip_bytes`` 与公开结果的 dict；任一产线/输入问题抛
    :class:`MigrationGroupRejected` / :class:`MigrationError`（调用方负责转 HTTP）。
    本函数不写任何磁盘路径、不修改 ``base`` / ``registry`` / 服务状态。
    """
    weights_dir = Path(weights_dir)
    dim = int(base.dim)
    c = int(base.num_classes)
    classes = list(base.classes)
    labels_zh = list(base.labels_zh)
    mid = migration_id or new_migration_id(now)
    created_at = (now or datetime.now()).isoformat(timespec="seconds")
    root_name = f"migration_package_{mid}"

    upload = parse_new_base_upload(
        upload_raw, dim=dim, num_classes=c, classes=classes
    )
    W_new = upload["W"]

    # ---- 选择项校验（先收集选择级问题） ----
    if not isinstance(items, list) or not items:
        raise MigrationError(
            "MIGRATION_ITEMS_EMPTY",
            "没有勾选任何产线：请至少勾选一条已注册产线并填写最大 LoRA 秩",
        )
    selections: list[dict[str, Any]] = []
    selection_problems: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            selection_problems.append({"line": None, "stage": "selection",
                                       "code": "MIGRATION_ITEM_INVALID",
                                       "message": f"第 {idx + 1} 个选择项格式非法"})
            continue
        line = str(item.get("line") or "").strip()
        cap_raw = item.get("max_rank")
        if not line:
            selection_problems.append({"line": None, "stage": "selection",
                                       "code": "MIGRATION_LINE_NAME_MISSING",
                                       "message": f"第 {idx + 1} 个选择项缺少产线名"})
            continue
        if line in seen:
            selection_problems.append({"line": line, "stage": "selection",
                                       "code": "MIGRATION_LINE_DUPLICATE",
                                       "message": f"产线 '{line}' 被重复勾选，每组只允许一条"})
            continue
        seen.add(line)
        cap: Optional[int] = None
        if isinstance(cap_raw, bool) or not isinstance(cap_raw, (int, float)):
            selection_problems.append({"line": line, "stage": "selection",
                                       "code": "MIGRATION_RANK_LIMIT_INVALID",
                                       "message": f"产线 '{line}' 的最大秩必须是整数，收到 {cap_raw!r}"})
        else:
            cap_f = float(cap_raw)
            if not np.isfinite(cap_f) or abs(cap_f - round(cap_f)) > 1e-9:
                selection_problems.append({"line": line, "stage": "selection",
                                           "code": "MIGRATION_RANK_LIMIT_INVALID",
                                           "message": f"产线 '{line}' 的最大秩必须是正整数，收到 {cap_raw!r}"})
            else:
                cap = int(round(cap_f))
                if cap < 1 or cap > dim:
                    selection_problems.append({"line": line, "stage": "selection",
                                               "code": "MIGRATION_RANK_LIMIT_INVALID",
                                               "message": f"产线 '{line}' 的最大秩 {cap} 超出允许范围 1..{dim}"})
        if line not in registry_lines:
            selection_problems.append({"line": line, "stage": "selection",
                                       "code": "MIGRATION_LINE_NOT_REGISTERED",
                                       "message": f"产线 '{line}' 未在 adapters.json 注册，无法迁移"})
        if cap is not None and line in registry_lines and not any(
                p["line"] == line and p["code"] == "MIGRATION_RANK_LIMIT_INVALID"
                for p in selection_problems):
            selections.append({"line": line, "max_rank": cap})

    if selection_problems:
        raise MigrationGroupRejected(selection_problems)

    K = contrast_matrix(c)
    problems: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    check_example_rows: list[tuple[str, list[dict[str, Any]]]] = []
    arc_files: dict[str, bytes] = {}
    file_manifest: list[dict[str, Any]] = []
    used_filenames: set[str] = set()

    def add_file(arcname: str, payload: bytes) -> None:
        arc_files[f"{root_name}/{arcname}"] = payload
        file_manifest.append({"path": arcname, "bytes": len(payload),
                              "sha256": sha256_bytes(payload)})

    # 包内 model_config 原样沿用（维度/类别顺序/中文标签/底模文件名约定）
    cfg_payload = json.dumps(model_cfg, ensure_ascii=False, indent=2).encode("utf-8")
    add_file("config/model_config.json", cfg_payload)

    # 包内新底模：W=新版 W，b=线上原偏置（明确不使用上传 NPZ 里可能带的 b）
    base_npz = save_npz_bytes(W=W_new.astype(np.float64), b=np.asarray(base.b, dtype=np.float64))
    add_file("weights/base_head.npz", base_npz)

    registry_out: dict[str, Any] = {
        "version": 1,
        "note": (
            f"由底模迁移页 {mid} 生成：新底模 W 来自上传 NPZ，偏置与类别顺序沿用原配置；"
            "每条线的 LoRA 为对比子空间精确迁移（类间 logits 差与旧模型一致）。"
            "可直接用现有 app.main:app 服务，通过 WEIGHTS_DIR/REGISTRY_PATH/MODEL_CONFIG_PATH 指向本包。"
        ),
        "migration_id": mid,
        "lines": {},
    }

    for k, sel in enumerate(selections):
        line = sel["line"]
        cap = sel["max_rank"]
        spec = registry_lines[line]
        rel = spec.get("file") or f"{line}.npz"
        old_path = Path(rel)
        if not old_path.is_absolute():
            old_path = weights_dir / old_path

        # 1) 旧权重必须与线上同一套校验口径且完好
        try:
            old_adapter = load_adapter_npz(
                old_path, line=line, dim=dim, num_classes=c, label=spec.get("label")
            )
        except AdapterError as exc:
            problems.append({
                "line": line, "stage": "old_weights", "code": exc.code,
                "message": f"所选产线 '{line}' 的旧权重有问题，无法作为迁移基准：{exc.message}",
                "details": {"old_file": rel, "path": str(old_path)},
            })
            continue

        # 2) 对比目标 T = K (W_old + P_old - W_new)
        P_old = old_adapter.effective_matrix()
        M = base.W + P_old - W_new
        T = K @ M
        sv = np.linalg.svd(T, compute_uv=False)
        r_need = numerical_rank(sv, T.shape)

        # 3) 秩上限可行性（必要条件 rank(T) <= cap）
        if r_need > cap:
            problems.append({
                "line": line, "stage": "rank", "code": "MIGRATION_RANK_EXCEEDED",
                "message": (
                    f"产线 '{line}' 在最大 LoRA 秩 {cap} 内保不住原分类概率："
                    f"类间差目标矩阵需要的最小秩为 {r_need}（类别对比维上限 C-1={c - 1}）。"
                    f"请把该线最大秩调到 ≥ {r_need} 后整组重新提交。"
                ),
                "details": {
                    "max_rank": cap, "needed_rank": r_need,
                    "rank_upper_bound": c - 1,
                    "singular_values": [float(x) for x in sv],
                    "old_rank": old_adapter.rank,
                },
            })
            continue

        # 4) 构造最小秩对比 LoRA（r_need=0 时给秩 1 的零增量，服务约定秩≥1）
        if r_need == 0:
            r_actual = 1
            A_new = np.zeros((1, dim), dtype=np.float64)
            B_new = np.zeros((c, 1), dtype=np.float64)
            alpha_new = 1.0
        else:
            r_actual = r_need
            U, s, Vt = np.linalg.svd(T, full_matrices=False)
            A_new = (s[:r_actual, None] * Vt[:r_actual, :]).astype(np.float64)
            B_new = U[:, :r_actual].astype(np.float64)
            alpha_new = float(r_actual)  # scale = alpha/r = 1

        # 5) 在探针上沿真实 Adapter 计算路径复核
        n_probes = probes.shape[0]
        span = max(1, n_probes - CHECK_ROWS_PER_LINE + 1)
        start = (k * CHECK_ROWS_PER_LINE) % span
        check_X = probes[start:start + CHECK_ROWS_PER_LINE]
        if check_X.shape[0] < CHECK_ROWS_PER_LINE:
            check_X = probes[:CHECK_ROWS_PER_LINE]
        metrics = verify_migrated_line(
            base=base, old_adapter=old_adapter, W_new=W_new,
            A_new=A_new, B_new=B_new, alpha_new=alpha_new,
            probes=probes, check_X=check_X, pair_tol=pair_tol, prob_tol=prob_tol,
        )
        if not metrics["passed"]:
            problems.append({
                "line": line, "stage": "verify", "code": "MIGRATION_VERIFY_FAILED",
                "message": (
                    f"产线 '{line}' 构造结果未通过数值一致性复核："
                    f"最大类间 logits 差 {metrics['max_pairwise_logit_diff']:.3e} "
                    f"(阈值 {pair_tol:g})，概率差 {metrics['max_prob_diff']:.3e}；"
                    "为保证已验收产线概率不变，整组退回。"
                ),
                "details": metrics,
            })
            continue

        # 6) 成功：写包内 LoRA 与注册表项
        slug = slugify_line(line)
        fname = f"lora_migrated_{slug}_r{r_actual}.npz"
        if fname in used_filenames:
            fname = f"lora_migrated_{slug}_{sha256_bytes(line.encode('utf-8'))[:8]}_r{r_actual}.npz"
        used_filenames.add(fname)
        lora_payload = save_npz_bytes(
            A=A_new, B=B_new, alpha=np.float64(alpha_new),
            rank=np.int64(r_actual), line=np.array(line),
        )
        add_file(f"weights/{fname}", lora_payload)
        registry_out["lines"][line] = {
            "file": fname,
            "label": spec.get("label", line),
            "rank_hint": r_actual,
            "role": (f"新版 W 迁移适配器 · 实际秩 r={r_actual}"
                     f"（填报上限 {cap}；所需秩 {r_need}）"),
            "migration": {
                "migration_id": mid, "max_rank": cap, "needed_rank": r_need,
                "actual_rank": r_actual, "method": "contrast-svd-KM",
                "max_pairwise_logit_diff": metrics["max_pairwise_logit_diff"],
                "max_prob_diff": metrics["max_prob_diff"],
            },
        }
        summary = {
            "line": line,
            "label": spec.get("label", ""),
            "old_file": rel,
            "old_rank": int(old_adapter.rank),
            "old_alpha": float(old_adapter.alpha),
            "max_rank": cap,
            "needed_rank": r_need,
            "actual_rank": r_actual,
            "new_file": fname,
            "method": "contrast-svd-KM",
            "metrics": {k2: v for k2, v in metrics.items() if k2 != "check_rows"},
        }
        summaries.append(summary)
        check_example_rows.append((line, metrics["check_rows"]))

    # 任一产线有问题 -> 整组退回（不生成 ZIP、不存包）
    if problems:
        raise MigrationGroupRejected(problems)

    # ---- 包内核对示例 ----
    example_text = _build_check_example(check_example_rows)
    example_payload = example_text.encode("utf-8")
    add_file("examples/migrated_check.txt", example_payload)

    # ---- 注册表 ----
    reg_payload = json.dumps(registry_out, ensure_ascii=False, indent=2).encode("utf-8")
    add_file("config/adapters.json", reg_payload)

    # ---- manifest ----
    manifest = {
        "migration_id": mid,
        "created_at": created_at,
        "tool": "defect-lora-platform app.migration",
        "contract": {
            "invariant": "same legal feature vector -> pairwise class logit differences "
                         "match the original (accepted) model within floating-point rounding",
            "pairwise_logit_tol": pair_tol,
            "prob_tol": prob_tol,
            "bias": "original base_head.npz b0 retained",
            "class_order": classes,
            "class_labels_zh": labels_zh,
        },
        "old_base": {
            "file": base.file,
            "resolved": str(weights_dir / model_cfg.get("base_weight_file", base.file)),
            "W_shape": list(base.W.shape),
        },
        "new_base_upload": {
            "sha256": upload["sha256"],
            "size_bytes": upload["size_bytes"],
            "W_shape": list(W_new.shape),
            "uploaded_classes": upload["uploaded_classes"],
            "uploaded_b_present": upload["has_b"],
            "uploaded_b_ignored": True,
            "bias_used": "original b0 from old base_head.npz",
        },
        "probes": int(probes.shape[0]),
        "lines": summaries,
        "files": file_manifest,
        "usage": {
            "env": {
                "WEIGHTS_DIR": f"{root_name}/weights",
                "REGISTRY_PATH": f"{root_name}/config/adapters.json",
                "MODEL_CONFIG_PATH": f"{root_name}/config/model_config.json",
                "EXAMPLE_FILE": f"{root_name}/examples/migrated_check.txt",
            },
            "run": "python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8001",
            "docker": "docker run --rm -p 8001:8000 -v <pkg>/weights:/app/weights:ro "
                      "-v <pkg>/config:/app/config:ro -v <pkg>/examples:/app/examples:ro "
                      "defect-lora-web:1.0.0",
        },
    }
    manifest_payload = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    add_file("manifest.json", manifest_payload)

    readme_payload = _package_readme(mid, root_name, summaries).encode("utf-8")
    add_file("README_迁移包使用说明.md", readme_payload)

    # ---- 打 ZIP（所有条目在 root_name/ 下） ----
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arcname, payload in arc_files.items():
            zf.writestr(arcname, payload)
    zip_bytes = zip_buf.getvalue()
    zip_sha = sha256_bytes(zip_bytes)

    public_lines = []
    for s in summaries:
        public_lines.append({
            "line": s["line"],
            "label": s["label"],
            "old_file": s["old_file"],
            "old_rank": s["old_rank"],
            "old_alpha": s["old_alpha"],
            "max_rank": s["max_rank"],
            "needed_rank": s["needed_rank"],
            "actual_rank": s["actual_rank"],
            "new_file": s["new_file"],
            "metrics": s["metrics"],
        })

    result = {
        "ok": True,
        "migration_id": mid,
        "created_at": created_at,
        "root_name": root_name,
        "feature_dim": dim,
        "num_classes": c,
        "classes": classes,
        "class_labels_zh": labels_zh,
        "contract": manifest["contract"],
        "probes": int(probes.shape[0]),
        "new_base": manifest["new_base_upload"],
        "lines": public_lines,
        "manifest": manifest,
        "package": {
            "filename": f"migration_package_{mid}.zip",
            "root_dir": root_name,
            "size_bytes": len(zip_bytes),
            "sha256": zip_sha,
            "file_count": len(arc_files),
            "download_url": f"/api/migration/package/{mid}",
        },
        "zip_bytes": zip_bytes,
    }
    return result


# ---------------------------------------------------------------- 下载槽
class MigrationPackageStore:
    """进程内存里保留最近若干个迁移包 ZIP（单进程 uvicorn 部署）。"""

    def __init__(self, keep: int = 16) -> None:
        self._lock = threading.Lock()
        self._items: "OrderedDict[str, tuple[dict[str, Any], bytes]]" = OrderedDict()
        self._keep = max(1, keep)

    def save(self, mid: str, meta: dict[str, Any], zip_bytes: bytes) -> None:
        with self._lock:
            self._items[mid] = (meta, zip_bytes)
            self._items.move_to_end(mid)
            while len(self._items) > self._keep:
                self._items.popitem(last=False)

    def get(self, mid: str) -> Optional[tuple[dict[str, Any], bytes]]:
        with self._lock:
            item = self._items.get(mid)
            if item is None:
                return None
            self._items.move_to_end(mid)
            return item
