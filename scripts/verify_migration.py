#!/usr/bin/env python3
"""底模迁移功能交付核对：数学一致性 / 整组退回 / HTTP 端到端 / 迁移包内真实服务推理 / 超秩拒绝。

运行（用装好依赖的 Python，建议项目 .venv）：
  python3 scripts/verify_migration.py
  VERIFY_MIG_PORT=8766 PKG_PORT=8767 python3 scripts/verify_migration.py

它会：
  1. 进程内跑迁移规划：stable 夹具整组成功，核对各线实际秩与类间 logits 差；
  2. 解包迁移包，用现有 InferenceService 代码加载包内 config/weights 跑核对批，
     与旧模型逐行比对；
  3. 拒绝矩阵：超秩（rich 夹具 cap 不足 / 提秩后成功）、旧权重坏（PACK-C3）、
     坏 NPZ / 缺 W / 形状错 / 非有限 / 类别顺序不符 / 空选择 / 未注册线 / 非法秩；
  4. 拉起真实 uvicorn（原权重，端口 8766）走 HTTP  multipart 全流程 + 下载 ZIP，
     并核对线上权重/注册表哈希与 /api/state 不变、混合批仍是 5 成功 3 失败；
  5. 把下载的迁移包解压到新空目录，再拉起第二个 uvicorn（端口 8767），
     用环境变量把 WEIGHTS_DIR/REGISTRY_PATH/MODEL_CONFIG_PATH/EXAMPLE_FILE 指向包内，
     真实跑“包内推理”，与 8766 旧服务同输入比对类间差/概率；
  6. 工程核对：迁移页/主页内联 JS 通过 node --check（若有 node）、
     docker-compose.yml 可解析且含新依赖所需的构建上下文。

完整日志写入 reports/verify-migration-output.txt，摘要写入
reports/migration_verify_summary.json，成功包存档 reports/migration_package_sample.zip。
退出码：全部通过 0，否则 1。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.engine import InferenceService  # noqa: E402
from app.migration import (  # noqa: E402
    MigrationGroupRejected,
    MigrationError,
    default_probe_vectors,
    plan_migration,
)
from app.parsing import parse_paste_text  # noqa: E402

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)
REPORT_PATH = REPORT_DIR / "verify-migration-output.txt"
SUMMARY_PATH = REPORT_DIR / "migration_verify_summary.json"
SAMPLE_ZIP = REPORT_DIR / "migration_package_sample.zip"
MAIN_LOG = REPORT_DIR / "uvicorn-migration-main.log"
PKG_LOG = REPORT_DIR / "uvicorn-migration-package.log"
FIX_DIR = ROOT / "examples" / "migration"
STABLE_FX = FIX_DIR / "new_W_v2_stable.npz"
RICH_FX = FIX_DIR / "new_W_v3_rich.npz"

BUF: list[str] = []
PASS = 0
FAIL = 0
SUMMARY: dict[str, object] = {"checks": [], "metrics": {}}


def out(msg: str = "") -> None:
    print(msg)
    BUF.append(msg)


def check(name: str, cond: bool, detail: str = "") -> bool:
    global PASS, FAIL
    if cond:
        PASS += 1
        out(f"  [PASS] {name}" + (f" — {detail}" if detail else ""))
    else:
        FAIL += 1
        out(f"  [FAIL] {name}" + (f" — {detail}" if detail else ""))
    SUMMARY["checks"].append({"name": name, "ok": bool(cond), "detail": detail})  # type: ignore[union-attr]
    return bool(cond)


def section(title: str) -> None:
    out("")
    out("=" * 78)
    out(title)
    out("=" * 78)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_tree(paths: list[Path]) -> dict[str, str]:
    snap: dict[str, str] = {}
    for base in paths:
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                snap[str(p.relative_to(ROOT))] = sha256_file(p)
    return snap


# ---------------------------------------------------------------- HTTP 工具
def http_request(method: str, url: str, payload: dict | None = None,
                 timeout: int = 60):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            try:
                return resp.status, json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                return resp.status, raw.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            return exc.code, json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return exc.code, raw.decode("utf-8", errors="replace")


def multipart_post(url: str, fields: dict[str, str],
                   files: dict[str, tuple[str, bytes, str]], timeout: int = 120):
    boundary = "----migverify" + uuid.uuid4().hex
    body = bytearray()
    for key, value in fields.items():
        body += (f"--{boundary}\r\n"
                 f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
                 f"{value}\r\n").encode("utf-8")
    for key, (fname, data, ctype) in files.items():
        body += (f"--{boundary}\r\n"
                 f'Content-Disposition: form-data; name="{key}"; filename="{fname}"\r\n'
                 f"Content-Type: {ctype}\r\n\r\n").encode("utf-8")
        body += data + b"\r\n"
    body += f"--{boundary}--\r\n".encode("utf-8")
    req = urllib.request.Request(
        url, data=bytes(body), method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            return exc.code, json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return exc.code, raw.decode("utf-8", errors="replace")


def wait_health(base: str, timeout_s: float = 45.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            status, body = http_request("GET", base + "/api/health", timeout=3)
            if status == 200 and isinstance(body, dict) and body.get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def start_server(port: int, log_path: Path, env_overrides: dict[str, str] | None = None):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    if env_overrides:
        env.update(env_overrides)
    log_f = open(log_path, "wb")  # noqa: SIM115  进程生命周期内保持
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "info"],
        cwd=str(ROOT), env=env, stdout=log_f, stderr=subprocess.STDOUT,
    )
    return proc, log_f


def stop_server(proc, log_f) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)
    log_f.close()


def safe_extract_zip(zip_bytes: bytes, dest: Path) -> Path:
    """解压我们自己生成的迁移包到新空目录，校验条目路径无穿越，返回包根目录。"""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(__import__("io").BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.startswith("/") or ".." in Path(name).parts:
                raise RuntimeError(f"迁移包内含不安全路径: {name}")
        zf.extractall(dest)
    roots = [p for p in dest.iterdir() if p.is_dir() and p.name.startswith("migration_package_")]
    if len(roots) != 1:
        raise RuntimeError(f"解压后包根目录数量异常: {roots}")
    return roots[0]


def pairwise_max_diff(za: np.ndarray, zb: np.ndarray, c: int = 4) -> float:
    """za/zb 为 (n, C) 的一批 logits，返回任意两类差值的最大绝对误差。"""
    za = np.atleast_2d(np.asarray(za, dtype=np.float64))
    zb = np.atleast_2d(np.asarray(zb, dtype=np.float64))
    worst = 0.0
    for i in range(c):
        for j in range(i + 1, c):
            worst = max(worst, float(np.max(np.abs((za[:, i] - za[:, j]) - (zb[:, i] - zb[:, j])))))
    return worst


def rows_logits(result: dict) -> np.ndarray:
    return np.stack([np.asarray(r["logits"], dtype=np.float64) for r in result["rows"]])


# ---------------------------------------------------------------- 第 1 段：进程内成功路径 + 包内服务
def test_inprocess_success_and_package() -> dict:
    section("1. 进程内迁移规划（stable 夹具）+ 解包用现有服务代码跑包内推理")
    svc = InferenceService()
    example_text = (ROOT / "examples" / "mixed_batch.txt").read_text(encoding="utf-8")
    probes = default_probe_vectors(svc.dim, example_text)
    stable_raw = STABLE_FX.read_bytes()
    result = plan_migration(
        model_cfg=svc.model_cfg, base=svc.base, registry_lines=svc.manager.registry,
        weights_dir=svc.weights_dir, upload_raw=stable_raw,
        items=[{"line": "SMT-A1", "max_rank": 2}, {"line": "ASSY-B2", "max_rank": 8}],
        probes=probes,
    )
    mid = result["migration_id"]
    check("规划返回 ok 与 migration_id", result["ok"] is True and mid.startswith("mig_"), mid)
    by_line = {l["line"]: l for l in result["lines"]}
    check("SMT-A1 上限 2 -> 所需/实际秩均为 2",
          by_line["SMT-A1"]["needed_rank"] == 2 and by_line["SMT-A1"]["actual_rank"] == 2,
          str({k: by_line["SMT-A1"][k] for k in ("max_rank", "needed_rank", "actual_rank")}))
    check("ASSY-B2 上限 8 -> 所需/实际秩为 3（最小充分秩，小于填报上限）",
          by_line["ASSY-B2"]["needed_rank"] == 3 and by_line["ASSY-B2"]["actual_rank"] == 3
          and by_line["ASSY-B2"]["actual_rank"] < by_line["ASSY-B2"]["max_rank"],
          str({k: by_line["ASSY-B2"][k] for k in ("max_rank", "needed_rank", "actual_rank")}))
    worst_z = max(l["metrics"]["max_pairwise_logit_diff"] for l in result["lines"])
    worst_p = max(l["metrics"]["max_prob_diff"] for l in result["lines"])
    check("两条线探针复核最大类间 logits 差 < 1e-9（实测机器精度）", worst_z < 1e-9,
          f"worst pairwise Δ={worst_z:.3e}")
    check("两条线概率最大差 < 1e-10 且 argmax 100% 一致",
          worst_p < 1e-10 and all(l["metrics"]["argmax_agreement"] == 1.0 for l in result["lines"]),
          f"worst prob Δ={worst_p:.3e}")
    SUMMARY["metrics"]["inprocess_worst_pairwise_diff"] = worst_z
    SUMMARY["metrics"]["inprocess_worst_prob_diff"] = worst_p

    zip_bytes = result["zip_bytes"]
    check("迁移包是合法 ZIP 且含 8 个条目", zip_bytes[:2] == b"PK" and result["package"]["file_count"] == 8,
          f"{result['package']['size_bytes']} bytes")
    with tempfile.TemporaryDirectory(prefix="mig-pkg-inproc-") as tmp:
        pkg_root = safe_extract_zip(zip_bytes, Path(tmp))
        rel = {str(p.relative_to(pkg_root)) for p in pkg_root.rglob("*") if p.is_file()}
        expect = {"config/model_config.json", "config/adapters.json", "weights/base_head.npz",
                  "weights/lora_migrated_SMT_A1_r2.npz", "weights/lora_migrated_ASSY_B2_r3.npz",
                  "examples/migrated_check.txt", "manifest.json", "README_迁移包使用说明.md"}
        check("包内目录结构齐全（新底模/两套 LoRA/注册表/配置/核对示例/manifest/README）",
              expect <= rel, f"missing={sorted(expect - rel)}")

        # 包内新底模：W=上传 W_new，b=线上原 b（不是夹具里的诱饵 b）
        up = np.load(STABLE_FX, allow_pickle=False)
        w_new = up["W"].astype(np.float64)
        decoy_b = up["b"].astype(np.float64)
        pkg_base = np.load(pkg_root / "weights" / "base_head.npz", allow_pickle=False)
        check("包内 base_head.npz 的 W 等于上传新版 W",
              np.allclose(pkg_base["W"].astype(np.float64), w_new, atol=0.0),
              f"max|dW|={np.max(np.abs(pkg_base['W'] - w_new)):.2e}")
        check("包内底模偏置沿用线上原 b0，忽略上传 NPZ 的诱饵 b",
              np.allclose(pkg_base["b"].astype(np.float64), svc.base.b)
              and not np.allclose(pkg_base["b"].astype(np.float64), decoy_b),
              f"pkg b vs old b maxΔ={np.max(np.abs(pkg_base['b'] - svc.base.b)):.2e}")

        pkg_cfg = json.loads((pkg_root / "config" / "model_config.json").read_text(encoding="utf-8"))
        check("包内 model_config 类别顺序/维度与线上一致",
              pkg_cfg["classes"] == svc.base.classes and pkg_cfg["feature_dim"] == 16
              and pkg_cfg["num_classes"] == 4, str(pkg_cfg["classes"]))
        pkg_reg = json.loads((pkg_root / "config" / "adapters.json").read_text(encoding="utf-8"))
        check("包内注册表只含选中的两条产线且指向包内 LoRA",
              set(pkg_reg["lines"].keys()) == {"SMT-A1", "ASSY-B2"}
              and all((pkg_root / "weights" / spec["file"]).exists()
                      for spec in pkg_reg["lines"].values()),
              str({k: v["file"] for k, v in pkg_reg["lines"].items()}))
        for line, spec in pkg_reg["lines"].items():
            d = np.load(pkg_root / "weights" / spec["file"], allow_pickle=False)
            A, B = d["A"].astype(np.float64), d["B"].astype(np.float64)
            check(f"包内 {line} LoRA 形状自洽且秩={spec['rank_hint']}",
                  A.shape == (spec["rank_hint"], 16) and B.shape == (4, spec["rank_hint"])
                  and int(d["rank"]) == spec["rank_hint"], f"A{A.shape} B{B.shape}")

        # 用现有服务代码直接加载包内数据跑核对批
        pkg_svc = InferenceService(
            model_config_path=pkg_root / "config" / "model_config.json",
            registry_path=pkg_root / "config" / "adapters.json",
            weights_dir=pkg_root / "weights",
        )
        check_text = (pkg_root / "examples" / "migrated_check.txt").read_text(encoding="utf-8")
        parsed = parse_paste_text(check_text, 16)
        check("包内核对批解析出 8 个有效数据行（每线 4 行）",
              len([p for p in parsed if p.features is not None]) == 8, f"parsed={len(parsed)}")
        r_old = svc.process_text(check_text)
        r_pkg = pkg_svc.process_text(check_text)
        check("包内服务跑核对批 8 行全部成功",
              r_pkg["ok_rows"] == 8 and r_pkg["failed_rows"] == 0,
              f"ok={r_pkg['ok_rows']} failed={r_pkg['failed_rows']}")
        worst = 0.0
        pred_same = 0
        for a, b in zip(r_old["rows"], r_pkg["rows"]):
            za = np.asarray(a["logits"], dtype=np.float64)
            zb = np.asarray(b["logits"], dtype=np.float64)
            worst = max(worst, pairwise_max_diff(zb, za))
            pred_same += int(a["predicted"] == b["predicted"])
        check("包内推理 vs 旧线上模型：8 行类间 logits 差最大 < 1e-9", worst < 1e-9,
              f"max pairwise Δ={worst:.3e}")
        check("包内推理预测类别 8/8 与旧模型相同", pred_same == 8, f"same={pred_same}/8")
        SUMMARY["metrics"]["inproc_package_pairwise_diff"] = worst
    return result


# ---------------------------------------------------------------- 第 2 段：拒绝矩阵
def test_rejection_matrix() -> None:
    section("2. 整组退回矩阵：超秩 / 旧权重坏 / 上传与选择非法")
    svc = InferenceService()
    probes = default_probe_vectors(16, (ROOT / "examples" / "mixed_batch.txt").read_text(encoding="utf-8"))

    def run(raw: bytes, items):
        return plan_migration(
            model_cfg=svc.model_cfg, base=svc.base, registry_lines=svc.manager.registry,
            weights_dir=svc.weights_dir, upload_raw=raw, items=items, probes=probes,
        )

    def expect_group_reject(name, raw, items, expect):
        try:
            run(raw, items)
        except MigrationGroupRejected as exc:
            codes = {(p.get("line"), p.get("code")): p for p in exc.problems}
            ok = all((line, code) in codes for line, code in expect)
            detail = "; ".join(f"{p.get('line')}:{p.get('code')}" for p in exc.problems)
            check(name, ok, f"problems=[{detail}]")
            return exc.problems
        except MigrationError as exc:
            check(name, False, f"抛了 MigrationError {exc.code} 而非组拒绝: {exc.message[:80]}")
            return None
        else:
            check(name, False, "规划意外成功")
            return None

    rich = RICH_FX.read_bytes()
    stable = STABLE_FX.read_bytes()

    probs = expect_group_reject(
        "超秩拒绝：rich W + SMT cap1（needed=3）+ ASSY cap8 -> 整组 422 语义",
        rich, [{"line": "SMT-A1", "max_rank": 1}, {"line": "ASSY-B2", "max_rank": 8}],
        [("SMT-A1", "MIGRATION_RANK_EXCEEDED")],
    )
    if probs:
        p = next(p for p in probs if p["line"] == "SMT-A1")
        check("超秩错误明细给出 needed_rank=3 / max_rank=1 / 奇异值",
              p["details"]["needed_rank"] == 3 and p["details"]["max_rank"] == 1
              and len(p["details"]["singular_values"]) == 4,
              str(p["details"]))

    # 提秩到 3 后同一 rich W 整组成功（恢复路径）
    try:
        rec = run(rich, [{"line": "SMT-A1", "max_rank": 3}, {"line": "ASSY-B2", "max_rank": 8}])
        check("超秩后把 SMT 上限提到 3 -> 整组成功且实际秩=3",
              {l["line"]: l["actual_rank"] for l in rec["lines"]} == {"SMT-A1": 3, "ASSY-B2": 3},
              str({l["line"]: l["actual_rank"] for l in rec["lines"]}))
    except Exception as exc:  # noqa: BLE001
        check("超秩后提秩恢复成功", False, repr(exc))

    expect_group_reject(
        "旧权重问题：stable W + SMT(好) + PACK-C3(坏形状) -> 指出 PACK-C3 ADAPTER_SHAPE 并整组退回",
        stable, [{"line": "SMT-A1", "max_rank": 2}, {"line": "PACK-C3", "max_rank": 2}],
        [("PACK-C3", "ADAPTER_SHAPE")],
    )
    expect_group_reject(
        "仅勾选坏线 PACK-C3 -> 同样 ADAPTER_SHAPE 退回",
        stable, [{"line": "PACK-C3", "max_rank": 2}],
        [("PACK-C3", "ADAPTER_SHAPE")],
    )
    expect_group_reject(
        "未注册产线 GHOST -> MIGRATION_LINE_NOT_REGISTERED",
        stable, [{"line": "GHOST", "max_rank": 2}],
        [("GHOST", "MIGRATION_LINE_NOT_REGISTERED")],
    )
    expect_group_reject(
        "非法秩 cap=0 / cap=17 / 非整数 -> MIGRATION_RANK_LIMIT_INVALID",
        stable, [{"line": "SMT-A1", "max_rank": 0}, {"line": "ASSY-B2", "max_rank": 17}],
        [("SMT-A1", "MIGRATION_RANK_LIMIT_INVALID"), ("ASSY-B2", "MIGRATION_RANK_LIMIT_INVALID")],
    )

    # 上传层面错误（MigrationError）
    def expect_upload_error(name, raw, items, code):
        try:
            run(raw, items)
        except MigrationError as exc:
            check(name, exc.code == code, f"code={exc.code} expected={code}")
        except Exception as exc:  # noqa: BLE001
            check(name, False, f"异常类型 {type(exc).__name__}: {exc}")
        else:
            check(name, False, "规划意外成功")

    expect_upload_error("垃圾字节 -> MIGRATION_UPLOAD_NOT_NPZ",
                        b"not a npz file at all \x00\x01\x02",
                        [{"line": "SMT-A1", "max_rank": 2}], "MIGRATION_UPLOAD_NOT_NPZ")
    buf = __import__("io").BytesIO()
    np.savez(buf, foo=np.zeros((2, 2)))
    expect_upload_error("NPZ 缺 W 键 -> MIGRATION_W_MISSING", buf.getvalue(),
                        [{"line": "SMT-A1", "max_rank": 2}], "MIGRATION_W_MISSING")
    buf = __import__("io").BytesIO()
    np.savez(buf, W=np.zeros((3, 16)))
    expect_upload_error("W 形状错误 -> MIGRATION_W_SHAPE", buf.getvalue(),
                        [{"line": "SMT-A1", "max_rank": 2}], "MIGRATION_W_SHAPE")
    buf = __import__("io").BytesIO()
    Wbad = np.load(STABLE_FX)["W"].astype(np.float64)
    Wbad[0, 0] = np.nan
    np.savez(buf, W=Wbad)
    expect_upload_error("W 含 NaN -> MIGRATION_W_NONFINITE", buf.getvalue(),
                        [{"line": "SMT-A1", "max_rank": 2}], "MIGRATION_W_NONFINITE")
    buf = __import__("io").BytesIO()
    np.savez(buf, W=np.load(STABLE_FX)["W"], classes=np.array(["a", "b", "c", "d"]))
    expect_upload_error("类别顺序不符 -> MIGRATION_CLASS_ORDER_MISMATCH", buf.getvalue(),
                        [{"line": "SMT-A1", "max_rank": 2}], "MIGRATION_CLASS_ORDER_MISMATCH")
    expect_upload_error("空选择 -> MIGRATION_ITEMS_EMPTY", stable, [], "MIGRATION_ITEMS_EMPTY")


# ---------------------------------------------------------------- 第 3/4 段：HTTP
def test_http_and_package_server(main_port: int, pkg_port: int) -> None:
    section(f"3. HTTP 端到端（原权重服务 127.0.0.1:{main_port}）+ 线上不变性")
    main_log = open(MAIN_LOG, "wb")
    main_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app",
         "--host", "127.0.0.1", "--port", str(main_port), "--log-level", "info"],
        cwd=str(ROOT),
        env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1"},
        stdout=main_log, stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{main_port}"
    pkg_root: Path | None = None
    pkg_proc = None
    pkg_log_f = None
    try:
        if not wait_health(base):
            check("主服务健康检查", False, f"见 {MAIN_LOG}")
            return
        check("主服务就绪（原权重配置）", True)

        status, html = http_request("GET", base + "/")
        check("GET / 推理页 200 且含迁移页入口",
              status == 200 and "底模迁移页" in html and 'href="/migrate"' in html,
              f"status={status}")
        status, mhtml = http_request("GET", base + "/migrate")
        check("GET /migrate 迁移页 200 且含关键控件",
              status == 200 and "上传新版底模 W" in mhtml and "api/migration/plan" in mhtml
              and "最大 LoRA 秩" in mhtml, f"status={status} len={len(mhtml)}")

        status, lines = http_request("GET", base + "/api/migration/lines")
        check("GET /api/migration/lines 200 且 3 线状态正确",
              status == 200 and isinstance(lines, dict) and len(lines.get("lines", [])) == 3
              and {l["line"]: (l["valid"], l["old_rank"], l["error_code"]) for l in lines["lines"]}
              == {"SMT-A1": (True, 2, None), "ASSY-B2": (True, 8, None),
                  "PACK-C3": (False, None, "ADAPTER_SHAPE")},
              json.dumps({l["line"]: [l["valid"], l["old_rank"], l["error_code"]]
                          for l in lines.get("lines", [])}, ensure_ascii=False))

        status, fx = http_request("GET", base + "/api/migration/fixtures")
        fx_names = {f["name"] for f in fx.get("fixtures", [])} if isinstance(fx, dict) else set()
        check("GET /api/migration/fixtures 列出两个示例新 W",
              status == 200 and {"new_W_v2_stable.npz", "new_W_v3_rich.npz"} <= fx_names, str(fx_names))
        status, fx_bytes = (None, None)
        req = urllib.request.Request(base + "/api/migration/fixture/new_W_v2_stable.npz")
        with urllib.request.urlopen(req, timeout=10) as resp:
            fx_bytes = resp.read()
            fx_status = resp.status
        check("GET 示例夹具文件 200 且为 ZIP/NPZ", fx_status == 200 and fx_bytes[:2] == b"PK"
              and len(fx_bytes) == STABLE_FX.stat().st_size, f"{len(fx_bytes)} bytes")

        before_snap = snapshot_tree([ROOT / "weights", ROOT / "config"])
        status, state_before = http_request("GET", base + "/api/state")
        check("迁移前 /api/state 注册表 3 线、底模 base_head.npz",
              status == 200 and state_before["base_weight_file"] == "base_head.npz"
              and len(state_before["registry"]) == 3)

        # ---- 成功 multipart ----
        stable_bytes = STABLE_FX.read_bytes()
        status, plan = multipart_post(
            base + "/api/migration/plan",
            fields={"items": json.dumps([{"line": "SMT-A1", "max_rank": 2},
                                         {"line": "ASSY-B2", "max_rank": 8}])},
            files={"w_file": ("new_W_v2_stable.npz", stable_bytes, "application/octet-stream")},
        )
        check("HTTP POST /api/migration/plan 成功 200", status == 200 and plan.get("ok") is True,
              f"status={status} code={plan.get('error_code')}")
        mid = plan.get("migration_id", "")
        ranks = {l["line"]: (l["max_rank"], l["needed_rank"], l["actual_rank"]) for l in plan.get("lines", [])}
        check("HTTP 成功结果秩正确 SMT(2,2,2) ASSY(8,3,3)",
              ranks == {"SMT-A1": (2, 2, 2), "ASSY-B2": (8, 3, 3)}, str(ranks))
        http_worst = max(l["metrics"]["max_pairwise_logit_diff"] for l in plan["lines"])
        check("HTTP 迁移复核类间差 < 1e-9", http_worst < 1e-9, f"Δ={http_worst:.3e}")
        SUMMARY["metrics"]["http_migration_pairwise_diff"] = http_worst

        # ---- 下载 ZIP 并存档/解压 ----
        dl_url = base + plan["package"]["download_url"]
        with urllib.request.urlopen(dl_url, timeout=30) as resp:
            zip_bytes = resp.read()
            ctype = resp.headers.get("Content-Type", "")
            cd = resp.headers.get("Content-Disposition", "")
            dl_status = resp.status
        check("GET 迁移包下载 200 application/zip 且带附件名",
              dl_status == 200 and "application/zip" in ctype and mid in cd and zip_bytes[:2] == b"PK",
              f"ctype={ctype} cd={cd} bytes={len(zip_bytes)}")
        SAMPLE_ZIP.write_bytes(zip_bytes)
        check(f"成功迁移包已存档 {SAMPLE_ZIP.name}", SAMPLE_ZIP.stat().st_size == len(zip_bytes))

        pkg_tmp = Path(tempfile.mkdtemp(prefix="mig-pkg-http-"))
        pkg_root = safe_extract_zip(zip_bytes, pkg_tmp)
        check("HTTP 下载包解压到独立新目录且根目录唯一", pkg_root.is_dir() and pkg_tmp in pkg_root.parents)

        # ---- HTTP 拒绝：超秩 / 坏旧权重 / 垃圾 ----
        status, rej = multipart_post(
            base + "/api/migration/plan",
            fields={"items": json.dumps([{"line": "SMT-A1", "max_rank": 2},
                                         {"line": "ASSY-B2", "max_rank": 8}])},
            files={"w_file": ("new_W_v3_rich.npz", RICH_FX.read_bytes(), "application/octet-stream")},
        )
        rk_problem = next((p for p in rej.get("problems", []) if p.get("code") == "MIGRATION_RANK_EXCEEDED"), None)
        check("HTTP 超秩拒绝 422 且点名 SMT-A1 needed=3 cap=2、无 migration_id",
              status == 422 and rej.get("ok") is False and rk_problem is not None
              and rk_problem["line"] == "SMT-A1"
              and rk_problem["details"]["needed_rank"] == 3
              and rk_problem["details"]["max_rank"] == 2
              and "migration_id" not in rej,
              f"status={status} problems={[p.get('code') for p in rej.get('problems', [])]}")

        status, rej2 = multipart_post(
            base + "/api/migration/plan",
            fields={"items": json.dumps([{"line": "SMT-A1", "max_rank": 2},
                                         {"line": "PACK-C3", "max_rank": 2}])},
            files={"w_file": ("stable.npz", stable_bytes, "application/octet-stream")},
        )
        bad_problem = next((p for p in rej2.get("problems", []) if p.get("line") == "PACK-C3"), None)
        check("HTTP 旧权重坏 422 且点名 PACK-C3 ADAPTER_SHAPE",
              status == 422 and bad_problem is not None and bad_problem["code"] == "ADAPTER_SHAPE"
              and "秩不一致" in bad_problem["message"],
              f"status={status} codes={[p.get('code') for p in rej2.get('problems', [])]}")

        status, rej3 = multipart_post(
            base + "/api/migration/plan",
            fields={"items": json.dumps([{"line": "SMT-A1", "max_rank": 2}])},
            files={"w_file": ("garbage.npz", b"plain text not npz \x00\x01", "application/octet-stream")},
        )
        check("HTTP 非法 NPZ 422 MIGRATION_UPLOAD_NOT_NPZ",
              status == 422 and rej3.get("error_code") == "MIGRATION_UPLOAD_NOT_NPZ",
              f"status={status} code={rej3.get('error_code')}")

        status, _ = http_request("GET", base + "/api/migration/package/mig_20200101000000_deadbeef")
        check("不存在的迁移包 id -> 404", status == 404, f"status={status}")

        # ---- 线上不变性 ----
        after_snap = snapshot_tree([ROOT / "weights", ROOT / "config"])
        check("迁移调用后 weights/ 与 config/ 全部文件哈希不变（线上继续用原权重）",
              before_snap == after_snap,
              f"changed={sorted(set(before_snap.items()) ^ set(after_snap.items()))[:3]}")
        status, state_after = http_request("GET", base + "/api/state")
        check("迁移后 /api/state 仍是原底模 + 3 条注册表",
              status == 200 and state_after["base_weight_file"] == "base_head.npz"
              and len(state_after["registry"]) == 3
              and state_after["registry"][2]["line"] == "PACK-C3")
        example_text = (ROOT / "examples" / "mixed_batch.txt").read_text(encoding="utf-8")
        status, mixed = http_request("POST", base + "/api/predict/text", {"text": example_text})
        codes = {r["seq"]: r["error_code"] for r in mixed.get("rows", []) if not r["ok"]}
        check("迁移操作后线上混合批行为不变：5 成功/3 失败且错误落点 4/7/8",
              status == 200 and mixed.get("ok_rows") == 5 and mixed.get("failed_rows") == 3
              and codes == {4: "ADAPTER_SHAPE", 7: "ADAPTER_NOT_CONFIGURED",
                            8: "PARSE_DIM_MISMATCH"}, str(codes))

        # ---- 第 4 段：包内真实 uvicorn 服务（环境变量指向解压包） ----
        section(f"4. 迁移包解包后用现有服务启动（127.0.0.1:{pkg_port}，env 指向包内）并试跑推理")
        pkg_example = pkg_root / "examples" / "migrated_check.txt"
        pkg_env = {
            "WEIGHTS_DIR": str(pkg_root / "weights"),
            "REGISTRY_PATH": str(pkg_root / "config" / "adapters.json"),
            "MODEL_CONFIG_PATH": str(pkg_root / "config" / "model_config.json"),
            "EXAMPLE_FILE": str(pkg_example),
            "HOST": "127.0.0.1", "PORT": str(pkg_port),
        }
        pkg_log_f = open(PKG_LOG, "wb")
        pkg_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app",
             "--host", "127.0.0.1", "--port", str(pkg_port), "--log-level", "info"],
            cwd=str(ROOT),
            env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1", **pkg_env},
            stdout=pkg_log_f, stderr=subprocess.STDOUT,
        )
        pkg_base = f"http://127.0.0.1:{pkg_port}"
        if not wait_health(pkg_base):
            check("包内服务健康检查", False, f"见 {PKG_LOG}")
        else:
            check("包内服务（现有 app.main:app + 包内数据）启动并健康", True)
            status, pstate = http_request("GET", pkg_base + "/api/state")
            check("包内服务注册表仅 2 条选中产线、底模文件名 base_head.npz、类别顺序一致",
                  status == 200 and [r["line"] for r in pstate["registry"]] == ["SMT-A1", "ASSY-B2"]
                  and pstate["base_weight_file"] == "base_head.npz"
                  and pstate["classes"] == ["normal", "scratch", "dent", "stain"],
                  str([(r["line"], r["file"]) for r in pstate.get("registry", [])]))

            check_text = pkg_example.read_text(encoding="utf-8")
            status, r_pkg = http_request("POST", pkg_base + "/api/predict/text", {"text": check_text})
            status2, r_main = http_request("POST", base + "/api/predict/text", {"text": check_text})
            check("包内服务跑自带核对批 8 行全成功（HTTP 200）",
                  status == 200 and r_pkg.get("ok_rows") == 8 and r_pkg.get("failed_rows") == 0,
                  f"status={status} ok={r_pkg.get('ok_rows')} fail={r_pkg.get('failed_rows')}")
            worst = 0.0
            same_pred = 0
            for a, b in zip(r_main["rows"], r_pkg["rows"]):
                za = np.asarray(a["logits"], dtype=np.float64)
                zb = np.asarray(b["logits"], dtype=np.float64)
                worst = max(worst, pairwise_max_diff(zb, za))
                same_pred += int(a["predicted"] == b["predicted"])
            check("包内服务核对批 vs 原权重主服务：类间 logits 差最大 < 1e-9", worst < 1e-9,
                  f"max pairwise Δ={worst:.3e}")
            check("包内服务核对批预测 8/8 与原服务一致", same_pred == 8, f"{same_pred}/8")
            SUMMARY["metrics"]["package_server_check_pairwise_diff"] = worst

            # 随机新向量双服务对比（包内推理的独立探针）
            rng = np.random.default_rng(20261203 + 55)
            batch = []
            for line, n in (("SMT-A1", 5), ("ASSY-B2", 5)):
                for _ in range(n):
                    x = rng.normal(size=16)
                    batch.append(f"{line}," + ",".join(f"{v:.17g}" for v in x))
            rtext = "\n".join(batch)
            st1, rm = http_request("POST", base + "/api/predict/text", {"text": rtext})
            st2, rp = http_request("POST", pkg_base + "/api/predict/text", {"text": rtext})
            check("随机 10 行批：两服务均 200 且全成功",
                  st1 == 200 and st2 == 200 and rm.get("failed_rows") == 0 and rp.get("failed_rows") == 0,
                  f"statuses={st1},{st2} fails={rm.get('failed_rows')},{rp.get('failed_rows')}")
            worst_r = 0.0
            for a, b in zip(rm["rows"], rp["rows"]):
                za = np.asarray(a["logits"], dtype=np.float64)
                zb = np.asarray(b["logits"], dtype=np.float64)
                worst_r = max(worst_r, pairwise_max_diff(zb, za))
            check("随机批包内服务 vs 原服务类间差最大 < 1e-9（超秩之外的通用一致性）",
                  worst_r < 1e-9, f"max pairwise Δ={worst_r:.3e}")
            SUMMARY["metrics"]["package_server_random_pairwise_diff"] = worst_r

            status, mpage = http_request("GET", pkg_base + "/migrate")
            check("包内服务同样提供迁移页（同一套 app 代码）",
                  status == 200 and "底模新版 W 迁移页" in mpage)

        # 保留 pkg_root 路径到摘要（临时目录在脚本结束后由系统清理；样本 zip 已存档）
        SUMMARY["package_extract_dir"] = str(pkg_root)
    finally:
        if pkg_proc is not None and pkg_log_f is not None:
            stop_server(pkg_proc, pkg_log_f)
        stop_server(main_proc, main_log)


# ---------------------------------------------------------------- 第 5 段：工程核对
def test_engineering_checks() -> None:
    section("5. 工程核对：内联 JS 语法 / Compose 与依赖")
    node = shutil.which("node")
    if node:
        for name in ("index.html", "migrate.html"):
            html = (ROOT / "app" / "static" / name).read_text(encoding="utf-8")
            scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.S)
            js_path = REPORT_DIR / f".{name}.extracted.js"
            js_path.write_text("\n".join(scripts), encoding="utf-8")
            proc = subprocess.run([node, "--check", str(js_path)], capture_output=True, text=True)
            check(f"{name} 内联 JS 通过 node --check", proc.returncode == 0,
                  proc.stderr.strip()[:200] or "syntax OK")
            js_path.unlink(missing_ok=True)
    else:
        out("  [SKIP] 未找到 node，跳过内联 JS 语法检查")

    try:
        import yaml  # PyYAML 随 uvicorn[standard] 安装
        compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
        svc = compose["services"]["defect-lora-web"]
        check("docker-compose.yml YAML 可解析且服务/端口/构建上下文齐备",
              svc["build"]["context"] == "." and "8000:8000" in svc["ports"]
              and svc.get("healthcheck") is not None,
              f"image={svc.get('image')}")
    except Exception as exc:  # noqa: BLE001
        check("docker-compose.yml 可解析", False, repr(exc))

    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    check("requirements.txt 含 python-multipart（FastAPI 文件上传必需）",
          "python-multipart" in req)
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    check("Dockerfile 基于 python:3.11-slim 且 COPY app/config/weights",
          "python:3.11-slim" in dockerfile and "COPY app /app/app" in dockerfile
          and "COPY weights /app/weights" in dockerfile)
    check("迁移夹具文件齐备", STABLE_FX.is_file() and RICH_FX.is_file(),
          f"{STABLE_FX.stat().st_size if STABLE_FX.exists() else 0}/{RICH_FX.stat().st_size if RICH_FX.exists() else 0} bytes")
    check("README 已记载迁移功能", "迁移" in (ROOT / "README.md").read_text(encoding="utf-8"))


def main() -> int:
    global PASS, FAIL
    out(f"迁移核对开始 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    out(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | root={ROOT}")
    out(f"夹具：{STABLE_FX.name} / {RICH_FX.name}")

    for fn in (test_inprocess_success_and_package, test_rejection_matrix):
        try:
            fn()
        except Exception:  # noqa: BLE001
            import traceback
            out(f"  [ERROR] {fn.__name__} 段异常：")
            out(traceback.format_exc())
            FAIL += 1

    main_port = int(os.environ.get("VERIFY_MIG_PORT", "8766"))
    pkg_port = int(os.environ.get("PKG_PORT", "8767"))
    try:
        test_http_and_package_server(main_port, pkg_port)
    except Exception:  # noqa: BLE001
        import traceback
        out("  [ERROR] HTTP/包服务段异常：")
        out(traceback.format_exc())
        FAIL += 1

    try:
        test_engineering_checks()
    except Exception:  # noqa: BLE001
        import traceback
        out("  [ERROR] 工程核对段异常：")
        out(traceback.format_exc())
        FAIL += 1

    section("核对汇总")
    out(f"PASS={PASS}  FAIL={FAIL}")
    SUMMARY["pass"] = PASS
    SUMMARY["fail"] = FAIL
    SUMMARY["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    SUMMARY_PATH.write_text(json.dumps(SUMMARY, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_PATH.write_text("\n".join(BUF) + "\n", encoding="utf-8")
    out(f"完整日志：{REPORT_PATH}")
    out(f"摘要：{SUMMARY_PATH}")
    out(f"成功包存档：{SAMPLE_ZIP}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
