#!/usr/bin/env python3
"""生成底模迁移页用的“新版 W”示例 NPZ（不改动线上 weights/ 原权重）。

产物（写入 <root>/examples/migration/）：
  new_W_v2_stable.npz   常规新版：W_new = W_old + 类常数行偏移 q（所有类别行加同一
                        向量，KΔW=0，不改变类间差结构）；并携带一个“诱饵 b”，
                        用于验证迁移始终沿用线上原偏置。此例下 SMT-A1(r旧=2)
                        所需迁移秩=2、ASSY-B2 所需秩=3，按默认上限 2/8 可整组成功。
  new_W_v3_rich.npz     大幅改版：W_new = W_old + 全对比随机 ΔW（KΔW 秩=3），
                        两条线目标对比秩均为 3；SMT-A1 若按默认上限 2 提交会触发
                        MIGRATION_RANK_EXCEEDED（需把上限提到 ≥3 才成功），
                        供“超秩拒绝”核对与页面演示。

仅依赖 NumPy。用法：
  python3 scripts/generate_migration_fixture.py [--out-root DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SEED_BASE = 20261203
D = 16
C = 4


def write_npz(path: Path, **arrays: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    print(f"  wrote {path} ({path.stat().st_size} bytes)")


def contrast_rank(T: np.ndarray) -> tuple[int, list[float]]:
    sv = np.linalg.svd(T, compute_uv=False)
    eps_tol = max(T.shape) * np.finfo(np.float64).eps * float(sv[0]) if sv[0] > 0 else 0.0
    tol = max(eps_tol, 1e-12)
    return int(np.count_nonzero(sv > tol)), [float(x) for x in sv]


def main() -> int:
    ap = argparse.ArgumentParser(description="生成迁移页新版 W 示例 NPZ")
    ap.add_argument("--out-root", default=str(Path(__file__).resolve().parents[1]))
    args = ap.parse_args()
    root = Path(args.out_root).resolve()
    cfg = json.loads((root / "config" / "model_config.json").read_text(encoding="utf-8"))
    classes = cfg["classes"]
    base_path = root / "weights" / cfg.get("base_weight_file", "base_head.npz")
    old = np.load(base_path, allow_pickle=False)
    W0 = np.asarray(old["W"], dtype=np.float64)
    b0 = np.asarray(old["b"], dtype=np.float64)
    assert W0.shape == (C, D), W0.shape
    assert b0.shape == (C,), b0.shape

    out_dir = root / "examples" / "migration"
    out_dir.mkdir(parents=True, exist_ok=True)
    K = np.eye(C) - np.ones((C, C)) / C

    # 各旧适配器的有效矩阵 P_old，用于打印目标秩
    old_lines = {
        "SMT-A1": ("weights/lora_smt_a1_r2.npz",),
        "ASSY-B2": ("weights/lora_assy_b2_r8.npz",),
    }
    p_old: dict[str, np.ndarray] = {}
    for line, (rel,) in old_lines.items():
        d = np.load(root / rel, allow_pickle=False)
        A = np.asarray(d["A"], dtype=np.float64)
        B = np.asarray(d["B"], dtype=np.float64)
        alpha = float(np.asarray(d["alpha"]).item()) if "alpha" in d else 1.0
        p_old[line] = (alpha / A.shape[0]) * B @ A

    # ---- 夹具 A：类常数偏移的“常规新版 W” ----
    rng_a = np.random.default_rng(SEED_BASE + 101)
    q = rng_a.normal(0.0, 0.35, size=D)
    dW_const = np.tile(q, (C, 1))  # 每行相同 -> K dW = 0
    W_stable = W0 + dW_const
    # 诱饵偏置：上传 NPZ 带一个明显不同的 b，迁移必须忽略它、沿用 b0
    b_decoy_stable = b0 + rng_a.normal(0.0, 1.5, size=C)
    write_npz(
        out_dir / "new_W_v2_stable.npz",
        W=W_stable.astype(np.float64),
        b=b_decoy_stable.astype(np.float64),
        classes=np.array(classes),
        note=np.array("stable new base: class-constant shift only; b is a decoy"),
    )

    # ---- 夹具 B：全对比随机改版 W（超秩场景） ----
    rng_b = np.random.default_rng(SEED_BASE + 202)
    dW_rich = rng_b.normal(0.0, 0.9, size=(C, D))
    W_rich = W0 + dW_rich
    b_decoy_rich = b0 + np.array([3.0, -2.0, 1.5, -1.0])
    write_npz(
        out_dir / "new_W_v3_rich.npz",
        W=W_rich.astype(np.float64),
        b=b_decoy_rich.astype(np.float64),
        classes=np.array(classes),
        note=np.array("rich new base: full-contrast change; rank-cap rejection fixture"),
    )

    # ---- 打印两种 W 下每条线的迁移所需秩，便于核对 ----
    for name, Wnew in (("v2-stable", W_stable), ("v3-rich", W_rich)):
        print(f"\n[{name}] rank(K dW) = {contrast_rank(K @ (Wnew - W0))[0]}")
        for line, P in p_old.items():
            T = K @ (W0 + P - Wnew)
            r, sv = contrast_rank(T)
            print(f"  {line}: needed_rank={r} singular_values={[round(x, 6) for x in sv]}")

    print(f"\nDone. 示例新 W 已写入 {out_dir}")
    print("页面迁移时：v2-stable 勾选 SMT-A1 上限 2 + ASSY-B2 上限 8 应成功；")
    print("v3-rich 对 SMT-A1 填上限 2 应超秩拒绝（填 3 可成功）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
