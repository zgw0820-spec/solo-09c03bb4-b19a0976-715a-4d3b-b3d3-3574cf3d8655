"""FastAPI 入口：页面 + 文本/JSON 批量推理 + 运行状态 + 底模迁移页与迁移包下载。

启动：
  本地：python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
  容器：docker compose up --build
"""
from __future__ import annotations

import json
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from . import __version__, config
from .engine import InferenceService
from .migration import (
    MigrationError,
    MigrationGroupRejected,
    MigrationPackageStore,
    default_probe_vectors,
    inspect_registry_lines,
    plan_migration,
    valid_migration_id,
)

logger = logging.getLogger("defect-lora")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

service: InferenceService | None = None
# 迁移包只存进程内存下载槽；迁移计算本身绝不改动线上权重/注册表/服务状态
migration_store = MigrationPackageStore(keep=config.MIGRATION_STORE_KEEP)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    logger.info("加载模型配置 %s", config.MODEL_CONFIG_PATH)
    service = InferenceService(
        model_config_path=config.MODEL_CONFIG_PATH,
        registry_path=config.REGISTRY_PATH,
        weights_dir=config.WEIGHTS_DIR,
    )
    logger.info("共享底模就绪: %s W=%s", service.base.file, service.base.W.shape)
    for item in service.manager.registry_view():
        logger.info("注册表产线 %-12s -> %s exists=%s%s",
                    item["line"], item["file"], item["file_exists"],
                    f" ({item['size_bytes']} bytes)" if item["file_exists"] else "  <-- 缺失")
    logger.info("服务启动完成，页面: http://%s:%s/", config.HOST, config.PORT)
    yield


app = FastAPI(
    title="多产线缺陷分类 LoRA 推理平台",
    version=__version__,
    description="共享 NumPy 线性分类底模 + 每产线独立 LoRA；每批一次底模前向，LoRA 单槽驻留。",
    lifespan=lifespan,
)


class TextRequest(BaseModel):
    text: str = Field(..., description="多行粘贴文本：每行 产线名 + 16 维特征向量")


class RowInput(BaseModel):
    line: str = Field(default="", description="产线名，需在 adapters.json 注册")
    features: list[Any] = Field(default_factory=list, description="特征向量（长度 16 的数字数组）")


class RowsRequest(BaseModel):
    rows: list[RowInput] = Field(default_factory=list)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(config.STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")


@app.get("/migrate", include_in_schema=False)
def migrate_page() -> FileResponse:
    return FileResponse(config.STATIC_DIR / "migrate.html", media_type="text/html; charset=utf-8")


@app.get("/migration", include_in_schema=False)
def migration_page_alias() -> FileResponse:
    """迁移页的别名路径（/migrate 为主路径，导航与文档均使用它）。"""
    return FileResponse(config.STATIC_DIR / "migrate.html", media_type="text/html; charset=utf-8")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> JSONResponse:
    return JSONResponse(status_code=204, content=None)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "service_loaded": service is not None,
        "feature_dim": service.dim if service else None,
    }


@app.get("/api/state")
def state() -> dict[str, Any]:
    assert service is not None, "service not initialized"
    return service.state()


@app.get("/api/example")
def example() -> dict[str, str]:
    try:
        text = config.EXAMPLE_FILE.read_text(encoding="utf-8")
    except OSError as exc:
        return JSONResponse(status_code=404, content={"detail": f"示例文件不可读: {exc}"})
    return {"text": text, "path": str(config.EXAMPLE_FILE)}


@app.post("/api/predict/text")
def predict_text(req: TextRequest) -> dict[str, Any]:
    assert service is not None, "service not initialized"
    if not req.text or not req.text.strip():
        return JSONResponse(status_code=400, content={"detail": "粘贴内容为空：请输入至少一行“产线名 + 特征向量”"})
    if len(req.text.encode("utf-8")) > config.MAX_TEXT_BYTES:
        return JSONResponse(status_code=413,
                             content={"detail": f"文本过大，上限 {config.MAX_TEXT_BYTES} 字节"})
    # 行数上限在解析后由引擎自然处理；这里先做粗粒度保护
    line_count = sum(1 for ln in req.text.splitlines() if ln.strip() and not ln.strip().startswith("#"))
    if line_count > config.MAX_ROWS:
        return JSONResponse(status_code=413,
                             content={"detail": f"行数 {line_count} 超过单批上限 {config.MAX_ROWS}"})
    result = service.process_text(req.text)
    logger.info("batch=%s mode=text rows=%d ok=%d failed=%d base_forward=1 adapter_loaded=%d",
                result["batch_id"], result["total_rows"], result["ok_rows"],
                result["failed_rows"], result["adapter_load_count"])
    return result


@app.post("/api/predict")
def predict_rows(req: RowsRequest) -> dict[str, Any]:
    assert service is not None, "service not initialized"
    if not req.rows:
        return JSONResponse(status_code=400, content={"detail": "rows 为空：请提交至少一行"})
    if len(req.rows) > config.MAX_ROWS:
        return JSONResponse(status_code=413,
                             content={"detail": f"行数 {len(req.rows)} 超过单批上限 {config.MAX_ROWS}"})
    result = service.process_rows([r.model_dump() for r in req.rows])
    logger.info("batch=%s mode=json rows=%d ok=%d failed=%d base_forward=1 adapter_loaded=%d",
                result["batch_id"], result["total_rows"], result["ok_rows"],
                result["failed_rows"], result["adapter_load_count"])
    return result


# ======================================================================
# 底模迁移页：上传新版 W -> 勾选产线 + 最大秩 -> 整组校验 -> 迁移包下载
# 所有迁移计算都是离线的：不写 weights/config，不触碰线上 service 的权重。
# ======================================================================
@app.get("/api/migration/lines")
def migration_lines() -> dict[str, Any]:
    assert service is not None, "service not initialized"
    lines = inspect_registry_lines(
        service.manager.registry, service.weights_dir, service.dim,
        service.base.num_classes,
    )
    return {
        "feature_dim": service.dim,
        "num_classes": service.base.num_classes,
        "classes": service.base.classes,
        "class_labels_zh": service.base.labels_zh,
        "old_base_file": service.base.file,
        "max_rank_default": service.dim,
        "tolerance": {
            "pairwise_logit_diff": config.MIGRATION_PAIRWISE_LOGIT_TOL,
            "prob_diff": config.MIGRATION_PROB_TOL,
        },
        "lines": lines,
    }


@app.get("/api/migration/fixtures")
def migration_fixtures() -> dict[str, Any]:
    """列出仓库自带的“新版 W”示例 NPZ（页面一键载入，便于试跑）。"""
    out: list[dict[str, Any]] = []
    fdir = config.MIGRATION_FIXTURE_DIR
    if fdir.exists():
        for path in sorted(fdir.glob("*.npz")):
            out.append({
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "download_url": f"/api/migration/fixture/{path.name}",
            })
    return {"dir": str(fdir), "fixtures": out}


@app.get("/api/migration/fixture/{name}")
def migration_fixture_file(name: str):
    if not re.fullmatch(r"[A-Za-z0-9._-]+\.npz", name):
        return JSONResponse(status_code=404, content={"detail": "示例文件不存在"})
    fdir = config.MIGRATION_FIXTURE_DIR.resolve()
    path = (config.MIGRATION_FIXTURE_DIR / name).resolve()
    try:
        path.relative_to(fdir)
    except ValueError:
        return JSONResponse(status_code=404, content={"detail": "示例文件不存在"})
    if not path.is_file():
        return JSONResponse(status_code=404, content={"detail": f"示例文件 {name} 不存在"})
    return FileResponse(path, media_type="application/octet-stream", filename=name)


@app.post("/api/migration/plan")
async def migration_plan(
    w_file: UploadFile = File(..., description="含新版 W 的 NPZ（键 W，形状 C×D）"),
    items: str = Form(..., description='JSON 数组：[{"line":"SMT-A1","max_rank":2}, ...]'),
):
    assert service is not None, "service not initialized"

    raw = await w_file.read()
    if len(raw) > config.MIGRATION_MAX_UPLOAD_BYTES:
        return JSONResponse(status_code=413, content={
            "ok": False,
            "error_code": "MIGRATION_UPLOAD_TOO_LARGE",
            "message": f"上传 NPZ 过大：{len(raw)} 字节，上限 {config.MIGRATION_MAX_UPLOAD_BYTES} 字节",
        })

    try:
        selections = json.loads(items)
    except json.JSONDecodeError as exc:
        return JSONResponse(status_code=422, content={
            "ok": False,
            "error_code": "MIGRATION_ITEMS_BAD_JSON",
            "message": f"items 不是合法 JSON：{exc}",
            "problems": [{"line": None, "stage": "selection",
                          "code": "MIGRATION_ITEMS_BAD_JSON", "message": str(exc)}],
        })

    example_text = None
    try:
        example_text = config.EXAMPLE_FILE.read_text(encoding="utf-8")
    except OSError:
        example_text = None
    probes = default_probe_vectors(service.dim, example_text)

    try:
        result = plan_migration(
            model_cfg=service.model_cfg,
            base=service.base,
            registry_lines=service.manager.registry,
            weights_dir=service.weights_dir,
            upload_raw=raw,
            items=selections,
            probes=probes,
            pair_tol=config.MIGRATION_PAIRWISE_LOGIT_TOL,
            prob_tol=config.MIGRATION_PROB_TOL,
        )
    except MigrationGroupRejected as exc:
        logger.warning("迁移整组退回：%d 个问题", len(exc.problems))
        return JSONResponse(status_code=422, content={
            "ok": False,
            "error_code": exc.code,
            "message": exc.message,
            "problems": exc.problems,
        })
    except MigrationError as exc:
        logger.warning("迁移请求被拒绝：%s %s", exc.code, exc.message)
        return JSONResponse(status_code=422, content={
            "ok": False,
            "error_code": exc.code,
            "message": exc.message,
            "problems": exc.problems,
        })

    zip_bytes = result.pop("zip_bytes")
    mid = result["migration_id"]
    migration_store.save(mid, result["package"], zip_bytes)
    logger.info("迁移成功 %s：%d 条线 %s，包 %d 字节",
                mid, len(result["lines"]),
                [(ln["line"], ln["actual_rank"]) for ln in result["lines"]],
                result["package"]["size_bytes"])
    return result


@app.get("/api/migration/package/{mid}")
def migration_package(mid: str):
    if not valid_migration_id(mid):
        return JSONResponse(status_code=404, content={"detail": "迁移包不存在或链接已失效"})
    item = migration_store.get(mid)
    if item is None:
        return JSONResponse(
            status_code=404,
            content={"detail": "迁移包不在服务内存中（服务可能已重启）；请重新执行迁移生成"},
        )
    meta, zip_bytes = item
    filename = meta.get("filename") or f"migration_package_{mid}.zip"
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
