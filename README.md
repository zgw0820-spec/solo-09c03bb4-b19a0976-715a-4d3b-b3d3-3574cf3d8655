# 多产线缺陷分类 LoRA 推理平台（FastAPI + NumPy + Docker Compose）

不同产线共用**同一个**缺陷分类底模（固定 NumPy 线性分类头），每条产线挂自己的 LoRA
权重。推理运维在网页文本框里粘贴多行「产线名 + 特征向量」，一次提交整批；服务保证：

- **每个提交批次底模只做一次前向**：本批所有有效行堆叠成一个矩阵，一次 `X @ W0.T + b0`；
- **服务内存中同一时刻最多保留一套 LoRA 权重**：`AdapterManager` 只有一个驻留槽，
  换线即淘汰，加载/驻留/计算在同一把锁内完成，两个批次同时提交也不会共存两套适配器；
- **按原行序返回分数**，批量计算与逐行单跑数学等价（实测最大 logits 偏差 ~3.6e-15）；
- **权重读不到 / 损坏 / 形状不对时，只把依赖该适配器的产线行标为失败**，其他行正常出分；
  粘贴格式错误同样逐行隔离；
- 页面实时显示**本批底模前向次数、本批适配器加载次数**，以及服务累计计数和当前单槽驻留的 LoRA；
- 仓库自带 **两套不同秩的可用权重（r=2、r=8）和一套坏权重（A/B 秩不一致）**，
  另含未注册产线、维度错误行的混合示例，可直接试跑。
- **底模换新版 W 时新增独立「底模迁移」页（`/migrate`，主页右上角入口）**：
  上传含新版 W 的 NPZ，勾选已注册产线并为每条填写**最大 LoRA 秩**；沿用线上原偏置
  `b0` 与类别顺序，按「同一合法特征向量下任意两类 logits 差值与旧模型一致（允许浮点
  舍入）」的验收口径，用对比子空间 SVD 为每条线构造**最小充分秩**的新 LoRA。
  所选线旧权重损坏、或在秩上限内保不住原概率，就逐线指出问题（含所需秩/上限）并
  **整组退回、不生成包**；成功时列出各线实际秩与实测误差，并提供**迁移包 ZIP**
  （包内新底模 `base_head.npz`=新 W+原 b、各线新 LoRA、只含所选线的
  `config/adapters.json`、原样 `model_config.json`、`manifest.json`、核对批与使用
  说明），解包后用现有服务代码（环境变量指向包内目录，或 Docker 挂载镜像）即可跑
  所选产线。**迁移计算只读旧权重、只在内存打包，线上推理始终继续使用原权重。**

## 目录结构

```
/workspace
├── app/
│   ├── main.py              # FastAPI 路由：/、/migrate、/api/health、/api/state、/api/example、
│   │                        #   POST /api/predict/text、POST /api/predict、
│   │                        #   GET /api/migration/lines|fixtures|fixture/{name}、
│   │                        #   POST /api/migration/plan（multipart 上传新 W）、
│   │                        #   GET /api/migration/package/{id}（迁移包下载）
│   ├── engine.py            # NumPy 底模 BaseHead、LoRA Adapter、共享 NPZ 校验
│   │                        #   load_adapter_npz、单槽 AdapterManager、Stats、
│   │                        #   InferenceService 批处理编排与行级失败隔离
│   ├── migration.py         # 【新增】迁移核心：新 W 校验、旧线巡检、对比矩阵 K=I−11ᵀ/C、
│   │                        #   SVD 最小秩构造、探针数值复核、迁移包 ZIP/manifest 构建、下载槽
│   ├── parsing.py           # 多行粘贴解析（逗号/空格/制表符/分号分隔，逐行容错）
│   ├── config.py            # 路径/端口/上限/迁移阈值，全部可用环境变量覆盖
│   └── static/
│       ├── index.html       # 推理单页（原生 HTML/CSS/JS，无外部 CDN，离线可用；右上角迁移入口）
│       └── migrate.html     # 【新增】底模迁移页：上传新 W、勾选产线+最大秩、结果/问题/下载
├── config/
│   ├── model_config.json    # D=16、C=4、类别名（normal/scratch/dent/stain + 中文）
│   └── adapters.json        # 产线 -> LoRA 权重文件注册表（含中文说明；线上始终用此原注册表）
├── weights/
│   ├── base_head.npz                # 线上共享固定线性分类头 W0(4,16)+b0(4)（迁移不改动）
│   ├── lora_smt_a1_r2.npz           # SMT-A1 可用 LoRA，秩 r=2
│   ├── lora_assy_b2_r8.npz          # ASSY-B2 可用 LoRA，秩 r=8（不同秩）
│   └── lora_pack_c3_bad.npz         # PACK-C3 坏权重：A(2,16) 与 B(4,3) 秩不一致
├── examples/
│   ├── mixed_batch.txt         # 8 行混合示例（5 好行 / 坏权重 / 未注册 / 维度错）
│   └── migration/              # 【新增】迁移页示例新 W 夹具（generate_migration_fixture.py 生成）
│       ├── new_W_v2_stable.npz   # 常规新版（类常数偏移；SMT 需秩2、ASSY 需秩3，默认上限成功）
│       └── new_W_v3_rich.npz      # 大幅改版（对比秩=3；SMT 上限2 触发超秩拒绝，上限3 成功）
├── scripts/
│   ├── generate_weights.py          # 固定种子重新生成全部线上权重与示例
│   ├── generate_migration_fixture.py# 【新增】生成 examples/migration 两个新 W 夹具并打印所需秩
│   ├── verify.py                     # 交付核对：73 项检查（一致性/隔离/并发/HTTP）
│   └── verify_migration.py          # 【新增】迁移核对：65 项（数学/拒绝矩阵/HTTP/包内真实服务/超秩）
├── reports/                          # 验证产物（verify-output.txt、verify-migration-output.txt 等）
├── requirements.txt                  # 【更新】新增 python-multipart（文件上传）
├── Dockerfile
├── docker-compose.yml
├── .dockerignore / .gitignore
└── README.md
```

## 用 Docker Compose 启动（推荐）

```bash
# 在项目根目录（含 docker-compose.yml）
docker compose up --build
# 浏览器打开 http://localhost:8000        （推理工作台）
# 浏览器打开 http://localhost:8000/migrate （底模新版 W 迁移页）
# 停止： docker compose down
```

- 镜像内已 COPY 全部代码与权重；`docker-compose.yml` 额外把 `./weights`、`./config`、
  `./examples` 以**只读挂载**进容器，替换权重或改 `adapters.json` 后
  `docker compose restart`（或 `up -d`）即可生效，无需重建镜像。
- 容器内置 `HEALTHCHECK`（探测 `/api/health`），`docker compose ps` 可看健康状态。
- 端口默认 `8000:8000`，可用 compose 的 ports 映射改宿主端口。

## 本地直接运行（无 Docker 时）

```bash
python3 -m pip install -r requirements.txt        # 仅 numpy / fastapi / uvicorn
python3 scripts/generate_weights.py                  # 权重已随仓提供，一般无需重跑
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
# 打开 http://127.0.0.1:8000
```

## 网页使用

1. 打开页面，顶部五张卡片显示：**本批底模前向次数**、**本批适配器加载次数**、
   服务累计底模前向、累计 LoRA 加载/失败、当前单槽驻留的产线与秩（每 4 秒自动刷新 `/api/state`）。
2. 点「填入混合示例」载入 `examples/mixed_batch.txt`，或直接粘贴自己的多行数据。
3. 点「提交推理」（或 `Ctrl/Cmd+Enter`）。结果表按原行序给出：状态、预测类别（中文+英文）、
   置信度条、四类概率迷你条、所用 LoRA 秩/文件/加载状态、失败原因；下方可展开完整 JSON。

粘贴格式（每行一条，产线名在前，恰好 16 个浮点数）：

```text
SMT-A1,0.12,-0.34,0.56,...,0.78
ASSY-B2 0.11 -0.22 0.33 ... -0.05
贴片一线: 0.1, 0.2, ..., 0.3
# 这是注释行，空行忽略
```

支持逗号、空格、制表符、分号、冒号作为分隔；中文产线名也可（需在 `config/adapters.json`
注册同一名字）。

## API

```bash
# 文本批量（网页用的就是这个）
curl -X POST http://localhost:8000/api/predict/text \
  -H 'Content-Type: application/json' \
  -d '{"text":"SMT-A1,0.1,0.2,...（16 维）\nPACK-C3,0.1,0.2,..."}'

# 结构化 JSON 批量
curl -X POST http://localhost:8000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"rows":[{"line":"SMT-A1","features":[0.1,...,0.1]}]}'

curl http://localhost:8000/api/state      # 计数、单槽驻留、注册表与文件存在性
curl http://localhost:8000/api/example     # 混合示例文本
curl http://localhost:8000/api/health
```

响应关键字段：`base_forward_count`（本批恒为 1，除非没有任何有效行则为 0）、
`adapter_load_count`（本批实际成功读盘加载的适配器数；命中单槽驻留不计）、
`adapter_load_failures`、`adapter_events`（每个产线分组的 loaded/resident_hit/failed 与原因）、
`rows[]`（严格按输入序，含 `ok/predicted/predicted_zh/score/probs/logits/adapter/error_code/error`）、
`counters`（进程级累计）、`resident`（当前唯一驻留适配器）。

错误码：`PARSE_LINE_NAME_MISSING`、`PARSE_NO_VALUES`、`PARSE_INVALID_NUMBER`、
`PARSE_DIM_MISMATCH`、`ADAPTER_NOT_CONFIGURED`、`ADAPTER_NOT_FOUND`、
`ADAPTER_UNREADABLE`、`ADAPTER_SHAPE`。空文本/超大批次返回 HTTP 400/413；
底模本身缺失属服务级故障（启动即失败或健康检查异常），因为它是所有行的共同依赖。

## 底模新版 W 迁移页（`/migrate`）

### 要解决的问题

共享底模从旧版 `W_old` 换成新版 `W_new` 后，已经验收的产线（旧底模 + 各自旧 LoRA）
仍必须给出原来的分类概率。迁移页把这件事做成一个**整组事务**：一次上传新 W、勾选
若干产线并填写每条的**最大 LoRA 秩**，平台逐条校验/构造/复核；只要有一条线不满足，
就明确指出「哪条线、什么问题」，**整组退回、不生成任何包**；全部通过才给出各线实际
秩并提供迁移包下载。线上推理服务的权重与注册表全程不变（迁移是独立的离线计算，
包只在服务内存下载槽中短暂保留）。

### 页面操作

1. 打开 `http://localhost:8000/migrate`（推理页右上角「底模迁移页 →」也可进入）。
2. 第 1 步选择含新版 W 的 `.npz`（键 `W`，形状 `(C=4, D=16)`，行顺序与
   `normal/scratch/dent/stain` 一致；NPZ 里若带 `b`/`classes`：`b` 一律忽略、
   偏置沿用线上原 `b0`，`classes` 若存在且与配置顺序不符会直接拒绝）。
   没有文件时可点页面上的两个仓库夹具一键载入：
   `examples/migration/new_W_v2_stable.npz`（常规改版）与
   `new_W_v3_rich.npz`（大幅改版，超秩演示）。
3. 第 2 步在产线表勾选产线（默认勾选权重完好的 SMT-A1、ASSY-B2；坏线 PACK-C3
   带红色 `ADAPTER_SHAPE` 状态，也可主动勾选以复现整组退回），并为每条填
   最大秩（1–16，默认旧秩）。
4. 点「执行迁移校验 · 生成迁移包」。成功后结果表列出每条线的
   **旧秩 / 填报上限 / 所需秩 / 实际秩 / 最大类间 logits 差 / 最大概率差 /
   argmax 一致率**，并出现「下载迁移包 ZIP」按钮与解包运行说明；失败则按产线
   列出问题卡片（错误码、原因、所需秩 vs 上限、奇异值等明细）。

### 数学口径（为什么秩上限最多只需要 3）

旧产线有效矩阵 `P_old = (α_old/r_old)·B_old·A_old`，旧模型
`z_old = W_old·x + b0 + P_old·x`；新模型
`z_new = W_new·x + b0 + P_new·x`，要求任意两类 logits 差一致。引入中心化对比
矩阵 `K = I − 11ᵀ/C`（秩 `C−1=3`，`Kz` 保留全部类间差且幂等），等价条件为

```
K P_new = K (W_old + P_old − W_new) = K M =: T     # T 形状 (C,D)，秩 ≤ C−1 = 3
```

- 对 `T` 做 SVD 并按机器精度阈值定秩 `r_need`；若 `r_need > 填报最大秩`，
  数学上不可能在该秩上限内对齐类间差（`rank(KP_new) ≤ rank(P_new) ≤ cap`），
  该线判 `MIGRATION_RANK_EXCEEDED`，响应明细给出 `needed_rank / max_rank /
  singular_values`。
- 否则取 `r_actual = r_need`（最小充分秩，可能小于填报上限），由
  `T ≈ U_r diag(s) Vᵀ_r` 构造 `A_new = diag(s)·Vᵀ_r`（`r×D`）、
  `B_new = U_r`（`C×r`）、`alpha_new = r`（引擎 scale=α/r=1），于是
  `P_new = B_new·A_new = T`，`K P_new = T` 精确成立（仅浮点舍入）。
- 构造后在固定种子的 96 个随机合法向量 + 随仓示例有效行组成的探针上，沿**真实
  `Adapter.delta_logits` 计算路径**复核：全部 `C(C−1)/2` 个类对的 logits 差
  最大绝对误差须 `< 1e-9`、softmax 概率最大差 `< 1e-10`，否则该线判
  `MIGRATION_VERIFY_FAILED` 并整组退回。实测误差为 `~1e-15` 量级。

### 迁移 API

```bash
# 产线巡检（旧权重是否可读/形状/有限、真实旧秩；不触碰单槽驻留与计数）
curl http://localhost:8000/api/migration/lines
# 仓库自带示例新 W 列表 / 下载
curl http://localhost:8000/api/migration/fixtures
curl -O http://localhost:8000/api/migration/fixture/new_W_v2_stable.npz

# 整组迁移（multipart：w_file=NPZ，items=JSON 字符串）
curl -X POST http://localhost:8000/api/migration/plan \
  -F "w_file=@examples/migration/new_W_v2_stable.npz" \
  -F 'items=[{"line":"SMT-A1","max_rank":2},{"line":"ASSY-B2","max_rank":8}]'
# 成功 200：{ok:true, migration_id, lines:[{line,old_rank,max_rank,needed_rank,
#   actual_rank,metrics:{max_pairwise_logit_diff,...}}], package:{download_url,...}}
# 失败 422：{ok:false,error_code:"MIGRATION_GROUP_REJECTED",
#   problems:[{line,stage,code,message,details}]}

# 下载迁移包（服务进程内存槽，保留最近 16 个；服务重启后需重新迁移）
curl -OJ http://localhost:8000/api/migration/package/mig_20261203xxxx_xxxxxxxx
```

迁移相关错误码：`MIGRATION_UPLOAD_EMPTY / MIGRATION_UPLOAD_NOT_NPZ /
MIGRATION_W_MISSING / MIGRATION_W_INVALID / MIGRATION_W_SHAPE /
MIGRATION_W_NONFINITE / MIGRATION_CLASS_ORDER_MISMATCH / MIGRATION_ITEMS_EMPTY /
MIGRATION_ITEMS_BAD_JSON / MIGRATION_LINE_NAME_MISSING /
MIGRATION_LINE_DUPLICATE / MIGRATION_LINE_NOT_REGISTERED /
MIGRATION_RANK_LIMIT_INVALID / MIGRATION_RANK_EXCEEDED /
MIGRATION_VERIFY_FAILED`；所选旧线本身的问题沿用推理侧码
`ADAPTER_NOT_FOUND / ADAPTER_UNREADABLE / ADAPTER_SHAPE`。

### 迁移包内容与「解包即用」

ZIP 内顶层目录 `migration_package_<id>/`：

```
config/model_config.json      # 原样 D/C/类别顺序/中文标签
config/adapters.json           # 只含本次选中产线 -> 包内新 LoRA（rank_hint=实际秩）
weights/base_head.npz         # W=上传的新版 W；b=线上原 b0（诱饵 b 不采用）
weights/lora_migrated_<线>_r<实际秩>.npz   # A/B/alpha/rank/line，键约定与现服务完全一致
examples/migrated_check.txt    # 每线 4 行固定探针核对批（注释含旧模型期望预测）
manifest.json                  # 迁移 id/时间、契约阈值、各线秩与误差、全部文件 sha256、运行命令
README_迁移包使用说明.md        # 图文运行说明
```

用现有服务跑包内产线（无需改一行代码）：

```bash
unzip migration_package_<id>.zip -d /tmp/mig
PKG=/tmp/mig/migration_package_<id>
cd /path/to/defect-lora-platform
WEIGHTS_DIR="$PKG/weights" \
REGISTRY_PATH="$PKG/config/adapters.json" \
MODEL_CONFIG_PATH="$PKG/config/model_config.json" \
EXAMPLE_FILE="$PKG/examples/migrated_check.txt" \
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8001
# 或用已构建镜像挂载包内数据：
docker run --rm -p 8001:8000 \
  -v "$PKG/weights:/app/weights:ro" -v "$PKG/config:/app/config:ro" \
  -v "$PKG/examples:/app/examples:ro" defect-lora-web:1.0.0
```

注意：迁移包是**新生产线数据**，验收后按发布流程切换；当前线上 `docker compose up`
的服务仍挂载并使用仓库原 `weights/`、`config/`，迁移操作不会修改它们（核对脚本用
迁移前后 `weights/`+`config/` 全量 SHA256 不变来证明）。

## 模型与一致性口径

```
z0   = X @ W0.T + b0                         # 共享固定线性分类头，整批一次
Δz_l = (alpha / r) * (X_l @ A_l.T) @ B_l.T  # 产线 l 的 LoRA 低秩增量
z    = z0(对应行) + Δz_l
p    = softmax(z)
```

- 两套好权重：`SMT-A1` r=2（A 2×16、B 4×2，α=2，scale=1）；
  `ASSY-B2` r=8（A 8×16、B 4×8，α=8，scale=1）。
- 坏权重 `PACK-C3`：A 为 2×16、B 为 4×3，`A.shape[0] != B.shape[1]`，
  服务加载时校验拒绝并返回 `ADAPTER_SHAPE`，只失败 `PACK-C3` 的行。
- 一致性验证用磁盘上的原始 npz 独立复算 gold，并与 `predict_single` 单行路径对比：
  14 行随机混合批最大 logits 绝对差 **3.55e-15**、最大概率差 **3.05e-16**
  （不同矩阵形状走 BLAS 的浮点舍入量级），即“分数与各自单跑一致”。

## 实测结果（交付前核对）

运行 `python3 scripts/verify.py`（自动在 127.0.0.1:8765 拉起真实 uvicorn 子进程，
结束后关闭；完整日志见 `reports/verify-output.txt`）：

- **73 项检查全部 PASS，退出码 0**；
- 第 1 段 进程内批量 vs 磁盘 gold / 单行路径：14 行（r2+r8 交错）全部一致，偏差机器精度；
- 第 2 段 随仓混合示例：8 行 → 5 成功 / 3 失败，失败精确落在
  `#4 PACK-C3 ADAPTER_SHAPE`、`#7 UNKNOWN-D9 ADAPTER_NOT_CONFIGURED`、
  `#8 SMT-A1 PARSE_DIM_MISMATCH`；本批 `base_forward_count=1`、`adapter_load_count=2`；
- 第 3 段 临时注册表覆盖**文件缺失 / 内容损坏 / 形状错误**三种坏权重，
  同批好权重（r=3 临时适配器）两行仍成功且分数与 gold 一致；坏加载不污染单槽驻留；
- 第 4 段 单槽淘汰/驻留命中语义 + **8 线程并发 8 个混合批**：
  采样器观测槽位恒为 `{1}`；给加载器加 30ms 窗口的 spy 测得最大并发加载数 = 1
  （锁串行）；8 批所有行成功、每批 `base_forward_count=1`；
- 第 5 段 真实 HTTP 端到端：页面 200、health/state/example 正常；curl/urllib 混合批、
  12 行随机批（Δ≤3.55e-15）、JSON API 行级隔离全部通过；
  **4 个 HTTP 批次用线程池同时提交**，全部 200 且行全成功，
  服务累计 `base_forwards_total` 恰好 +4（每批一次），并发批次分数仍与单跑一致；
- 另在文档约定的 8000 端口手动 `uvicorn` + `curl` 复跑混合批，输出与上面一致
  （示例响应存档 `reports/mixed_batch_response.json`，服务日志 `reports/uvicorn-verify.log`）。

### 底模迁移功能实测（`scripts/verify_migration.py`）

运行 `/workspace/.venv/bin/python scripts/verify_migration.py`（自动在 8766 拉起原权重
uvicorn、在 8767 拉起「包内数据」uvicorn；完整日志 `reports/verify-migration-output.txt`、
摘要 `reports/migration_verify_summary.json`、成功包存档
`reports/migration_package_sample.zip`）：

- **65 项检查全部 PASS，退出码 0**；既有 `scripts/verify.py` 重构共享加载器后仍为
  **73 项全部 PASS**（见下一次复跑的 `reports/verify-output.txt`）。
- **成功迁移（stable 夹具 `new_W_v2_stable.npz`，勾选 SMT-A1 上限 2、ASSY-B2 上限 8）**：
  SMT-A1 所需/实际秩 = 2，ASSY-B2 所需秩 = 3、实际秩 = 3（小于填报上限 8 的最小充分秩）；
  96+ 探针上两条线最大**类间 logits 差 = 5.33e-15**、最大概率差 = 1.11e-15、
  argmax 一致率 100%。包内 `base_head.npz` 的 W 与上传新 W 逐元素相同（Δ=0），
  `b` 与线上原 `b0` 逐元素相同（上传 NPZ 里的诱饵 b 被忽略）。
- **包内推理试跑**：下载的 ZIP（8 个条目）解压到独立空目录后，用**现有
  `app.main:app`** 以 `WEIGHTS_DIR/REGISTRY_PATH/MODEL_CONFIG_PATH/EXAMPLE_FILE`
  指向包内目录在 8767 真实启动；包自带 8 行核对批全部成功，与 8766 原权重服务
  逐行比对类间 logits 差最大 **2.55e-15**、预测 8/8 相同；另跑 10 行随机批，
  类间差最大 **3.55e-15**。
- **超秩拒绝**：大幅改版夹具 `new_W_v3_rich.npz`（对比目标秩=3）下，SMT-A1 填
  上限 1 或 2，进程内与 HTTP 均返回 422 `MIGRATION_RANK_EXCEEDED`，明细
  `needed_rank=3 / max_rank=1(或2) / 奇异值=[3.77,3.21,2.14,~5e-16]`，
  响应无 `migration_id`、不产生包；把上限提到 3 后同一 W 整组成功（两线实际秩 3）。
- **旧权重问题整组退回**：勾选 `PACK-C3`（A/B 秩 2 vs 3）时，无论与好线同组还是
  单独勾选，均 422 并点名 `PACK-C3 / ADAPTER_SHAPE` 与具体形状矛盾；
  未注册线、cap=0/17、垃圾字节、缺 W、W 形状 (3,16)、W 含 NaN、classes 顺序不符、
  空选择等 12 类非法输入全部得到对应错误码与结构化问题清单。
- **线上不变性**：全部迁移 HTTP 调用前后，`weights/` 与 `config/` 下所有文件
  SHA256 快照完全一致；`/api/state` 始终是原 `base_head.npz` + 3 条注册表；
  迁移后再跑随仓混合批仍是 5 成功 / 3 失败，错误精确落在第 4/7/8 行。
- **页面与工程**：`/` 与 `/migrate` 均 200；两个页面内联 JS 经 `node --check`
  通过；`docker-compose.yml` 通过 YAML 解析且服务/端口/健康检查齐备；
  `requirements.txt` 已加 `python-multipart==0.0.20`（本沙箱已在 Python 3.11
  虚拟环境实际安装并跑通全部 HTTP 核对）。

## 未完成项 / 限制（如实说明）

1. **本沙箱内没有 Docker CLI 与 Docker 守护进程，也没有 root/sudo，且非特权用户
   命名空间被禁用（`unshare -Ur` → Operation not permitted）**，因此
   `docker compose up --build` 未能在这个环境里真实执行；已完成的等价验证是：
   用同一 `app.main:app` 在本机以 uvicorn 真实启动并跑完原 73 项与迁移 65 项
   全部 HTTP/并发/双服务核对；`docker-compose.yml` 通过 YAML 解析与关键字段核对，
   Dockerfile 基于 `python:3.11-slim`，全部依赖（numpy/fastapi/uvicorn 精确版本 +
   新增 `python-multipart==0.0.20`）已在同版本 Python 3.11 的虚拟环境实际安装运行。
   迁移包的「解包即用」用第二个 uvicorn 进程 + 与 compose 相同的
   `WEIGHTS_DIR/REGISTRY_PATH/MODEL_CONFIG_PATH/EXAMPLE_FILE` 环境变量（等价于
   容器只读挂载包内目录）真实跑过。在带 Docker 的交付环境执行
   `docker compose up --build`（首次会按更新后的 requirements 安装
   python-multipart）即可打开 http://localhost:8000/migrate 。
2. 权重是 `scripts/generate_weights.py` 用固定种子生成的**确定性演示权重**
   （随机线性头 + 随机 LoRA），迁移夹具 `examples/migration/new_W_v2_*.npz`、
   `new_W_v3_*.npz` 同样是固定种子构造的演示新版 W（含故意的诱饵 b 与超秩场景），
   用于完整验证机制与数值一致性，不是真实产线/真实底模产物；接入真实模型时替换
   `weights/` 与 `config/adapters.json`（保持 D/C 与 npz 键名 `W/b/A/B/alpha`
   约定），迁移页即可直接上传真实新版 W。
3. 未做真实浏览器的视觉/点击自动化（环境无浏览器）；两个页面的内联 JS 均通过
   `node --check` 语法校验，前后端数据契约由 `scripts/verify.py`（73 项）与
   `scripts/verify_migration.py`（65 项，含 multipart 全流程）覆盖，但迁移页
   像素级表现与拖拽/FileReader 交互未截图核对。
4. 迁移包下载槽是**单进程内存存储**（`MigrationPackageStore`，保留最近 16 个）：
   生成后若服务重启，下载链接会 404，重新执行一次迁移即可（计算为秒级）；
   迁移本身不落盘、不写仓库，`reports/migration_package_sample.zip` 是核对时
   存档的样例包。多副本部署时需把包改为对象存储/共享卷并由注册表返回 URL。
5. 服务为单进程、同步 FastAPI 端点跑在 anyio 线程池 + 进程内锁，面向内网运维小批量；
   推理侧单槽驻留是“内存最多一套 LoRA”的直接实现，并发跨线交错时旧适配器会被淘汰、
   后续可能重新读盘（所以并发下各批 `adapter_load_count` 会随调度变化，
   最终归档实测为 `[2, 0, 1, 0]`，另一次运行为 `[1, 2, 0, 0]`；
   累计加载数与事件列表完整可审计）。若未来要多副本/高并发，
   需把权重放共享存储并引入带 LRU 的加载层或独立适配器服务。
6. 未加鉴权、审计持久化与指标导出（Prometheus）；当前定位是可直接交付的运维工具原型。
7. 按约定未自动创建 git commit；全部交付改动位于工作区（`git status` 可核对；
   注：仓库索引里初始提交后的删除/未跟踪状态为归档解压所致，本次新增/修改均在
   工作区文件中）。

## 重新生成权重 / 重跑核对

```bash
python3 scripts/generate_weights.py                    # 重建 weights/、config/model_config.json、示例
python3 scripts/generate_migration_fixture.py          # 重建 examples/migration/ 两个新 W 夹具
python3 scripts/verify.py                             # 推理平台全量核对（VERIFY_PORT 可改端口，73 项）
python3 scripts/verify_migration.py                    # 迁移功能全量核对（VERIFY_MIG_PORT/PKG_PORT 可改，65 项）
```
