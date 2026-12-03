---
doc_id: fusion-rag/readme-cn
product: fusion-rag
class: platform
entry: service
doc_type: readme
title: {zh: "Fusion-RAG 离线向量知识库后端（中文）", en: "Fusion-RAG Offline Vector Knowledge Base Backend (Chinese)"}
audience: engineer
status: draft
version: 0.8.21
updated: 2026-11-07
owner: "@dahai"
source_of_truth:
  - README_CN.md
---

<div align="center">

# Fusion-RAG

**Apple Silicon 原生离线向量知识库底座**

Fusion-MLX 生态的统一本地向量知识库服务——默认离线，数据不出设备（云端 Embedding 回退 `FUSION_RAG_FALLBACK_URL` 需显式开启，默认关闭）。

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-40-success.svg)](tests/)

[English](README.md) · [快速开始](#快速开始) · [API 参考](#api-参考) · [架构](#架构) · [文档](docs/)

</div>

---

## 为什么选择 Fusion-RAG？

| 特性 | Fusion-RAG | Dify RAG | LangChain RAG |
|------|-----------|----------|---------------|
| **MLX 原生** | ✅ fusion-mlx API | ❌ Ollama/云端 | ❌ 云端 API |
| **Apple Silicon 优化** | ✅ LanceDB + MLX | ❌ | ❌ |
| **多知识库隔离** | ✅ | ✅ | ❌ |
| **代码专属分片** | ✅ | ❌ | ❌ |
| **本地离线** | ✅ 默认离线 | ⚠️ 部分 | ❌ |
| **零 API 费用** | ✅ | ❌ | ❌ |

**一句话：** Fusion-RAG 是 Fusion-MLX 生态的统一本地向量知识库底座——所有 Embedding 通过 fusion-mlx HTTP API 调用，不直接调用 MLX。

---

## 快速开始

### 前置条件

- macOS Apple Silicon (M1–M5)
- Python 3.12+
- [fusion-mlx](https://github.com/dahai80/fusion-mlx) 运行在 `localhost:11432`

### 安装

从 PyPI 安装（首个 tagged 版本发布后）：

```bash
pip install fusion-rag
# 可选扩展：
pip install "fusion-rag[qdrant]"   # Qdrant 向量后端
```

从源码安装（开发）：

```bash
git clone https://github.com/dahai80/fusion-rag.git
cd fusion-rag
pip install -e ".[test]"
```

### 启动服务

```bash
./start.sh start
# Fusion-RAG 运行在 http://127.0.0.1:11436
```

### 最小示例

```python
import asyncio
from fusion_rag import DocumentParser, Chunker
from fusion_rag.embed.client import EmbeddingClient

async def main():
    # 1. 解析文档
    parser = DocumentParser()
    result = await parser.parse("README.md")
    print(f"解析完成: {result.file_name} ({result.chars} 字符)")

    # 2. 智能分片
    chunker = Chunker(strategy="semantic")
    chunks = await chunker.chunk(result)
    print(f"分片数: {len(chunks)}")

    # 3. 通过 fusion-mlx 生成向量
    embed = EmbeddingClient(model="BGE-M3")
    vectors = await embed.embed_batch([c.text for c in chunks])
    print(f"向量数: {len(vectors)}")

asyncio.run(main())
```

---

## API 参考

Fusion-RAG 通过 `/kb/*` 提供 REST API。

### 知识库管理

| 方法 | 端点 | 说明 |
|------|------|------|
| GET | `/kb/bases` | 列出所有知识库 |
| POST | `/kb/bases` | 创建知识库 |
| GET | `/kb/bases/{id}` | 获取知识库详情 |
| DELETE | `/kb/bases/{id}` | 删除知识库 |
| GET | `/kb/bases/{id}/stats` | 获取知识库统计 |

### 文档操作

| 方法 | 端点 | 说明 |
|------|------|------|
| POST | `/kb/bases/{id}/documents` | 上传并索引文档 |
| POST | `/kb/bases/{id}/documents/ingest` | 内联内容入库：`text`/`markdown`/`html`/`csv` 直接入库；`pdf`/`docx`/`epub` 的 `content` 为 base64 二进制，走完整解析管线（含扫描件 OCR 路径），非法 base64 返回 400——issue #90 |
| PATCH | `/kb/bases/{id}/documents/{doc_id}` | 修改文档生命周期元数据（`status`：active/deprecated、`superseded_by`）——issue #86 |
| POST | `/kb/bases/{id}/scan` | 扫描目录批量索引 |

### 搜索与问答

| 方法 | 端点 | 说明 |
|------|------|------|
| POST | `/kb/bases/{id}/search` | 语义向量检索（支持混合检索、重排、模板、status_filter） |
| POST | `/kb/bases/{id}/ask` | RAG 问答（含来源引用、逐块 citations、混合检索、重排） |
| POST | `/kb/bases/{id}/similar` | 近重复 / 版本漂移检索，支持文本或原始向量输入（issue #83） |

#### 搜索参数（#70 重排相关）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `rerank` | false | 启用重排（设置了 `FUSION_RAG_RERANK_MODEL` 时默认开启） |
| `rerank_backend` | 取自环境变量 | 重排阶段：`cross_encoder`（fusion-mlx `/v1/rerank`，真实交叉编码器如 `bge-reranker-v2-m3`）或 `llm`（传统提示词打分） |
| `rerank_model` | 取自环境变量 | 交叉编码器模型名（覆盖 `FUSION_RAG_RERANK_MODEL`） |
| `rerank_top_n` | 20 | 送入重排的候选池大小，重排后再截断到 `top_k`（提升召回） |
| `status_filter` | "active" | 文档状态过滤：`active`（默认，剔除已作废文档）、`deprecated`（仅已作废）、`all`（全部，已作废片段在 LLM 上下文中标记 `[已作废版本]`）——issue #86 |

### 系统

| 方法 | 端点 | 说明 |
|------|------|------|
| GET | `/kb/status` | 服务状态 |
| GET | `/health` | 健康检查 |

---

## 架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    Fusion-RAG HTTP API (FastAPI)                   │
│  /kb/bases  /kb/bases/{id}/documents  /kb/bases/{id}/search     │
│  /kb/bases/{id}/ask  /kb/status  /health                        │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                      RAG 核心引擎                                │
│                                                                  │
│  ┌────────────────┐  ┌────────────────┐  ┌──────────────────┐  │
│  │ DocumentParser │  │    Chunker     │  │  KnowledgeBase    │  │
│  │ PDF/DOCX/MD/   │  │ 语义/固定/代码 │  │  管理器 (CRUD)    │  │
│  │ TXT/HTML/代码  │  │ 三种分片策略   │  │  + 隔离           │  │
│  └────────┬───────┘  └───────┬────────┘  └────────┬─────────┘  │
└───────────┼──────────────────┼────────────────────┼────────────┘
            │                  │                    │
┌───────────▼──────────────────▼────────────────────▼────────────┐
│                     存储层                                      │
│                                                                  │
│  ┌────────────────────────────┐  ┌────────────────────────────┐ │
│  │   VectorStore (LanceDB)    │  │   MetadataStore (SQLite)   │ │
│  │   向量存储与检索           │  │   文档/分片元数据         │ │
│  └────────────┬───────────────┘  └──────────────┬─────────────┘ │
└───────────────┼──────────────────────────────────┼───────────────┘
                │                                  │
┌───────────────▼──────────────────────────────────▼───────────────┐
│                    Embedding 客户端                              │
│  通过 HTTP API 调用 fusion-mlx /v1/embeddings                    │
│  不直接调用 MLX、mlx-lm 或 torch                                 │
└───────────────────────────────┬─────────────────────────────────┘
                                │ HTTP
┌───────────────────────────────▼─────────────────────────────────┐
│  fusion-mlx (/v1/embeddings, /v1/chat/completions)               │
│  Apple Silicon MLX 运行时 (Metal GPU)                           │
└─────────────────────────────────────────────────────────────────┘
```

### 核心模块

| 模块 | 文件 | 说明 |
|------|------|------|
| 知识库管理 | `engine/knowledge_base.py` | KB 增删改查、配置、持久化 |
| 文档解析 | `engine/document.py` | PDF/DOCX/MD/TXT/HTML/代码 |
| 智能分片 | `engine/chunker.py` | 语义/固定/代码专属分片 |
| Embedding | `embed/client.py` | 通过 fusion-mlx HTTP API 调用 |
| 向量存储 | `store/vector_store.py` | LanceDB 存储（懒加载） |
| 元数据存储 | `store/metadata_store.py` | SQLite 文档/分片追踪 |
| API 路由 | `api/routes.py` | FastAPI 端点 |
| 服务 | `api/server.py` | FastAPI 服务 |

---

## 数据层依赖

约束文档：`architecture/fusion-db-conventions-1030.md`（每节点单一共享 Qdrant 实例；不引入其他向量数据库 —— DB-8）。

### 何时需要 Qdrant

- **默认模式（`FUSION_RAG_STORE_BACKEND=local`）** —— 无需外部数据库。向量存于内嵌 LanceDB + SQLite（`~/.fusion-rag/stores/{kb_id}/`）。
- **Qdrant 后端（`FUSION_RAG_STORE_BACKEND=qdrant`）** —— 按租户集合隔离（issue #66）及依赖它的多租户部署必须使用。客户端安装：`pip install 'fusion-rag[qdrant]'`。

### 本地运行 Qdrant

规范实例地址：**`http://localhost:6333`（HTTP）**；gRPC 端口 `6334` 在约束文档中保留，但 **fusion-rag 不使用** —— 后端仅走 HTTP。Qdrant 无原生 Homebrew formula，本地运行需容器运行时（OrbStack 或 Docker）：

```bash
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 \
  -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant:v1.12.4
```

生产环境由 `fusion-supervisor` 的 `docker-compose.sidecar.yml` 提供同一实例（相同端口、相同版本 `v1.12.4`）—— 不要再起第二个 Qdrant。

### 连接与故障表现

连接通过 `QDRANT_URL` 配置（约束文档 DB-3）：

```bash
export FUSION_RAG_STORE_BACKEND=qdrant
export QDRANT_URL=http://localhost:6333
```

默认 `QDRANT_URL=:memory:` 为进程内临时 Qdrant —— 仅限开发/测试，重启后数据不保留。

Qdrant 不可达时的预期表现：**写入（ingest）响亮失败** —— upsert/连接错误向上传播为可见的 4xx/5xx，绝不静默成功。已知缺口（issue #100 中记录为后续项）：搜索路径目前把任何 `get_collection` 失败当作"集合不存在"并返回空结果，因此 Qdrant 不可达时搜索可能表现为空结果而非报错。结果异常为空时请查 `logs/fusion-rag.log` 中的 `QdrantBackend` 错误。

---

## 更新日志

### v0.8.51

- **macOS 风格控制台重构（PR #170）** —— 控制台（`/shell/fusion-rag/`）重写为 macOS 桌面应用质感：红黄绿窗口 chrome + unified toolbar（健康徽章、控制台/管理切换、主题开关）、半透明 vibrancy 侧栏（`backdrop-blur`，Finder 式 KB 选中行）、KB 详情改用 macOS 分段控件、`rounded-2xl` 卡片 + 多层阴影、SF 系统字体栈、细滚动条、全面 `lucide-react` 图标。深色仍为默认，主题开关走 preset 现有 `html.light` 钩子并持久化到 `localStorage`。刻意不动：数据层（`api.ts`/`sdk.ts`/`i18n.ts`）、四态数据规范（union web UI spec §6.1）、hash 路由、共享包 `@fusion/web-ui`（其他 fusion web 模块共用其观感，不在本仓库职权内）。设计文档：`docs/superpowers/specs/2026-12-03-macos-console-design.md`。

### v0.8.50

- **订单上下文增量重索引 + 验收基准实测（issue #167 后续）** —— 同一仓库第二次及以后的 `index_repo` 只拉取并返回新增/修改文件，不再全量 clone + 全量重解析：`GitLoader.clone_and_index(incremental=True)` 在持久化 per-repo clone 目录里写入 `.fusion-index-state`（上次已索引 HEAD），用 `git diff --name-only prev..HEAD` 选变更（状态仅在成功后落盘；被删文件经 `last_index_info["deleted"]` 上报 —— KB 级反索引不在本层范围）。顺带修复复用路径暴露的潜在 bug（`pull`/`rev-parse`/`diff` 缺 `git` argv 前缀必然抛错），并加 `clone()` 对缺 `--no-install-hooks` 的 git 版本的回退。`index_repo` 新增 `contextualize` 参数（默认**关**）：上下文化是每文件一次串行 LLM 调用，~28s/文件曾独占索引耗时；代码 chunk 自带符号，调用方按需开启。验收基准实测（48,130 LoC / 625 文件，真实 BGE-M3 embedding，`docs/benchmarks/order-context-bench.json`）：索引 **61.3s**（< 10 分钟）、查询 p95 **22.5 ms**（< 500 ms）、needle 命中率 **1.0**、清除 `orphan_embeddings=false`。

### v0.8.49

- **订单级代码库上下文引擎（issue #167）** —— 补齐 Repo-Wiki 对标差距：订单建立时通过 GitLoader + 完整 ingest 管线把客户仓库索引进独立 per-order KB（`order-{order_id}`，tenant 戳、code chunk profile）。新增 `POST /kb/orders/{id}/repo`（幂等索引）、`POST /kb/orders/{id}/query`（委托常规混合检索，rerank/过滤全适用）、`GET`/`DELETE /kb/orders/{id}`（清除 + 孤儿校验：stores 目录必须消失）、`POST /kb/orders/purge-expired`（TTL 回收，`expires_at` 存 KB description 可跨重启）。机密订单（identity #119 数据分级标记）硬性本地化：配置了云端 embedding 回退时直接 400 拒绝 —— 可见错误优于静默泄露。`scripts/order_context_bench.py` 跑验收基准（50k-LoC 合成仓库：索引 < 10 分钟、查询 p95 < 500 ms、清除无孤儿）。cowork 节点接入与 orchestrator 出口规则是本 HTTP 契约的消费侧。

### v0.8.48

- **源码纯英文化 + console-script 入口（issue #165）** —— `fusion_rag/` 下 25 个源文件中的中文注释、docstring 片段与遗留生成器指令全部译为自然英文（源码仅英文硬约束）。功能性中文保留：query-router 关键词表、CJK 正则字符类、BM25 基准语料字符串，以及用户可见产品文案（`label_zh` 阶段标签、`[已作废版本]` 引用前缀、BNUP 语料文本）。同时修复审计 P2：`fusion-rag` 现为注册的 console script（`fusion_rag.api.server:main`）—— 与 `python -m fusion_rag.api.server` 完全同一启动路径（env 解析 + 启动探针 + serve），`pip install` 后即是可运行命令。

### v0.8.47

- **控制台问答页新增检索管线区（issue #163）** —— 按已定稿原型 04-knowledge-qa 落地"检索管线"区：问答页在回答卡片下方展示分阶段管线（`查询改写 (HyDE/扩展) → 向量+BM25+稀疏三路 → RRF → cross-encoder 重排 → 权限/状态过滤过采样 → 答案生成`），带 per-KB 实时计数（文档 / 分块 / 查询）与已埋点阶段的调用次数 + 平均延迟。后端新增只读接口 `GET /kb/bases/{kb_id}/pipeline`，全部数据取自 RED 指标注册表；未埋点阶段返回 `null`，绝不编造数字。同 PR 修复该接口暴露出的 RED 指标潜伏 bug：中间件在路由发生前提取标签，计数器一直按原始路径 + 空 kb_id 记账而非低基数路由模板 —— 现改为 `call_next` 之后重新提取。

### v0.8.46

- **结构化 XLSX 查询 —— 基于 sheet schema 的 text-to-SQL（issue #161）** —— 表格类聚合问题（"Q3 华东区销售额合计"）现在由**计算出的数据行**带引用回答，而非 LLM 对线性化 chunk 做算术。ingest 时，XLSX 文档的每个 sheet 额外落成 per-KB `sheets.db` 里的真实 SQLite 表（推断 INTEGER/REAL/TEXT 列类型、表头映射、全量行，行数上限 100k 且 `row_count` 恒报真实总数）。`POST /kb/bases/{kb_id}/xlsx/query` 把 schema DDL + 问题交给 LLM planner（短别名 `sheet_N`，绝不要求模型转写长随机表名）；生成的 SQL 经确定性守卫（单语句、仅 SELECT/WITH、危险关键字黑名单、前导散文/围栏剥离、双引号坍缩）后在**只读** SQLite 连接上执行并强制行数上限（截断可观测）。引用解析 SQL 实际触碰的 sheet；`answer=true` 由计算行组装答案（LLM 只排版，绝不重算）；`GET .../xlsx/sheets` 为无 LLM 的 schema 内省。Markdown chunk 原样保留 —— 结构化层是增量；SQL 被拒返回 400、planner 不可用返回 502，调用方可回退 `/search`。

### v0.8.45

- **文件服务加固（issue #159）** —— 超过 `FUSION_RAG_FILE_MAX_UPLOAD_BYTES`（新配置项，默认 100 MB）的上传返回 **413**，三处强制：Content-Length 预检、raw/chunked body 流式硬上限（数 GB 的分块上传在落盘前中止）、multipart 暂存的解析后检查。另外：文本文件的段 `offset` 落在**多字节字符中间**时（尾部裁剪修不了头部）现在返回可操作的 **400**（"从上一段的 next_offset 继续"），而非未捕获的 500；二进制文件任意 offset 均可。

### v0.8.44

- **独立附件文件服务（issue #156）** —— 聊天客户端不再需要自行存储附件，也不必为每个上传建一次性知识库。新增与 KB 解耦的接口：`POST /api/files`（multipart 或 raw body，返回 `file_id`、大小、sha256 校验和）、`GET /api/files`、`GET /api/files/{file_id}/segments?offset=&max_bytes=`（确定性有界字节段读取 —— fusion-harness `file.read_segment` 契约的服务端强制点：`max_bytes` 超限钳制到 `FUSION_RAG_FILE_SEGMENT_MAX_BYTES`（默认 256 KB），文本按 UTF-8 字符边界切片、`next_offset` 按实际消费字节数推进，拼接各段可逐字节还原原文件，二进制以 base64 返回）、`DELETE /api/files/{file_id}`，以及可选 `POST /api/files/{file_id}/ingest` 将上传文件晋升进现有 KB 管线（parse → chunk → index 不变）。Blob 落盘 `{data_dir}/files/` + SQLite 元数据侧库；根路径与 `/shell/fusion-rag/` 双挂载。同时修复一个潜在的测试套件缺口：R10 的 `embed_batch_sparse` 绕过了旧 fixture 的 `embed_batch` mock（24 个用例一直依赖重试耗尽后的回退路径才绿 —— `tests/conftest.py` 现在让 sparse 委托给当前生效的 mock），并把 `python-multipart` 补为显式运行时依赖。

### v0.8.43

- **按 fusion#2 清单完成 CI 改造（issue #154）** —— `ci.yml` 新增 `concurrency`（按 ref 分组、`cancel-in-progress: true`，新推送取消同 ref 上被取代的运行而非排队）、push/PR 的 `paths-ignore`（`**.md`/`docs/**` 纯文档改动跳过测试/静态检查；`docs` 工作流仍会校验文档）、以及以 `pyproject.toml` 哈希为键的 pip 依赖缓存（test + lint 两个 job）。`eval.yml`/`docs.yml` 加同款 concurrency；`pypi.yml` 加发布组但**不取消**（发布过程绝不中断）。评估后不加：测试分片（套件约 4 分钟，低于 ~5 分钟阈值）与夜间分层门禁（PR 套件已是完整离线套件）。

### v0.8.42

- **BGE-M3 原生稀疏通道（R10，issue #132）** — 上游解锁（fusion-mlx#1621 已在 PR #1627 交付）：`POST /v1/embeddings` 支持 `"return_sparse": true`，按输入返回 BGE-M3 词法权重。`EmbeddingClient.embed_batch_sparse()` 单次调用同时取 dense + sparse（零额外模型前向）；逐块权重落盘 `{storage_path}/sparse.db`；混合检索将稀疏点积作为第三路 RRF 融合。选配 `FUSION_RAG_SPARSE_CHANNEL=1` —— 默认关闭：消融实测（`docs/benchmarks/sparse-ablation.json`）在 recall_bench 语料上无提升（rrf3 recall@10 0.9182 vs rrf2 0.9212，精确词查询 BM25 已饱和）。无稀疏头的模型自动降级 BM25（一次性 400/缺字段降级）；删除/替换按精确 chunk-id 清理稀疏层，失败不影响主流程。

### v0.8.41

- **权限感知入库（R11，issue #133）** — 入库现在采集文档级 ACL 元数据（`{"visibility": "public"|"tenant"|"private", "tenant", "users"}`，POST /documents 与 /ingest 的 `acl` 字段；`GitLoader(acl=...)` 仓库级盖章）；`/search`、`/ask`、`/similar` 强制执行且**调用方无法绕过**，查询时从 documents 表解析权威 ACL —— PATCH acl（撤销 = `{"visibility": "public"}`）无需重建索引即生效。调用方身份 = 已解析请求租户（#61/#68）+ 新增 `X-Fusion-User` 头。无 ACL = public：无 ACL 的知识库与单租户开发零变化；无身份调用方只见 public 文档。

### v0.8.40

- **可选 Docling 版面感知 PDF 解析（R9，issue #131）** — 此前 PDF 解析只有 PyMuPDF：逐单元格文本、无版面理解，表格行被打散到按列连续的块里。新增 `engine/docling_parser.py`（可选装 `pip install 'fusion-rag[docling]'`）：TableFormer ACCURATE 表格结构 + 阅读顺序，按页导出 markdown，#77 页码锚点精确。可按知识库选择（`pdf_backend`：""/legacy/docling）或全局 `FUSION_RAG_PDF_BACKEND`；docling 任何失败自动回退 legacy —— 入库永不失败。消融结果（`docs/benchmarks/docling-ablation.json`）：列优先单元格 PDF 上 legacy 行完整率 0.00（没有任何块同时含 item 与值）vs docling 1.00 且 BM25 recall@10 1.0；解析代价约 2.3 秒/PDF（固定 CPU —— Apple Silicon 上 TableFormer 在自动 MPS 下崩溃）。

### v0.8.39

- **按知识库选择的基准派生分块档案（R8，issue #130）** — 此前 chunk size/overlap 是对所有文档类型一视同仁的魔法常数。新增标注语料分块尺寸消融（真实 BGE-M3 + BM25，`docs/benchmarks/chunk-size-ablation.json`）：512 字符 @ 12.5% overlap 同时拿下 recall@10 与 map@10（768 两项皆差，1024 recall 崩至 0.5394 —— 主题文档被合并、证据被稀释），默认值从此有基准背书。`Chunker.CHUNK_PROFILES`（markdown/prose 512/64，code 384/48，table 256/32）可在建 KB 时用 `chunk_profile` 选择（显式 `chunk_size`/`chunk_overlap` 覆盖档案；未知档案返回 400）。另修复：KB 级 `chunk_overlap` 一直存在于配置上，但 4 处入库 Chunker 调用点全部丢掉它 —— 每个 KB 都在静默用 64 默认值；现已透传。Late-chunking 试验被上游阻塞：fusion-mlx `/v1/embeddings` 只返回池化向量（dahai80/fusion-mlx#1624）。

### v0.8.38

- **PPR 图检索层（R7，issue #129）** — `GraphRAG.search_ppr`：在抽取的实体图上做个性化 PageRank（查询词元命中实体作种子，块继承实体质量，返回 `ppr_score`）。仅作叠加层：消融中经 RRF 与向量路径融合；BFS 路径不动；未接入任何路由（需真实多跳语料验证后才可开启）。消融结果（`docs/benchmarks/ppr-ablation.json`）：PPR 融合在 simple-fact（1.0 vs 0.9182）与 multi-hop（0.5119 vs 0.4702）子集上均优于 vector-only 与 vector+BFS；HippoRAG-2 回归检查通过。

### v0.8.37

- **规则化查询复杂度路由（R6，issue #128）** — 可选开启（`FUSION_RAG_ROUTER=auto` 或请求级 `route` 参数）：simple 查询单路检索（跳过混合/重排/重试），standard 走混合+重排，complex 走全流水线 + 2 轮 CRAG 重试；多轮会话强制 complex。判定逐查询记日志并经 `/ask` 响应 `route` 字段回显。实测 A/B（`docs/benchmarks/router-ablation.json`）：路由后 recall@10 较全流水线 −0.003（门限内），simple 桶延迟 −32%。默认关闭。

### v0.8.36

- **有界 CRAG 重试循环（R5，issue #127）** — `/ask` 新增可选的"评分 → 改写 → 重检索"循环（`crag_rounds` 参数 / `FUSION_RAG_CRAG_ROUNDS`，默认 0 = 关闭）：严格 LLM 评判器给检索块打分，相关块不足时改写问题并重检索，结果去重合并，LLM 失败一律降级为当前结果。每轮轨迹通过 `crag` 字段返回，改写链写入引用审计。实测 A/B（`docs/benchmarks/README.md`）：单跳基准语料上触发率 0.00（top-10 恒满足评判器）——该循环针对多跳/弱首检场景，需在多跳标注集上复测才有提升数据。

### v0.8.35

- **上下文 BM25 消融 — 上下文前缀提升 BM25（R4，issue #126）** — 已验证生产路径本就将 `chunk.context` 送入 BM25 索引（`BM25Index.add_documents` 索引 `context + text`）；新增 `recall_bench.run_contextual_bm25_ablation` + `scripts/contextual_bm25_ablation.py`，在确定性标注语料上量化差值（双臂共享稠密向量）。BGE-M3 实跑结果（`docs/benchmarks/contextual-bm25-ablation.json`）：即使只用模板上下文（doc-id + 文档开头），recall@5 0.7939 → 0.8333、recall@10 0.9212 → 1.0、ndcg@10/map@10 → 1.0 — 生产环境 LLM 生成的 Contextualizer 上下文只会更丰富，开启对 BM25 无回归风险。

### v0.8.34

- **Rerank 候选池 A/B——20 已饱和（R3，issue #125）** — 新增 `recall_bench.run_rerank_pool_ablation` 与 `scripts/rerank_pool_ablation.py`（各池 RRF 候选 → 交叉编码器重排 → top-10，R12 指标 + 重排延迟 p50/p95）。真实 bge-reranker-v2-m3 实测已记录（`docs/benchmarks/rerank-pool-ablation.json`）：四档池指标完全一致，延迟 114 ms → 1298 ms p50——`rerank_top_n=20` 默认不变；上线真实流量前请在真实标注集上重跑。

### v0.8.33

- **PyPI 打包** — `pyproject.toml` 达到发布标准（readme/classifiers/urls，`fusion-core>=0.12.1` 可从 PyPI 解析）；`.github/workflows/pypi.yml` 通过 Trusted Publishing（OIDC）在 `v*` tag 推送时发布；sdist + wheel 已验证（含控制台资产）。首个 tag 发布后即可 `pip install fusion-rag`。
- **MCP `kb_id` 可选（#136）** — `kb_search` / `kb_ask` 缺省回退到唯一 KB（租户作用域）或最近创建的 KB；`tools/list` 描述写明默认行为；ACL 门禁解析同一 id，默认路径不会绕过权限。无 app state 时抛类型化 `-32602`。
- **`start.sh` venv 探测契约（#137）** — 已激活的 `VIRTUAL_ENV` 优先，项目相邻 `.venv` 次之，monorepo 回退最后；`fusion_rag` 不可导入时响亮失败，不再带着必崩的启动进 uvicorn。

### v0.8.32

- **评估完备性（R12，issue #134）** — `recall_bench` 三通道与离线评估全部新增 NDCG@K + MAP@K（位置感知指标，奖励每个相关命中而非只看首个）；`scripts/eval_baseline.json` 重新基线化（`ndcg@10` 0.9469 / `map@10` 0.9212），CI 门禁对回归失败。新增调参清单（`docs/retrieval-retune-checklist.md`，门禁失败时打印）：换 embedding 模型 / 分块 / 融合参数必须对固定标注样本重跑。`POST /search` 新增 `source_weights`（按 `doc_type` 的信任权重乘数，范围 [0,10]，非法项告警忽略）——融合后、重排前的确定性重排序，命中行带 `source_weight` 可审计。

### v0.8.31

- **引用审计默认开启（R2，issue #124）** — `FUSION_RAG_CITATION_AUDIT` 默认值改为 `1`（设 `0` 可关闭）。实测开销约 0.11 ms/次检索写入（10 chunk + 1 重写，SQLite WAL 批量），相对检索延迟可忽略。评估器（`RAGEvaluator`）新增引用准确性评审（`CITATION_ACCURACY_PROMPT`：答案的论点有多大比例被**被引用**来源支撑——Anthropic/Glean 生产评审标准），逐用例输出 `citation_accuracy`、聚合输出 `avg_citation_accuracy`（仅对带引用的用例取平均）；新增 `citation_accuracy_from_trace()` 将 /ask 响应引用与审计链路做 chunk-id 重叠打分。

### v0.8.30

- **RRF 融合收敛（R1，issue #123）** — `HybridSearch(method="rrf")` 是唯一受支持的融合路径；加权原始分 `FusionRetriever` 标记废弃（构造时发 DeprecationWarning，仅实验用途）。召回消融在真实 BGE-M3 上重跑并记录为 `docs/benchmarks/recall-2026-11-14.json`（RRF 0.7939/0.9212/1.0000，rrf ≥ max(单通道) 成立）。

### v0.8.29

- **Office 格式入库：PPTX + XLSX** — 服务端解析器（`python-pptx`、`openpyxl`）：PPTX 每页渲染为 `## Slide N` 段落（按阅读顺序取文本框 + 演讲者备注；纯图片页跳过），XLSX 每个工作表渲染为 `## Sheet: 名称` 段落、单元格按 ` | ` 连接（取公式缓存值、去尾部空单元格、空表跳过）。两种类型已加入 #90 内联二进制入库集合与控制台文件选择器。旧版二进制格式（.doc/.xls/.ppt）仍不支持——需要转换器而非解析器，请另存为 docx/xlsx/pptx。新增依赖：`python-pptx>=1.0.0`、`openpyxl>=3.1.0`。

### v0.8.28

- **UI：文档入库改为文件选择** — "文档 / 检索" tab 新增"选择文件入库"按钮：支持 `txt/md/markdown/html/htm/csv`（文本）与 `pdf/docx/epub`（二进制，走 #90 base64 内联入库 → 完整解析管线，含扫描件 OCR）；文档名自动取文件名。粘贴文本入库保留为次要入口。

### v0.8.27

- **UI：问答输入框加倍** — 输入框改为 2 行 textarea（Enter 发送，Shift+Enter 换行，输入法安全），发送按钮底对齐。控制台重建。

### v0.8.26

- **UI：问答 Tab 输出区高度加倍** — 消息区滚动上限 `max-h-96` → `max-h-[48rem]`，最小高度同步提高。控制台重建。

### v0.8.25

- **控制台问答 Tab** — 知识库详情新增"问答"页：RAG 聊天框，调用 `POST /kb/bases/{kb_id}/ask`。答案附带逐 chunk 引用标签（文档名、页码、分数；低 OCR 置信度引用标 ⚠ 并有整体提示）。纯文本渲染（不引 markdown 库）——定位是 /ask 能力的验证界面。控制台重建（v0.8.25，bundle gzip +1.2 kB）。

### v0.8.24

- **引用审计链路（issue #117 特性一）** — `/search`、`/ask`、`/similar` 每次检索调用可写入可查询的审计库 `citation_audit.db`：每个查询版本一行 `rag_queries`（原始查询 + 各改写步骤，经 `parent_id`/`depth` 链接），检索到的 chunk 写入 `rag_citations` 并关联到最终查询版本（含相似度与排名）。仅凭数据库即可重建一次回答的引用：`GET /kb/bases/{kb_id}/citations/traces`（列表）+ `GET /kb/bases/{kb_id}/citations/traces/{query_id}`（完整链路 + 证据）。通过 `FUSION_RAG_CITATION_AUDIT=1` 开启（默认关闭，零行为变化）；写入失败仅记日志，绝不影响检索响应。
- **结构化评测集 + 离线评测门禁（issue #117 特性二）** — `engine/eval_set.py`：`eval_cases`（查询/金标 chunk，由 recall_bench 55 条确定性语料幂等播种）+ `eval_runs`（每次运行的指标行）。`run_offline_eval()` 纯 BM25 离线运行——不需要 embedding 模型、LLM 或网络——计算 recall@5 / recall@10 / mrr@10（基线：0.7939 / 0.9212 / 1.0000）。`scripts/eval_gate.py` 对照 `scripts/eval_baseline.json`，任一指标回落超过容差（默认 0.02）即判失败，同时始终输出指标差值；新增 `.github/workflows/eval.yml` CI 任务，在触及检索代码的 PR 上运行门禁。

### v0.8.23

- **文档：frontmatter 修复（PR #116）** — 15 个带 frontmatter 的文档中 `owner: @dahai` 加引号改为 `owner: "@dahai"`（裸 `@` 句柄在严格 YAML 解析器下非法）。无运行时变化。

### v0.8.22

- **文档：fusion docs-system v1.1 契约（PR #115）** — 新增 `docs/` 文档树（产品页、架构、API 参考 REST+MCP、配置参考、上手指南、备份恢复 + 多租户隔离指南、故障排查、基准），遵循 platform × service 契约；`ci/validate_docs.py` 契约校验器接入 CI 门禁（`.github/workflows/docs.yml`）—— 每个 PR 强制校验同级链接完整性与必备章节。仅版本号变更，无运行时行为变化。

### v0.8.21

- **Web 能力补齐（issue #113）** — 控制台此前 2 个视图覆盖约 70 条 REST 路由；纯 API 能力现已全部有界面。KB 详情页新增标签页：**图谱**（统计 + LLM 实体抽取构建（显式忙态，不自动触发）+ 图检索证据命中）、**版本**（快照列表/创建，回滚与删除走破坏性操作 ConfirmDialog）、**模板**（预设 + 自定义检索模板的新建/删除；内置模板隐藏必然失败的删除按钮）。新增 `#/admin` 管理页（控制台头部入口）：按 KB 的 **ACL 规则**（列表/添加/删除 + 实时权限检查）、**审计日志**（最近记录 + JSON/CSV 导出链接）、**API 密钥管理**（列表/生成/删除；新钥仅显示一次）。服务端：auth 路由（`/kb/auth/keys`）现同时挂到控制台子路径 `/shell/fusion-rag/` 下 —— 它在根层级与 `/kb` 路由分开注册，网关透传代理后此前 404。控制台调用保持页面相对路径（#109 契约不变），bundle 断言已扩展。472 测试通过，ruff 干净。

### v0.8.20

- **控制台按 fusion-web-shell 统一规范重建（用户报告：中英文/样式不合规 + 删除按钮无反应）** — 原单文件原生 JS 控制台替换为正式的 React 18 + TypeScript + Tailwind 应用（`web/`，Vite + Bun 构建），遵循统一规则：`@fusion/web-ui` 设计令牌（仅令牌配色、`rounded-card`/`rounded-md`、经 Shell 主题桥接的深浅色跟随）、SDK 语言桥接双语（`t()`，跟随 Shell 语言切换）、每个数据视图四态齐全（加载骨架 / 空态 / 错误+重试 / 数据）。删除此库修复：旧页面用原生 `confirm()`，在 shell 沙箱 iframe 中被静默拦截 —— 按钮形同虚设。现改为 `ConfirmDialog`（danger + 输入 KB id 确认），反馈走 SDK toast 桥接。移除 API Key 的 localStorage 输入（规范 S8 —— 同源 iframe 会话自动携带鉴权，禁止本地存 token）。构建产物提交在 `fusion_rag/console/`（随包分发，服务路径仍为 `/shell/fusion-rag/`）；开发：`cd web && bun install && bun run dev`。4 个控制台测试（子路径 API 对齐、页面相对 API base、无 localStorage key、无源根 fetch），全量 472 通过。

### v0.8.19

- **控制台在网关后可用（issue #109）** — 控制台 API 调用此前用源根相对路径（`fetch("/kb/bases")`）；在网关透传代理后（页面源 `:11432`，只路由 `/shell/fusion-rag/*`）这些请求 404。页面改为从 `location.pathname` 推导 API base（页面相对），且 fusion-rag 把完整 `/kb` 路由 + `/health` 同时挂到控制台子路径 `/shell/fusion-rag/` 下 —— 注册在 StaticFiles mount 之前，路由优先于静态文件匹配。直连（`:11436`）行为不变；网关后浏览器请求 `/shell/fusion-rag/kb/...`，携带子路径的代理原样转发到同一批 handler。4 个控制台测试，全量 472 通过。

### v0.8.18

- **内置 RAG 控制台（admin 菜单后续）** — fusion-rag 自带静态控制台，服务路径 `/shell/fusion-rag/`（别名 `/console`）：知识库列表/建库/删除、文本文档入库/删除、混合检索测试（top-5 带分数）、实时 `/health` 状态条。单 HTML 页面归本仓库所有（随 pip 包分发，无构建步骤）；所有 API 调用使用相对路径，直连（`:11436`）与经 fusion-gateway（现有 `rag:` upstream 已代理用户鉴权）表现一致。网关菜单集成（manifest 条目 + `/shell/fusion-rag/` 代理）已按跨工程规则上游提 issue：dahai80/fusion-gateway#481。新增 3 个测试，全量 471 通过。

### v0.8.17

- **本地 embedding 回退：单次共享加载 + 快速失败模式（issue #106）** — fusion-mlx 宕机时每个 embed 请求都回退到本地 sentence-transformers BGE-M3 冷加载（MPS 上约 2-4 分钟），且并发请求各自触发一次加载（模块单例无锁）—— 搜索挂起数分钟、服务形似假死。`get_local_model` 改为双重检查加锁：第一个调用方加载，并发调用方等待后复用（实测验证：5 次回退触发，仅 1 次模型加载）。新增运维开关 `FUSION_RAG_EMBED_LOCAL_FALLBACK=0` 彻底关闭本地回退：embed 调用快速抛出可重试的 `EmbeddingError`（搜索返回带清晰 detail 的 503，约 2.5 秒而非数分钟），不再在请求内冷加载模型。快速失败模式下 `health()` 不再经本地模型谎报健康，`/ready` 也改为尊重 `health()` 返回值（此前忽略布尔值 —— False 仍报 "ok"）。新增 8 个测试，全量 468 通过。

### v0.8.16

- **启动探针真正执行（issue #104）** — O-P2-3 启动门禁裸调用异步的 `EmbeddingClient.health()`：协程从未被 await，探针无条件通过（fusion-mlx 未启动也能拉起 fusion-rag 并谎报健康），且每次启动都产生一条 `RuntimeWarning: coroutine ... never awaited`。门禁重构为独立的 `_run_startup_probe()`，直接探测 fusion-mlx `GET /models` —— 刻意不用 `health()`：其本地 sentence-transformers 回退会在装了本地模型的机器上掩盖 MLX 宕机。启动时先配置好控制台日志（此前探针通过时的日志行因无 handler 被丢弃 —— `run_server` 之前没有任何日志处理器）。MLX 不可达 → 响亮 ERROR + exit 1；`FUSION_RAG_SKIP_STARTUP_PROBE=1` 仍可跳过。新增 4 个测试，全量 460 通过。

### v0.8.15

- **横向扩容模式下禁用本地密钥创建（issue #102）** — 每实例 SQLite `auth.db` 与文档"无状态负载均衡后横向扩容"契约矛盾：节点 A 上签发的密钥在节点 B 上 401。决策：方案一（仅配置面凭证）。`FUSION_RAG_REQUIRE_GATEWAY=1` 或 `FUSION_RAG_REQUIRE_IDENTITY=1` 开启时，`POST /kb/auth/keys` 返回 409 拒绝创建单节点密钥；扩容部署使用共享 `FUSION_RAG_API_KEY` 环境变量或网关/identity 签发凭证。单租户默认行为不变。README 记录该约束及被否决的方案二（auth.db 迁 PG）。新增 4 个测试；双节点演练已验证。

### v0.8.14

- **数据层依赖文档（issue #100）** — README 新增"数据层依赖"章节：何时需要 Qdrant（仅 `qdrant` 后端/按租户隔离需要，默认本地 LanceDB 后端无需外部数据库）、本地运行方式（需容器运行时，`qdrant/qdrant:v1.12.4`）、规范连接地址 `QDRANT_URL=http://localhost:6333`（仅 HTTP —— gRPC 端口 6334 保留但 fusion-rag 未使用）、写入路径的响亮失败预期，以及约束文档 `architecture/fusion-db-conventions-1030.md` 的指引。issue 中记录后续项：Qdrant 不可达时搜索路径存在静默降级。

### v0.8.13

- **Config Phase 3：legacy 密钥变量名清理 + 启动前端口注册自检（issue #98）** — 代码中最后一处 legacy 环境变量名字面引用清除：密钥解析只读规范名 `FUSION_CLIENT_KEY`，legacy 别名链完全由 `fusion_core.config.client_key()` 内部处理（本仓库不再拼写，`scripts/check-env.py` 对 fusion-rag 报 0 条 legacy 告警 —— 2027-01-01 检查升级为 error 后依然保持绿）。`start.sh` 启动前校验自身在 `port-registry.yaml` 的注册项（config Phase 3.3）：端口未注册直接拒绝启动并给出明确提示（问题在启动时暴露，而非 CI），`FUSION_SKIP_REGISTRY_CHECK=1` 可跳过，注册表文件缺失则告警后继续（独立部署场景）。新增 4 个测试覆盖 拒绝/通过/跳过/文件缺失 四条路径，全量 473 通过。

### v0.8.12

- **配置解析收敛到 fusion_core 单点（issue #96）** — 删除全部手写密钥/环境变量解析，统一走 `fusion_core.config`（config Phase 2.2）：MLX API key 经 `client_key()` 解析（别名链 `FUSION_CLIENT_KEY` → `FUSION_MLX_API_KEY` → `MLX_API_KEY`；dev 缺 key = 空值 + 一次性告警；`FUSION_PROFILE=prod` 缺 key = RuntimeError 快速失败）；服务端口经 `service_port("rag")`（读 `FUSION_RAG_PORT`）；数据目录根经 `service_data_dir`（`FUSION_RAG_DATA_DIR` 可覆盖，默认保持 `~/.fusion-rag`）—— 覆盖 KB 存储根、watch 注册表、auth/graph/缓存/评估 SQLite 路径。`server.py` 用 `client_key() or resolve_api_key()` 保留本地优先的 `~/.fusion-mlx/settings.json` 回退；本地 `_mlx_api_key()` 之类解析函数全部删除（调用点保持一行）。不改环境变量名；`FUSION_RAG_API_KEY`（服务自身鉴权）不变。新增 11 个测试，全量 469 通过；`scripts/check-env.py` 对 fusion-rag 报 0 错误。

### v0.8.11

- **按 chunk-id 精确删除（issue #94）** — 删除一篇文档不再连带删除内容完全相同的另一篇文档的物理分片。两篇文档以相同 `doc_path` 入库（如同一 inline `doc_name` 提交两次）时共用同一个删除键，删除任一篇都会把两篇的向量和 BM25 行一起删掉。所有删除/替换/回滚路径改走新的 `delete_by_chunk_ids` 存储接口（local/qdrant/fusion-store/remote 四个后端均已实现；remote `/store/*` 面新增 `POST /delete_by_chunk_ids`），仅在旧版远端节点缺该接口时回退 `delete_by_doc`（有日志）。新增 5 个测试，全量 458 通过。
- **LLM 凭证问题显性化（issue #93）** — 失效的 `FUSION_MLX_API_KEY` 之前只会让每个 `/ask` 报笼统的 "upstream LLM unavailable"。现在 fusion-mlx 返回 401/403 时会清晰呈现：`/ask` 返回 502 "LLM credential rejected"，启动探针打显眼 ERROR（不退出 —— 检索不受影响），`/health` 报告信息性字段 `llm_auth: ok/rejected/unknown`。凭证轮换后一次成功生成会自动清除旧的 rejected 标记；日志仅用 blake2b 哈希前缀标识密钥，绝不落密钥明文。新增 11 个测试。
- **进程标题（issue #92）** — 服务进程在 `ps`/活动监视器中显示为 `fusion-rag serve :11436`，不再是裸 Python（setproctitle 软依赖）。`start.sh` 按 PID 文件停止，生命周期控制不受影响。新增 3 个测试。

### v0.8.10

- **内联二进制入库修复（issue #90）** — `POST /kb/bases/{id}/documents/ingest` 中 `content_type` 为 `pdf`/`docx`/`epub` 时，`content` 现在按 base64 编码的二进制数据处理：解码为临时文件并走完整 `DocumentParser` 解析管线（PDF 文本抽取、EPUB 章节、扫描件 OCR 路径 #84），而不是把 base64 文本本身分片入库污染检索。非法 base64 返回 400；`text`/`markdown`/`html`/`csv` 直接入库路径不变。新增 5 个测试（PDF/EPUB 解析往返、扫描件 OCR 路径、非法 base64、纯文本回归），全量 439 通过。

### v0.8.8

- **近重复检索（issue #83）** — 新增 `POST /kb/bases/{kb_id}/similar` 端点，用于近重复 / 版本漂移检测：支持 `text`（用与入库相同的服务级模型向量化，分数直接可比）或原始 `embedding` 向量查询；参数 `top_k`、`threshold`、`exclude_doc_id`（库内去重场景）、`snippet_chars`、`status_filter`。返回 `matches[]`，带完整证据锚点（doc_id/chunk_id/page/status）。
- **EPUB + 扫描件 OCR（issue #84）** — `DocumentParser` 新增 EPUB 解析（ebooklib，每个 XHTML 章节转为带标题的段落）。扫描版 PDF（有页无文本）不再被静默索引进空文档：改交给 fusion-drawing-parser OCR 服务（`FUSION_RAG_OCR_URL`、`FUSION_RAG_OCR_API_KEY`、`FUSION_RAG_OCR_TIMEOUT`），未配置 OCR 服务时显式报错。OCR 片段绕过分片器 + 上下文化（本身已是切片粒度），并携带逐块证据元数据。
- **OCR 证据元数据 + 引用（issue #85）** — 来自 OCR 的每个 `/search` 结果和 `/ask` 引用都携带 `ocr_confidence`、`low_confidence`（阈值 `FUSION_RAG_LOW_OCR_CONFIDENCE`，默认 0.85）以及 `slice_ref`（`task_id`/`slice_id`/`url`，可回链源切片图像）。`/ask` 额外返回逐块 `citations[]`（不去重）和顶层 `has_low_confidence` 标记。
- **文档 active/deprecated 状态（issue #86）** — `PATCH /kb/bases/{kb_id}/documents/{doc_id}` 无需重建索引即可翻转文档生命周期 `status`（`active`/`deprecated`，可选 `superseded_by`）。状态在检索时从 documents 表解析，文档作废后立即从默认 `/search`、`/ask`、`/similar` 中消失；`status_filter`（`active`/`deprecated`/`all`）按查询控制，`all` 保留的已作废片段在 LLM 上下文中标记 `[已作废版本]`。
- 新增 19 个测试（EPUB 解析 + OCR 往返 + 失败路径、/similar 校验/排除/状态、PATCH + 状态过滤 + /ask 引用），全量 428 通过，ruff 干净。

### v0.8.3

- **LLM 后端 URL + 鉴权透传（issue #72）** — 所有调用 LLM 的引擎（`Contextualizer`、`QueryRewriter`、`Reranker`）现在与 `EmbeddingClient` 使用相同的 `FUSION_MLX_URL` / `FUSION_MLX_API_KEY`，不再硬编码网关地址 `http://127.0.0.1:11432/v1` 且不带鉴权头。非默认后端（如直连 fusion-mlx `:11434`、使用不同 key）不再在每次 chat-completions / 上下文生成调用上 401。路由层把 `embed.base_url` + `embed.api_key` 传入它构造的每个引擎；`start.sh` 现在启动前激活 monorepo `.venv`（原来用裸 `python3`，未激活 venv 时报 `ModuleNotFoundError: No module named 'fusion_core'`）。新增 4 个回归测试锁定 URL + `Authorization` 头的接线。

---

## 配置

### 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `FUSION_RAG_PORT` | 11436 | 服务端口 |
| `FUSION_RAG_HOST` | 127.0.0.1 | 监听地址 |
| `FUSION_MLX_URL` | http://127.0.0.1:11432/v1 | fusion-mlx 地址 |
| `FUSION_RAG_EMBED` | BGE-M3 | Embedding 模型 |
| `FUSION_RAG_API_KEY` | (空) | API key 鉴权（空=关闭） |
| `FUSION_RAG_AUTH_BACKEND` | apikey | 鉴权后端：`apikey` 或 `none` |
| `FUSION_RAG_RERANK_BACKEND` | llm | 重排阶段：`llm`（传统 LLM 提示词打分 `Reranker`）或 `cross_encoder`（真实交叉编码器，经 fusion-mlx `POST /v1/rerank`，如 `bge-reranker-v2-m3`）。issue #70 |
| `FUSION_RAG_RERANK_MODEL` | (空) | `cross_encoder` 后端的模型名。设置后 `/search`、`/ask` 默认 `rerank=true`（有模型即默认开启）；留空则除非调用方显式传 `rerank=true` 否则关闭 |
| `FUSION_RAG_RERANK_TOP_N` | 20 | 送入重排的候选池大小，重排后再截断到 `top_k`（在不改变返回数量的前提下提升召回，issue #70） |
| `FUSION_RAG_INGEST_ROOTS` | (空) | 文件入库/扫描/监听的允许根目录（冒号分隔）。空=不限制（本地优先）；设置后限制读取范围，阻断路径遍历/LFI |
| `FUSION_RAG_OCR_URL` | (空) | OCR 服务（fusion-drawing-parser，如 `http://127.0.0.1:11491`）地址，用于扫描版 PDF 入库。留空时扫描件显式报错 "no OCR service configured"（issue #84） |
| `FUSION_RAG_OCR_API_KEY` | (空) | 发送给 OCR 服务的 Bearer 令牌（issue #84） |
| `FUSION_RAG_OCR_TIMEOUT` | 300 | 单个 OCR 任务的轮询总预算（秒，issue #84） |
| `FUSION_RAG_OCR_TENANT_ID` | (空) | OCR 调用 `X-Tenant-Id` 兜底值：请求上下文无租户时使用（后台目录监听入库、单租户部署）。OCR 服务端中间件无条件要求该头（issue #88）；请求内调用会自动透传当前租户 |
| `FUSION_RAG_LOW_OCR_CONFIDENCE` | 0.85 | OCR 片段置信度低于该值时，检索结果与 `/ask` 引用标记 `low_confidence: true`（issue #85） |
| `FUSION_RAG_ROUTER` | off | 查询复杂度路由（issue #128）：`auto` = 规则路由器按查询判定 simple/standard/complex 并覆盖 hybrid/rerank/重试（simple -> 单路检索，standard -> 混合+重排，complex -> 额外 2 轮重试）。判定日志 + `/ask` 响应 `route` 字段。请求级覆盖：`route` ∈ {simple, standard, complex}。 |
| `FUSION_RAG_CRAG_ROUNDS` | 0 | 有界 CRAG 重试循环（issue #127）：检索后由 LLM 评判器给块打分，相关块不足时改写问题并重检索，最多额外执行该轮数。每轮轨迹通过 `/ask` 响应的 `crag` 字段返回，改写链写入引用审计。`0` = 关闭（默认）。请求级覆盖参数：`crag_rounds`。 |
| `FUSION_RAG_CITATION_AUDIT` | 1 | 写入可查询的引用审计链路（issue #117，R2/#124 起默认开启）：每次检索调用的查询链 + 检索 chunk 落库 `citation_audit.db`，经 `GET /kb/bases/{kb_id}/citations/traces` 重建。设 `0` 关闭 |

### 使用 start.sh

```bash
./start.sh start      # 启动服务
./start.sh stop       # 停止服务
./start.sh restart    # 重启服务
./start.sh status     # 查看状态
```

---

## 开发

```bash
# 安装开发依赖
pip install -e ".[test]"

# 运行测试
pytest tests/

# 带覆盖率运行
pytest tests/ --cov=fusion_rag --cov-report=term-missing
```

### 测试统计
- **40 个测试**, 0 失败
- **核心模块 96%+** 语句覆盖率
- **Python 3.12+** 兼容

---

## 对比

| 维度 | LightRAG | PrivateGPT | **Fusion-RAG** |
|------|----------|-----------|--------------|
| MLX 原生 | ❌ | ❌ | ✅ fusion-mlx API |
| Apple Silicon 优化 | ❌ | ❌ | ✅ LanceDB + MLX |
| 多知识库隔离 | ❌ | ❌ | ✅ |
| 代码分片 | ❌ | ❌ | ✅ |
| 本地离线 | ✅ | ✅ | ✅ 默认离线 |
| 零 API 费用 | ✅ | ✅ | ✅ |

---

## 许可证

MIT

## 致谢

- [fusion-mlx](https://github.com/dahai80/fusion-mlx) — Apple Silicon 模型服务
- [LanceDB](https://github.com/lancedb/lancedb) — 向量数据库
- [LightRAG](https://github.com/HKUDS/LightRAG) — 参考架构