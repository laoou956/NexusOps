# RAG-ECHO

> **EchoMind 多 Agent 协同系统 × DeepRAG 四阶段检索引擎 × Milvus 统一向量底座**

RAG-ECHO 将企业级多 Agent 编排中枢（EchoMind / NexusOps）与评估驱动的四阶段 RAG 引擎（DeepRAG）深度融合，统一以 **Milvus** 作为知识库与长期对话记忆的向量数据库，以 **Self-RAG** 接管多 Agent 检索门控，并提供完整的前后端容器编排与可复现评测体系。

---

## 核心特性

- **多 Agent 协同编排**：支持通用协调（General）、技术支持（Technical）、账务合规（Billing）、人工升级（Escalation）四类角色，具备三路意图识别、多领域并行路由、Response Composer 汇总与性能降权恢复。
- **DeepRAG 四阶段引擎**：原生异步实现（无 LangChain 依赖），覆盖文档解析（`.txt` / `.md` / `.pdf` / `.json`）、5 类分块（默认父子分块 `parent_child`）、Milvus Dense + BM25 + RRF 混合检索、重排、引用标注与幻觉校验，完整支持 `naive`、`advanced`、`self_rag`、`crag`、`adaptive`、`agentic` 六大策略。
- **Self-RAG 统一检索门控**：优先由 DeepRAG 的 `Stage3DecisionEngine.should_retrieve` 接管多 Agent 编排器中"是否需要检索 RAG"的决策，统一控制 `search_knowledge_base` 与 `deep_rag_query` 工具开放，消除静态意图门控与 Self-RAG 的职责重叠。
- **Milvus 统一向量存储**：全面替代 ChromaDB，同时承载跨业务域知识库集合与二级情景记忆（`episodic`）、三级用户画像（`user_profile`）；跨集合检索自动隔离评测命名空间与用户隐私记忆。
- **标准 MCP 与动态 Skills**：内置标准 Model Context Protocol（Server/Client）与可热加载的 `SKILL.md` 业务规范。
- **可复现评测体系**：内置 200 条 Stage 4 Agentic RAG 场景评测集（48 Dev / 152 Holdout）、官方 `ragas==0.4.4` 补充评测脚本及 95 条意图识别诊断集。

---

## 系统架构

```mermaid
flowchart TB
    UI["Vue 3 前端 (EchoMindFrontend)"] --> GW["Nginx Gateway (:8088)"]
    GW --> API["FastAPI 服务 (EchoMind/api/main.py :8000)"]

    API --> ORCH["多 Agent 编排器<br/>IntentRecognizer · Parallel Router · Composer"]
    API --> RAG["DeepRAG 四阶段引擎<br/>Parser · Parent-Child · Hybrid RRF · Rerank<br/>Self-RAG · CRAG · Adaptive · Agentic"]
    API --> MEM["三级对话记忆管理<br/>L1 Redis · L2 Episodic · L3 Profile"]

    ORCH -- "Self-RAG 检索门控 & 共享工具" --> RAG
    ORCH --> MCP["标准 MCP / Skills"]
    RAG --> MILVUS["Milvus Standalone (:19530)<br/>业务知识集合 · 情景记忆 · 用户画像"]
    MEM --> REDIS["Redis 7 (:6379)<br/>工作记忆 · 分布式锁 · Trace"]
    MEM --> MILVUS
```

---

## 评测摘要

详细评测方法、样本划分、失败明细与局限性见 [RUN_SUMMARY.md](EchoMind/data/eval/nexusops_stage4_reports/RUN_SUMMARY.md) 与 [NEXUSOPS_LOCAL.md](NEXUSOPS_LOCAL.md)。

| 评测项 | 数据集与配置 | 关键指标 |
| --- | --- | --- |
| **Stage 4 Agentic RAG（预留集）** | 152 条合成场景题（4 业务集合 / 17 篇文档 / 42 父子块，`BAAI/bge-m3` 1024 维） | 执行成功率 **98.68%** · 文档 Recall@5 **89.90%** · 文档 MRR@5 **72.21%** · P50 **10.45s** |
| **官方 RAGAS 补充评测** | 24 条固定哈希抽样可回答子集（`ragas==0.4.4`，`partial` 状态） | Faithfulness **0.9778** (15/24) · Context Recall **1.0000** (22/24) · Answer Relevancy **0.8310** (22/24) |
| **意图识别诊断集** | 95 条样例（19 类标签，每类 5 条） | 准确率 **95.79%** (91/95) · Macro-F1 **0.9582** |

> 注：以上为合成业务语料与同名裁判模型下的离线评测结果，不等同于线上真实流量指标。

---

## 目录结构

```text
RAG-ECHO/
├── EchoMind/                     # Python 后端（FastAPI + 多 Agent + DeepRAG + Milvus）
│   ├── agents/                   # 多 Agent 编排器、角色契约与共享 RAG 工具
│   ├── api/                      # FastAPI 入口、SSE 流式对话与 DeepRAG / 知识库路由
│   ├── config/                   # DeepRAG 阶段配置、MCP 服务清单、Prometheus/Nginx 配置
│   ├── core/                     # 三路意图识别、状态合并、并发锁、鉴权、Skills 加载
│   ├── data/
│   │   ├── knowledge/nexusops_v1/# 17 篇 4 业务域知识库 Markdown 与 documents.json
│   │   ├── deeprag_testdata/     # DeepRAG 示例语料
│   │   ├── demo_docs/            # 客服示例文档
│   │   └── eval/                 # 评测基线、200 条 Stage 4 评测集与摘要报告
│   ├── deeprag/                  # DeepRAG Stage 1–4 完整引擎
│   ├── evaluation/               # 端到端评测、Stage 4 Agentic 评测套件与 RAGAS 脚本
│   ├── memory/                   # 三级对话记忆（Redis + Milvus）
│   ├── monitor/                  # Prometheus 指标、健康检查与告警
│   ├── rag_bridge/               # 统一模型适配器、Milvus 存储与记忆桥接层
│   ├── skills/                   # 动态可热加载业务 Skills
│   ├── tests/                    # 单元、回归与端到端集成测试
│   ├── tooling/                  # Milvus + DeepRAG 知识库、MCP 工具框架
│   ├── Dockerfile
│   ├── docker-compose.yml        # 纯后端编排（API + Milvus + etcd + Redis + Prometheus）
│   ├── .env.example
│   └── requirements.txt
├── EchoMindFrontend/             # Vue 3 + Vite 前端与全栈 Docker Compose
│   ├── src/
│   ├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml        # 全栈编排（前端 + 后端 + Milvus + etcd + Redis + Nginx）
│   └── docker-compose.local.yml  # 本机独立端口覆盖配置（8089 / 8002 / 5175）
├── NEXUSOPS_LOCAL.md             # 本机部署、4 集合入库与评测复跑指南
├── LICENSE
└── README.md
```

---

## 快速启动

### 1. 准备环境变量

```bash
cd EchoMind
cp .env.example .env
```

编辑 `EchoMind/.env`，填写以下核心配置（`.env` 已被 `.gitignore` 忽略，**切勿提交到 Git**）：

- `ANTHROPIC_API_KEY` / `ANTHROPIC_BASE_URL` / `ANTHROPIC_MODEL`（兼容 Anthropic / DeepSeek / 百炼代理）
- `DEEPRAG_EMBEDDING_PROVIDER`：`ollama`（`nomic-embed-text`，768 维）、`siliconflow`（`BAAI/bge-m3`，1024 维）或 `auto`
- `MILVUS_URI`：容器内默认 `http://milvus:19530`，本地直连 `http://localhost:19530`

### 2. 启动全栈服务（推荐）

```bash
cd EchoMindFrontend
docker compose --env-file ../EchoMind/.env up -d --build
```

- Web 入口：`http://localhost:8088`
- 后端 Swagger：`http://localhost:8000/docs`
- Milvus 健康检查：`http://localhost:9091/healthz`

> 如需与已有 `8088/8000` 服务并行运行，可叠加 `docker-compose.local.yml`（映射至 `8089 / 8002 / 5175`），详见 [NEXUSOPS_LOCAL.md](NEXUSOPS_LOCAL.md)。

### 3. 纯后端启动

```bash
cd EchoMind
docker compose up -d --build
```

---

## 核心 API 接口

| 接口 | 方法 | 说明 |
| --- | --- | --- |
| `/health` | GET | 服务与 Agent 池健康检查 |
| `/chat` / `/chat/stream` | POST | 多 Agent 对话入口（支持 SSE 流式与 Self-RAG 检索门控） |
| `/rag/query` | POST | 直连 DeepRAG 策略引擎（`self_rag` / `agentic` / `adaptive` / `crag` / `advanced` / `naive`） |
| `/rag/collections` | GET | 查看 Milvus 业务知识集合列表与连接状态 |
| `/rag/config` | GET | 查看当前 DeepRAG + Milvus 运行配置与 Embedding 来源 |
| `/knowledge/add` | POST | 批量写入 JSON 文档至 Milvus |
| `/knowledge/upload` | POST | 上传 `.txt` / `.md` / `.pdf` / `.json` 经 DeepRAG 分块入库 |
| `/knowledge/stats` | GET | 查看知识库分块总数与 Milvus 状态 |
| `/search` | POST | Milvus Dense + BM25 + RRF 混合检索 |
| `/monitor` / `/metrics` | GET | 实时监控摘要与 Prometheus 指标 |
| `/eval/run` | POST | 异步提交意图识别与对话评测任务 |
| `/mcp` | ALL | 标准 Streamable HTTP MCP 服务端点 |

---

## 运行测试

```bash
cd EchoMind

# RAG-ECHO 融合、Self-RAG 门控与 Stage 4 评测测试（26 项）
pytest tests/test_rag_echo_integration.py \
       tests/test_nexusops_collection_status.py \
       tests/test_nexusops_ragas_selection.py \
       tests/test_nexusops_stage4_suite.py \
       tests/test_rag_model_output.py -v

# 多 Agent 编排、意图识别、工具框架与评测器单元测试（64 项）
pytest tests/test_agent_orchestrator.py \
       tests/test_intent_recognizer.py \
       tests/test_intent_embedding.py \
       tests/test_tool_manager.py \
       tests/test_evaluator.py \
       tests/test_eval_jobs.py -v
```

---

## License

本项目采用 [MIT License](LICENSE) 开源。
