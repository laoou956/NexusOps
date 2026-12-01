# NexusOps

一个面向企业客服与运维场景的多 Agent 问答系统，后端基于 FastAPI，前端使用 Vue 3，向量存储统一使用 Milvus，工作记忆与并发控制使用 Redis。

整个项目把多角色 Agent 路由、混合检索与多轮 RAG、三级对话记忆、标准 MCP 工具协议以及离线评测脚本放在同一套工程里，支持 Docker Compose 一键启动。

## 系统结构

```mermaid
flowchart TB
    FE["Vue 3 前端 (NexusOpsFrontend)"] --> GW["Nginx 网关 (:8088)"]
    GW --> API["FastAPI 后端 (NexusOps/api/main.py :8000)"]

    API --> ORCH["Agent 编排器"]
    API --> KB["知识库检索与问答引擎"]
    API --> MEM["对话记忆管理"]

    ORCH --> KB
    ORCH --> MCP["MCP 工具与 Skills"]
    KB --> MILVUS["Milvus (:19530)"]
    MEM --> REDIS["Redis (:6379)"]
    MEM --> MILVUS
```

## 主要模块

- **多 Agent 路由与编排（`NexusOps/agents/`）**
  内置通用协调（General）、技术支持（Technical）、账务（Billing）和人工升级（Escalation）四类角色。请求进来后先做意图识别与实体抽取，简单请求走单 Agent，跨领域请求（如登录报错同时伴随重复扣款）自动并行分发再由 Composer 汇总。
- **检索与问答（`NexusOps/tooling/`、`NexusOps/deeprag/`、`NexusOps/rag_bridge/`）**
  文档支持 `.txt`、`.md`、`.pdf`、`.json` 解析与父子分块入库。常规检索走 Milvus 稠密向量 + BM25 稀疏检索 + RRF 融合；复杂问题支持 Self-RAG、CRAG、Adaptive 和跨集合多轮检索（Agentic），带引用标注和幻觉检查。是否触发知识库检索优先由 Self-RAG 决策器判断，不再依赖写死的意图白名单。
- **三级对话记忆（`NexusOps/memory/`）**
  当前会话的近期消息、幂等回执与分布式锁存 Redis，超过阈值后自动压缩摘要；跨会话的情景记忆和用户画像存 Milvus，与业务知识集合隔离。
- **MCP 与 Skills（`NexusOps/tooling/`、`NexusOps/skills/`）**
  对外暴露标准 Streamable HTTP MCP 端点（`/mcp`），也可接入外部 MCP Server；业务规则以 `SKILL.md` 形式管理，支持运行时热重载。
- **评测与监控（`NexusOps/evaluation/`、`NexusOps/monitor/`）**
  暴露 `/monitor` 摘要和 `/metrics` Prometheus 指标，附带离线问答评测集、意图诊断集和 RAGAS 评测脚本。

## 离线评测记录

本机基于 17 篇演示业务文档（分属账务、技术、业务运营、治理 4 个 Milvus 集合，共 42 个父子分块，Embedding 为 `BAAI/bge-m3` 1024 维，生成与裁判模型为 `deepseek-v4.1-flash`）跑了一轮离线评测，详细数据和局限见 [RUN_SUMMARY.md](NexusOps/data/eval/nexusops_stage4_reports/RUN_SUMMARY.md) 与 [NEXUSOPS_LOCAL.md](NEXUSOPS_LOCAL.md)。

| 评测项 | 样本 | 结果 |
| --- | --- | --- |
| 跨集合多轮问答（预留集） | 152 条合成题 | 执行成功率 98.68%，文档 Recall@5 89.90%，MRR@5 72.21%，P50 10.45s |
| RAGAS 抽样子集（`ragas==0.4.4`） | 24 条固定哈希抽样题 | Faithfulness 0.9778 (15/24)，Context Recall 1.0000 (22/24)，Answer Relevancy 0.8310 (22/24) |
| 意图识别诊断 | 95 条（19 类 × 5 条） | 准确率 95.79% (91/95)，Macro-F1 0.9582 |

说明：评测语料均为合成数据，且生成和裁判使用同一模型，分数仅作回归参考，不代表真实线上效果。RAGAS 子集存在部分查询/评分失败，均值按有效样本计算，未对缺失项补分。

## 目录说明

```text
.
├── NexusOps/                     # 后端代码与配置
│   ├── agents/                   # Agent 编排器、角色定义与共享工具
│   ├── api/                      # FastAPI 路由与 SSE 流式接口
│   ├── config/                   # RAG 配置、MCP 配置、Nginx/Prometheus 配置
│   ├── core/                     # 意图识别、并发控制、鉴权、Skills 加载
│   ├── data/                     # 演示知识库、评测集与评测摘要
│   ├── deeprag/                  # 检索、分块、重排与多策略 RAG 实现
│   ├── evaluation/               # 离线评测与 RAGAS 脚本
│   ├── memory/                   # Redis + Milvus 对话记忆
│   ├── monitor/                  # 运行监控与 Prometheus 指标
│   ├── rag_bridge/               # 模型适配、Milvus 存储与记忆桥接
│   ├── skills/                   # 业务 Skill 定义
│   ├── tests/                    # 单元与集成测试
│   ├── tooling/                  # 知识库封装与 MCP Client/Server
│   ├── Dockerfile
│   ├── docker-compose.yml        # 纯后端编排
│   ├── .env.example
│   └── requirements.txt
├── NexusOpsFrontend/             # Vue 3 前端与全栈 Compose
│   ├── src/
│   ├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml        # 全栈编排（前端 + 后端 + Milvus + etcd + Redis + Nginx）
│   └── docker-compose.local.yml  # 端口覆盖配置（8089 / 8002 / 5175）
├── NEXUSOPS_LOCAL.md             # 本地多集合入库与评测复跑步骤
└── LICENSE
```

## 快速启动

### 1. 配置环境变量

```bash
cd NexusOps
cp .env.example .env
```

按实际环境修改 `NexusOps/.env`：

- `ANTHROPIC_API_KEY`、`ANTHROPIC_BASE_URL`、`ANTHROPIC_MODEL`：对话模型配置（兼容 Anthropic 协议的 DeepSeek / 百炼代理等）
- `DEEPRAG_EMBEDDING_PROVIDER`：可选 `ollama`（`nomic-embed-text`，768 维）、`siliconflow`（`BAAI/bge-m3`，1024 维）或 `auto`
- `MILVUS_URI`：容器内默认 `http://milvus:19530`，宿主机直连填 `http://localhost:19530`

### 2. Docker Compose 启动

全栈（前端 + 后端 + Milvus + Redis + Nginx）：

```bash
cd NexusOpsFrontend
docker compose --env-file ../NexusOps/.env up -d --build
```

启动后访问：

- 页面入口：`http://localhost:8088`
- Swagger 文档：`http://localhost:8000/docs`
- Milvus 健康检查：`http://localhost:9091/healthz`

如果本机 8088 / 8000 端口已被占用，可叠加 `docker-compose.local.yml` 映射到 8089 / 8002 / 5175，具体命令见 [NEXUSOPS_LOCAL.md](NEXUSOPS_LOCAL.md)。

纯后端启动：

```bash
cd NexusOps
docker compose up -d --build
```

## 常用接口

| 路径 | 方法 | 用途 |
| --- | --- | --- |
| `/health` | GET | 健康检查 |
| `/chat`、`/chat/stream` | POST | 对话与 SSE 流式对话 |
| `/rag/query` | POST | 直连多策略 RAG（支持 `self_rag` / `agentic` / `adaptive` / `crag` / `advanced` / `naive`） |
| `/rag/collections`、`/rag/config` | GET | 查看 Milvus 知识集合与当前检索配置 |
| `/knowledge/add`、`/knowledge/upload` | POST | 批量导入 JSON 或上传 `.txt` / `.md` / `.pdf` / `.json` |
| `/knowledge/stats` | GET | 知识库分块统计 |
| `/search` | POST | Milvus 混合检索 |
| `/monitor`、`/metrics` | GET | 运行状态摘要与 Prometheus 指标 |
| `/eval/run` | POST | 提交异步评测任务 |
| `/mcp` | ALL | MCP 服务端点 |

## 运行测试

```bash
cd NexusOps

pytest tests/test_rag_echo_integration.py \
       tests/test_nexusops_collection_status.py \
       tests/test_nexusops_ragas_selection.py \
       tests/test_nexusops_stage4_suite.py \
       tests/test_rag_model_output.py \
       tests/test_agent_orchestrator.py \
       tests/test_intent_recognizer.py \
       tests/test_intent_embedding.py \
       tests/test_tool_manager.py \
       tests/test_evaluator.py \
       tests/test_eval_jobs.py -v
```

## License

[MIT](LICENSE)
