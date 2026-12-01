# NexusOps 本机运行与评测

本次部署为 Stage 4 Agentic RAG + Milvus。入口：http://localhost:8089 ，后端文档：http://localhost:8002/docs 。
前端独立入口：http://localhost:5175 。原有 8088 部署与本次实例使用不同容器和数据卷。

## 启动

在 `EchoMindFrontend` 目录运行。Docker Desktop 需已启动，`EchoMind/.env` 已配置有效模型凭据。
`.env` 不提交、不复制到报告，也不输出完整 compose 配置。

```powershell
docker compose --env-file ../EchoMind/.env -f docker-compose.yml -f docker-compose.local.yml up -d --build
# 后端重建后，刷新 nginx 对后端地址的解析。
docker restart ragecho-frontend ragecho-gateway
Invoke-RestMethod http://localhost:8002/health
Invoke-RestMethod http://localhost:8002/rag/config
```

## 知识库

资料位于 `EchoMind/data/knowledge/nexusops_v1/`：17 篇 Markdown、一个 documents.json。
涉及账务、技术、业务运营和治理；补充了实际状态核验、能力边界、人工交接、隐私与重试一致性规则。
这些是项目演示规范，退款、套餐等需要真实业务负责人确认后才能作为经营承诺。
不导入问题、参考答案或评分标签，不沿用旧示例未经验证的认证/性能声明。

已入库 17 篇、42 个父子分块：billing 12、technical 14、knowledge 7、governance 9。
Embedding 使用 SiliconFlow BAAI/bge-m3，1024 维。入库记录见：
`EchoMind/data/eval/nexusops_stage4_reports/knowledge_ingestion.json`。

资料变更后执行幂等 upsert（不删除集合）：

```powershell
docker exec ragecho-python python -u evaluation/prepare_nexusops_knowledge.py ingest
```

`prepare` 命令会从合成语料重建文档；人工编辑后不要直接执行 prepare 覆盖修改。
知识目录以只读方式挂载，评测报告目录可写。Milvus 数据保存在 Docker volume；普通重启保留。

## Agentic RAG 评测

```powershell
docker exec ragecho-python python -u evaluation/nexusops_stage4_suite.py run --split dev --timeout 120 --judge-timeout 60 --concurrency 3
docker exec ragecho-python python -u evaluation/nexusops_stage4_suite.py run --split holdout --timeout 120 --judge-timeout 60 --concurrency 3
```

数据共 200 条：48 条开发集、152 条预留集，按场景族隔离；均为待人工审核的合成用例。
每次评测新建独立 `nexusops_eval_<runid>_` 四集合，业务查询过滤此命名空间。
预留集运行前固定配置，查看预留集结果后不继续据其调参并声称盲测。
默认生成和裁判使用同名模型；主评测裁判分数为自定义 LLM-as-Judge，不是 RAGAS。
报告包含逐题答案、引用、trace、错误、查询耗时及代码/数据 hash。
P95 为成功查询且不含裁判时间，须结合失败数解读；并发数为 3。

首轮完整开发集保存在 `20261124T073518Z_7c8c952d`：44/48 成功。
诊断发现旧版 2048 输出 token 上限使部分调用正文为空；修复为默认 8192，
截断时最多重试一次、上限 16384，仍为空或截断则明确报错。修复前结果保留供复核。
最新完成状态与结果见同目录 `RUN_SUMMARY.md`。

当前直连 `/rag/query` 验证 Stage 4 查询引擎，聊天 `/chat` 另外经过意图、Agent、工具与汇总。
RAG 分数不能直接当作完整 Agent 系统准确率，意图识别准确率需要单独运行标注集。

## 官方 RAGAS 补充评测

`EchoMind/evaluation/nexusops_ragas_api.py` 使用官方 `ragas==0.4.4`，
调用本机 API 重新查询，保存完整返回上下文、答案及逐项评分。
以固定 SHA256 排序选取预留集中的 24 条可回答用例：单集合 12、多文档 8、提示注入 4。
不包含证据不足问题；不依据模型分数选题；该子集不代表 152 条主评测的全部 RAGAS 成绩。
评估 Faithfulness、LLM Context Recall、Answer Relevancy（strictness=3）。
上下文是 API 返回的全部候选原文，不是生成提示词的精确快照；裁判与生成同名模型，存在偏差。
依赖放在独立目录，生产容器不需要安装：

```powershell
# 在 EchoMind 目录执行，建议使用独立虚拟环境。
python -m pip install -r evaluation/requirements-ragas.txt
python evaluation/nexusops_ragas_api.py
```

如果将 RAGAS 依赖安装在外部独立目录，复跑时可设置 `PYTHONPATH`：

```powershell
$env:PYTHONPATH='<path-to-ragas-deps>'
$env:RAGAS_DO_NOT_TRACK='true'
python evaluation/nexusops_ragas_api.py
```

RAGAS 报告位于 `ragas_<runid>/report.json`，每项保留 valid_cases 与 failed_or_missing。
不将评分失败填成高分，也不以冒烟结果代替完整子集结果。
