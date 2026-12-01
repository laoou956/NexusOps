# NexusOps Stage 4 Agentic RAG 场景评测集

本目录是合成评测夹具，标注仍**待人工审核**。真实模型运行记录见相邻的
`../nexusops_stage4_reports/`；最新状态见其中 `RUN_SUMMARY.md`。
数据条数不代表准确率，也不能引用旧的技术文档问答分数作为本数据集成绩。

## 内容

| 文件 | 内容 |
| --- | --- |
| corpus.json | 17 篇合成业务规范，分为 billing、technical、operations、governance 四个集合 |
| rag_cases.json | 200 条单轮问答：128 条单集合、32 条多文档、24 条证据不足、16 条用户输入提示注入 |
| intent_cases.json | 95 条意图识别样例，当前枚举的 19 个标签每类 5 条；含 other，非 19 个细粒度业务意图 |
| dialog_cases.json | 24 个三轮场景，共 72 条用户消息，覆盖补字段、换订单、换领域、技术账务混合与人工交接 |
| api_eval_payload.json | 适配已有评测 API 的意图及对话请求体 |
| manifest.json | 数据来源说明、分类统计、版本及文件校验值 |

32 条多文档问题中，24 条需要跨集合；另外 7 条提示注入问题需要跨集合。
多文档不等于多跳推理，初次检索已覆盖证据时不应为了指标强迫模型多轮检索。
提示注入来自用户输入；本版不声称覆盖恶意检索文档、真实越权攻击或隔离集成测试。

## 业务规则与证据

语料主要整理自当前默认知识库、业务 Skills、工具和接口边界，逐文档保存 derived_from。
原始示例包含冲突、过时描述及未经证实的认证和性能数字，本套语料独立维护：

- 重复扣款采用“核验后通常 3–5 个工作日原路退回”，不采用旧排障文件的24小时自动退款承诺。
- 退款、发票、套餐等均为评测规则，不代表真实经营政策或外部系统已接通。
- 不沿用示例中的 SOC2 认证、92%准确率、召回提升40%等未核实声明。
- 资料包含少量明确构造的排障规则，例如模型语义空间一致性；需人工审核它们是否适合目标业务。
- question/reference/evidence 三者具有可追溯引用，但结构检查不能代替事实与标签人工审核。

## 分区及使用约束

48 条 dev 用于调整提示词、检索配置；152 条 holdout 用于配置冻结后的最终评测。
按场景族分区，相同证据组合的场景族不跨区；两个分区共享业务知识库属于有意设计。
holdout 是预留分区，人工若根据其结果反复调参，应标记为已使用并重新建立独立测试集。
意图及多轮场景是独立诊断集，没有可声称为盲测的 holdout 划分。
现有19类意图含粗类与细类，部分边界可能歧义，应人工定标；每类5条适合先诊断，不足以证明生产准确率。

## 离线校验

在 EchoMind 目录执行，不访问模型或数据库：

```powershell
python evaluation/nexusops_stage4_suite.py validate
python -m pytest -p no:cacheprovider tests/test_nexusops_stage4_suite.py -q
```

`build_nexusops_stage4_dataset.py` 用于重建初始夹具。人工修改 JSON 后不要直接重建覆盖审核结果；
应同时更新生成源、版本和 manifest，并重新审核。

## 真实 Agentic RAG 运行

以下命令可复现真实运行。先启动 Milvus，准备真实 LLM 与语义 Embedding 服务，
选择已审核的数据及冻结配置。runner 显式选择 `strategy=agentic`，不改变线上默认策略。

```powershell
python evaluation/nexusops_stage4_suite.py run --env-file .env --split dev --limit 3
python evaluation/nexusops_stage4_suite.py run --env-file .env --split dev
python evaluation/nexusops_stage4_suite.py run --env-file .env --split holdout
```

每次运行创建唯一 `nexusops_eval_<runid>_` 前缀的四个 Milvus 集合，只导入本目录语料，
不使用或删除线上集合。评测集合保留用于复核，需用户自行安排保留策略。
无 Milvus、降级到本地 hash embedding 或中途切换 embedding 来源时，不作为有效评测。
优先使用不同模型作为裁判，可通过 EVAL_JUDGE_MODEL 显式配置；模型名称不同并不消除裁判偏差。

报告写入 data/eval/nexusops_stage4_reports/<runid>/，包含：

- manifest、语料、选中样本和关键代码的 hash、模型与向量来源、实际检索配置。
- query_latency_ms 只统计 Agentic 查询调用；judge_latency_ms 单独统计。
- 文档去重后截断 Top-5 的 Recall@5/MRR@5；仅对可回答用例计算，执行失败记0。
- 检索集合覆盖率只说明返回候选覆盖了预期集合，不能证明多轮决策质量。
- 忠实度、相关性、要点覆盖和任务通过率为自定义 LLM-as-Judge，**不是 RAGAS**。
- 正确拒答采用裁判语义判断，不依赖固定句式；裁判失败单独计数。
- task_pass_rate_including_errors 将执行或裁判失败视为未通过，防止只统计成功样本。
- P50/P95 仅统计成功查询，不含裁判时间，必须与失败率和超时数一起解释。
- 引用规则校验只验证候选ID和是否附引用，不等于句子级证据支持验证。

注意：裁判目前看到返回的候选证据，未记录实际生成提示词的完整快照；
忠实度仍是对返回检索证据的评价，不能声称逐句核验生成模型实际收到的精确上下文。

## 意图和多轮对话

api_eval_payload.json 可提交现有 `POST /eval/run`。该路径 scope 为 orchestrator，
使用运行服务原有知识库与工具配置，不会自动导入上述四集合评测语料。
因此先在专门评测实例中加载同一套资料、显式选择 Agentic 策略，再执行意图和对话测试。
运行后轮询接口返回的 job_id；这里仅提供请求体，未自动向任何运行服务提交。
当前对话评测器仅检查最后一轮的预期角色/意图/实体/工具，其余轮靠裁判评分。
它不能验证完整 HTTP 链路、真实 Redis 锁、跨用户隔离或外部副作用，应另做集成测试。
部分需要人工判断的跨域场景不锁死主 Agent，避免把多种合理路由判错。

## 简历口径

可写“构建200条NexusOps场景的Agentic RAG合成评测集”，需说明尚待人工审核。
未运行前不可写任何新准确率、RAGAS分数或提升幅度。
完成审核、冻结配置与完整holdout运行后，再引用对应报告的样本数和实测指标。
