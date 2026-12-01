# DeepRAG 验证指南

## 环境健康

Ollama 运行在 11434，至少准备 qwen2.5 和 nomic-embed-text。Milvus SDK 使用 19530，健康检查使用 9091。先验证模型列表、Embedding 接口和 Milvus healthz，再执行入库。

## 六道质量门

每个阶段依次通过能力矩阵、代码实现、自动测试、真实运行、实践文档和照文档复验。Ruff、Pyright、Pytest 只证明代码基线；真实 Ollama/Milvus 的 ingest、query、evaluate 才证明课程主链路。

## 固定评测

评测不能只看最终答案。检索至少记录 HitRate@K、MRR@K 和 Recall@K；生成记录 Faithfulness、Answer Relevance 与引用正确性；运行记录时延和失败数。所有策略必须使用同一固定数据集，失败不得被吞成零分答案。

## 验收顺序

先清理或重建目标 collection，入库四份资料，再运行固定问题。随后测试未知文件、空文档、Embedding 维度错误、Milvus 断连和知识库外问题。最后按实践篇从头执行，并把命令、关键输出与环境写入 verification 文档。
