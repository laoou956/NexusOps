# DeepRAG Engine 架构

## 四阶段路线

DeepRAG Engine 通过四个阶段演进。Stage 1 是 Naive RAG，跑通 Parse、Chunk、Embed、Store、Retrieve、Generate 和 Evaluate。Stage 2 优化完整链路，引入五类分块、查询理解、Dense 与 Sparse 混合检索、RRF、重排、引用和幻觉检测。Stage 3 引入 Self-RAG、CRAG 和 Adaptive RAG。Stage 4 引入 Agentic RAG，由模型在多轮中决定检索、改写或生成，并支持跨知识集合累积证据。

## 在线查询

Stage 1 将问题转换为 768 维向量，在 Milvus 中按 COSINE 相似度取 top-k，再按 score threshold 过滤。生成器只能依据候选上下文回答；上下文不足时必须拒答。

## 高级策略

Self-RAG 先判断是否需要检索，再判断结果是否相关；不相关时依次使用查询改写和 HyDE 重试，达到最大次数后停止。CRAG 根据候选置信度走高、中、低三条路径。Adaptive RAG 将问题分为 SIMPLE、MEDIUM、COMPLEX，复杂问题会拆解并并行处理后综合。

Agentic RAG 保存每轮动作、查询和证据。它可选择 collection 检索，按 chunk 稳定标识去重累积证据；达到 max_iterations 时必须使用已有证据生成，或明确报告无法回答。
