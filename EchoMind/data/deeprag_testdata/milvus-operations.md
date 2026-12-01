# Milvus 运维手册

## 集合与字段

DeepRAG 的知识集合包含 id、document_id、content、parent_id、embedding 以及 source、title、format 等元数据。id 是稳定主键，embedding 使用 FLOAT_VECTOR(768)，索引为 AUTOINDEX，距离度量为 COSINE。

## 日常操作

入库前先确认 `http://localhost:9091/healthz` 返回 OK。重复入库同一 source 时，应先删除旧 source 的记录再 upsert，避免旧分块残留。CLI status 可列出 collection；不再使用的 collection 可由 drop 操作删除。

## 连接失败

遇到 connection refused 时依次检查容器、19530 端口、9091 健康接口和容器日志。检索为空时检查 collection 是否有数据、Embedding 模型及维度是否一致，并根据评测结果调整 score threshold。维度不匹配必须停止，不能静默写入。

## 参数调优

top-k 过小可能漏召回，过大会增加噪声和生成上下文。Stage 1 以 top-k 5、阈值 0.3 作为基线，调整参数时必须在同一 Evaluation Case 集合上比较 HitRate、MRR、Recall 和生成质量。
