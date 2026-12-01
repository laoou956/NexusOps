# 对话API与知识库接入（演示业务规则）

本资料是 NexusOps 演示业务规范，依据项目默认知识、Skills 和工具边界整理；退款、开票、套餐等为演示规则，不代表真实商业承诺。实际业务状态必须通过授权业务系统核验。

## 规则 1
在控制台设置中的 API 密钥页面生成 Key，密钥仅保存在服务端。

## 规则 2
使用 POST /chat，请求包含 message、user_id，已有会话可携带 conv_id。

## 规则 3
同一用户继续会话时复用 conv_id，避免开启无关的新会话。

## 规则 4
回复包含 response、intent、agent_type 等字段，可查看回复与处理角色。

## 规则 5
通过 /docs 查看接口定义及请求响应格式。

## 规则 6
可通过 /knowledge/add 或 /knowledge/upload 导入知识文档。

## 规则 7
使用 POST /chat/stream 接收 SSE 事件，包含 start、delta、reset、done 或 error。

## 规则 8
使用响应中的 request_id 查询 /trace/tool/{request_id} 获取工具轨迹。
