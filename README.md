# 知行客服 · SupportGraph

一个可运行、可验收的电商客服 Agent：用 LangGraph 编排对话、知识检索和业务工具，并把证据不足的问题送入人工审核飞轮。

[功能与演示](#功能与演示) · [快速开始](#快速开始) · [架构](#架构) · [验收结果](#验收结果) · [开发记录](#开发记录)

## 功能与演示

启动后打开 [http://localhost:8000](http://localhost:8000)，输入「订单 1001 的物流到哪了」。这条问题的运行流程如下：

```text
用户提问 → 识别为物流诉求 → 查询订单 → 用订单中的运单号查询物流
        → 流式回复，并在消息中显示调用过的工具
```

问「退货政策是什么」时，系统先检索知识库，再根据证据作答并给出可点开的引用；证据不足时给出兜底答复，将问题和召回快照送入待审队列。审核通过的新知识可写回知识库，供后续检索。聊天页还支持历史会话、👍/👎 反馈和建工单确认卡。

| 能力 | 在项目里如何体现 |
| --- | --- |
| 对话编排 | LangGraph 按意图分流知识、业务工具、投诉与闲聊流程；会话可暂停并从原状态恢复。 |
| 知识问答 | MySQL + Milvus 存储知识，结合 BM25、向量检索和重排；回答展示来源引用。 |
| 业务操作 | 订单、物流、售后工具统一注册与审计；建工单先预览，确认后写入。 |
| 数据飞轮 | 低置信问题与 👎 反馈入池，标准化查重、人工审核、写回知识库并跟踪评估趋势。 |
| 可观测性 | Langfuse 记录调用树、意图标签和 token 用量，后台展示成本与校准结果。 |

页面入口：[/admin](http://localhost:8000/admin) 管理后台 · [/kb](http://localhost:8000/kb) 知识库 · [/rag-eval](http://localhost:8000/rag-eval) 检索评估 · [/review](http://localhost:8000/review) 人工审核 · [/observability](http://localhost:8000/observability) 观测看板。

## 快速开始

需要 **Python 3.12+、[uv](https://docs.astral.sh/uv/)、Docker 与 Docker Compose**，以及聊天模型密钥。复制配置后，至少填写 `.env` 中的 `CHAT_API_KEY`；知识检索还需要 `EMBED_API_KEY` 和 `RERANK_API_KEY`。配置样例见 [`.env.example`](.env.example)，不要提交真实密钥。

```bash
cp .env.example .env
docker compose up -d       # MySQL、Milvus 及其依赖；首次启动自动执行 sql/ 下的建表脚本
make seed                  # 灌入演示业务数据，可重复运行
make dev                   # 启动 FastAPI :8000 和物流/售后 MCP 服务 :8101/:8102
```

打开 [http://localhost:8000](http://localhost:8000)。已有数据库不会重新执行初始化脚本；按需应用相应章节的 `sql/ch*-ddl.sql`。Langfuse 是可选的独立部署，配置方式见 [ch09 开发记录](dev-notes/ch09.md)。

```bash
make test                  # 完整 pytest 测试；数据库测试需要 MySQL
make eval-ch08             # 工具确认与 MCP 的真实链路验收
make flywheel-samples      # 问题标准化与查重标注样例
make ch10-golden           # 主题预标 30 条黄金样例，门槛 80%
```

更多可运行的验收命令见 [Makefile](Makefile) 和各章 [开发记录](dev-notes/)。

## 架构

```mermaid
flowchart LR
    UI[聊天页与管理后台] --> API[FastAPI / SSE]
    API --> Graph[LangGraph 对话图]
    Graph --> KB[知识检索与证据闸]
    Graph --> Tools[内置工具与 MCP]
    Graph --> Review[低置信问题池]
    KB --> Milvus[(Milvus)]
    KB --> MySQL[(MySQL)]
    Tools --> MySQL
    Review --> MySQL
    Review --> Audit[人工审核与评估]
    Audit --> KB
    Graph -. 调用树 .-> Langfuse[Langfuse]
```

后端使用 FastAPI、LangChain、LangGraph、SQLAlchemy；前端是原生 HTML/CSS/JS。知识块与业务数据保存在 MySQL，向量及 BM25 索引保存在 Milvus。聊天模型直连 DeepSeek，嵌入和重排使用硅基流动，具体上游可通过 `.env` 配置。目录入口为 [`app/`](app/)、[`mcp_servers/`](mcp_servers/)、[`scripts/`](scripts/)、[`sql/`](sql/) 和 [`tests/`](tests/)。

## 验收结果

下表是已记录的本地真实链路结果，复现需要相应模型密钥和运行中的服务；它们不是公开基准榜单成绩。

| 验收项 | 已记录结果 | 证据与复现入口 |
| --- | --- | --- |
| 检索置信度校准 | 240 题，其中可答 180 题、应拒 60 题；推荐阈值 `0.14`，应拒放行率 `0`。 | [ch09 记录](dev-notes/ch09.md)、`make calibrate-confidence` |
| 飞轮评估趋势 | 两轮各 300 题；第二轮 Recall@10 `0.985`、MRR `0.743`、Faithfulness `0.988`、D 类拒答率 `1.000`。 | [ch09 记录](dev-notes/ch09.md)、`make eval-flywheel` |
| 审核写回 | 猫窝机洗问题从证据不足入池，经审核写回后再次检索命中新知识；👎 反馈也实测入池并归并。 | [ch09 记录](dev-notes/ch09.md)、[/review](http://localhost:8000/review) |
| ch10 主题预标 | 30 条黄金样例覆盖 17 类，首次真实上游验证 30/30；语料清洗、预标和人工抽审导出已实现。 | [黄金样例](scripts/ch10/golden_samples.jsonl)、`make ch10-golden` |

ch10 的模型训练、ONNX 推理和主题页面尚未在当前仓库提交；语料需要完成人工抽审后才能进入训练。生成语料与模型产物保存在本地 `data/ch10/`，不进入 Git。

## 开发记录

项目从 Ch01 的纯对话逐章推进到 Ch09 的观测与数据飞轮；Ch10 当前提交了 17 类主题表、分类结果表、语料流水线与黄金样例验证。各章的设计取舍、测试与真实验收保存在 [`dev-notes/`](dev-notes/)，实现命令汇总在 [Makefile](Makefile)。

| 阶段 | 重点 | 记录 |
| --- | --- | --- |
| Ch01–Ch04 | 对话、工具链、知识库、混合检索与评估 | [Ch04](dev-notes/ch04.md) |
| Ch05–Ch08 | LangGraph 混合图、意图与会话管理、MCP 工具系统 | [Ch05](dev-notes/ch05.md) · [Ch08](dev-notes/ch08.md) |
| Ch09 | Langfuse、置信度校准、低置信问题飞轮 | [Ch09](dev-notes/ch09.md) |
| Ch10 | 多标签主题分类的数据准备，等待人工抽审 | [代码与样例](scripts/ch10/) |

仓库维护者：[Pengc-Sun](https://github.com/Pengc-Sun)。
