# 知行客服 — 电商智能客服系统

一个按Superpower模式开发的电商客服项目:从纯对话、工具链和知识库检索,演进到 LangGraph 混合架构、九类意图分流、三层会话上下文与统一工具系统。FastAPI + LangChain + LangGraph,模型上游直连(聊天走 DeepSeek 官方,嵌入/重排走硅基流动),前端零依赖原生 HTML/CSS/JS。

> 仓库名 `SupportGraph`,产品名 **知行客服**。聊天助手昵称「知行」。

## 功能概览(逐章)

| 章 | 主题 | 能力 |
|----|------|------|
| Ch01 | 纯对话 | SSE 流式对话、多轮上下文 + token 预算裁剪、售后工单结构化提取 |
| Ch02 | 工具链 | Agent 编排(query_order / query_product / query_logistics / query_faq / create_ticket)、MySQL 持久化、工具徽章 |
| Ch03 | 知识库 | Markdown 切块(标题/递归/句末重叠/表格按行)、双写 MySQL + Milvus、对话挖知识、语义检索、录入后台 |
| Ch04 | 混合检索 + 评估 | Milvus Standalone dense + BM25 双向量、四策略检索(向量/BM25/混合 RRF/混合+重排)、query 理解改写、生成前自评闸、编号引用、300 题五桶评估、编造个案台账、裁判校准 |
| Ch05 | Workflow + Agent 混合架构 | LangGraph 十节点混合图(七类意图 → 四出口分流)、知识路生成前证据闸(forced_rag 强制检索)、业务路 ReAct 多步工具链(步数封顶)、投诉路转人工/建工单两可选项、SQLite checkpointer 跨轮记忆、/api/chat 与 /api/agent 全量走图(ch02 旧两次调用编排已退役)|
| Ch06 | 意图识别与对话管理 | 八类意图、指代消解、缺单选单暂停/恢复、退款政策证据判断和退款表单 |
| Ch07 | 三层会话上下文 | 最近轮原文、中间轮规则压缩、远端分段摘要、模型窗口预算倒推与历史会话侧栏 |
| Ch08 | 即插即用工具系统 | 内置工具注册、MCP 动态发现、统一执行与审计、建工单确认卡及读写超时保护 |
| Ch09 | 可观测性与数据飞轮 | Langfuse 调用树和按意图 token 账、证据置信度闸与校准、👍/👎 反馈、问题标准化查重、人工审核写回、评估趋势看板 |

## 技术栈

- **后端**:FastAPI、LangChain、LangGraph 1.2(混合图 + AsyncSqliteSaver checkpointer)、SQLAlchemy(async)+ asyncmy、pymilvus
- **存储**:MySQL 8(业务/知识库/会话)、Milvus Standalone 2.5.4(向量 + BM25)
- **观测**:自部署 Langfuse v3（Trace/Span/Generation、意图标签、token 用量）
- **上游**:DeepSeek(聊天/生成/裁判,OpenAI 兼容)、硅基流动 `BAAI/bge-m3`(嵌入)、`BAAI/bge-reranker-v2-m3`(重排)
- **前端**:原生 HTML/CSS/JS,零依赖 markdown 渲染、纯 CSS/SVG 图表、SSE 流式
- **工程**:uv 管理依赖、pytest、docker compose、Makefile 作业白名单

## 快速开始

```bash
cp .env.example .env        # 填入 CHAT_API_KEY(DeepSeek 官方 platform.deepseek.com)
docker compose up -d        # MySQL 8 + Milvus 三件套(etcd/minio/standalone),首启自动跑 sql/ch02-ddl.sql
make seed                   # 已有容器时手动灌业务种子数据(幂等)
make dev                    # 启动应用 :8000 和两台 MCP 服务 :8101/:8102
```

浏览器打开 `http://localhost:8000`(自动跳聊天页)。

| 路由 | 页面 |
|------|------|
| `/` | 聊天页(流式回答 + 工具徽章 + 可点引用角标 + 👍/👎 反馈) |
| `/admin` | 后台管理外壳(各模块健康卡) |
| `/kb` | 知识库录入(预览切块/重复标记/暂存/向量化) |
| `/rag-eval` | RAG 评估报告(四策略对照 + 编造个案台账 + 就地重跑) |
| `/review` | 飞轮待审队列、原问题与检索快照、通过或驳回 |
| `/observability` | 意图成本账、评估趋势、置信度校准与重跑作业 |

> 知识库语义检索与 RAG 评估需在 `.env` 补 `EMBED_API_KEY`、`RERANK_API_KEY`(硅基流动),并先建库(见下)。仅聊天/工具链只需 `CHAT_API_KEY`。

## 分章演示与验收

### Ch01 纯对话 / 结构化提取

```bash
curl -sN http://localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"user_id": "u1", "message": "你们卖猫粮吗?"}'          # 流式对话
./scripts/demo_chat.sh                                        # 两轮上下文
curl -s http://localhost:8000/api/extract -H 'Content-Type: application/json' \
  -d '{"text": "订单 MH20260701123 的猫爬架散架了,我要退款"}'   # 结构化提取
make eval                                                     # 提取标注样例评估
```

### Ch02 工具链

```bash
./scripts/demo_agent.sh   # 三条验收标准演示(/api/agent 非流式 JSON,ch05 起已走图)
```

> ch02 旧两次调用编排已于 ch05 退役;标注样例评估改为 ch05 路由语义,见上方 Ch05 的 `make eval-agent`。

聊天页问「订单 1001 的物流到哪了」,可见工具徽章 + 流式回答。

### Ch03 知识库(需 EMBED_API_KEY)

```bash
make kb-build       # Markdown 切块入 MySQL(pending)
make kb-vectorize   # 嵌入 BAAI/bge-m3 → Milvus(需 key)
make kb-preview     # 盘点切块/特性
make seed-conv      # 灌合成对话
make kb-mine        # 对话挖知识(需 CHAT key)
make eval-retrieval # 语义召回标注样例(需 key + 建库)
make eval-mining    # 挖知识标注样例
```

### Ch04 混合检索 + RAG 评估(需 EMBED_API_KEY + RERANK_API_KEY)

```bash
make smoke-rag      # Milvus BM25 冒烟 + rerank 冒烟(rerank 需 key)
make eval-check     # 评估集自检:300 题五桶、要点逐字、id 唯一(0 错)
make eval-rag       # 四策略 × 五桶评估 → data/ch04/reports/rag_eval.{json,txt}(分钟级)
make judge-check    # 裁判校准:台账已处置个案原样重放,量与人工一致率
```

评估报告在 `/rag-eval` 页可视化:检索 Recall@5 / MRR、证据覆盖度、答案覆盖度、忠实度、拒答率、编造个案台账(跨轮累计 + 处置状态 + 证据快照)。

### Ch05 Workflow + Agent 混合架构(LangGraph)

```bash
make eval-ch05     # 五验收端到端评估(直连图 runtime,需 MySQL;知识路验收1 在 EMBED/RERANK key 缺时标 pending 不计失败)
make eval-agent    # ch05 路由语义标注样例(knowledge 强制检索 / business 工具链 / 投诉出可选项 / 闲聊零工具;knowledge 样例同受 key 门控)
./scripts/demo_agent.sh   # /api/agent 非流式演示(已走图)
```

- **日志看 forced_rag 证据闸**:`make dev` 后问「退货政策是什么」,日志出现
  `ch05 turn conv=… intent=退款退货 route=knowledge trace={'forced_rag': True, 'evidence_top': 0.xxx, …}`;
  证据强 → citations 帧 + 编号引用,证据弱 → `confidence=weak` 走兜底话术并落低置信池。
- **前端投诉两按钮流程**:聊天页发「我要投诉,你们太差了」→ 固定安抚话术 + SSE `actions` 帧渲染
  「转人工」「建工单」两按钮 → 点「建工单」弹出草稿表单(可改描述/类型)提交 `/api/actions/create-ticket` 真正落库。
- **复杂问 ReAct 多步**:问「我手机尾号1001那个订单发货没?到哪了?」→ Agent 第1步 `query_order(1001)`
  第2步 `query_logistics(tracking_no=SF…,取自上一步返回)` 第3步收敛作答(`steps=3`,步数封顶 `max_agent_steps=6`)。

### Ch06 意图识别与对话管理

```bash
make smoke-interrupt  # LangGraph 暂停/恢复事件形状
make eval-ch06        # 真实 HTTP 验收（默认服务 :8000；其他端口设置 CH06_BASE_URL）
uv run python -m scripts.eval_intent
uv run python -m scripts.eval_coref
uv run python -m scripts.eval_expand
```

ch06 将意图扩为八类与五个流程出口；退款/售后先查询订单，再扩写检索政策，证据足够才由 Agent 判断能否申请退款。缺订单号时，聊天页显示可点选订单卡；点选后从原会话继续。退款按钮打开固定原因下拉表单。部署已有数据库前执行 `sql/ch06-ticket-type.sql`，为 `tickets.ticket_type` 增加「退款」。政策检索需配置 `EMBED_API_KEY` 与 `RERANK_API_KEY` 并建立知识集合；缺少时验收明确标为 pending。

### Ch07 三层会话上下文

```bash
docker exec -i mewhelp-mysql mysql --default-character-set=utf8mb4 -uroot -proot mewhelp < sql/ch07-ddl.sql
docker exec -i mewhelp-mysql mysql --default-character-set=utf8mb4 -uroot -proot mewhelp < sql/ch07-layers.sql
make eval-ch07  # 真实摘要模型的 3 个标注样例
uv run python -m scripts.smoke_ch07_long --mode demo --turns 25
uv run python -m scripts.smoke_ch07_long --mode default --turns 20
```

最近轮次保留原文，中间轮次保留用户原话并压短客服答复与工具结果，更早轮次在后台追加分段摘要。预算由模型窗口倒推；`MODEL_CONTEXT_WINDOW` 可覆盖内置窗口估值。聊天页左侧可切换历史会话；`model_ctx`、`history_ctx` 日志用于检查实际模型上下文。当前身份由浏览器本地生成的 `user_id` 标识，正式多用户部署需接入认证，避免知道其他用户 ID 的人读取会话。

### Ch08 即插即用工具系统

已有数据库先应用 `sql/ch08-ddl.sql`，再启动服务：

```bash
docker exec -i mewhelp-mysql mysql --default-character-set=utf8mb4 -uroot -proot mewhelp < sql/ch08-ddl.sql
make mcp-up       # 物流 :8101、售后 :8102；已在监听时会校验工具清单
make dev          # 应用 :8000，启动脚本也会检查 MCP 服务
make eval-ch08    # 真实模型、MCP、数据库：追问/确认/取消/物流六项检查
```

物流由 MCP `query_logistics` 提供，售后 MCP 提供保修及退货状态查询。Agent 每轮重新发现 MCP 工具，合并内置注册表后执行；工具调用统一经过参数校验、权限判断、超时重试和 `tool_audit_logs` 审计。Agent 发起的建工单先显示预览卡，确认后才写入；取消与写入超时不建单。可将 `scripts/demo_ch08_promotions.py.txt` 复制为 `app/tools/builtin/promotions.py` 并重启应用，演示新增内置工具，演示后删除复制文件。

端到端验收记录、临时工具热更新与超时演示步骤见 [`dev-notes/ch08.md`](dev-notes/ch08.md)。

### Ch09 可观测性与数据飞轮

已有数据库先应用 `sql/ch09-ddl.sql`，再按 `.env.example` 配置 `LANGFUSE_*`。Langfuse 通过独立 Compose 项目启动，应用仍使用现有 MySQL 与 Milvus：

```bash
make langfuse-up        # 启动 Langfuse v3；本地密码与密钥放在 gitignored 的 .env.langfuse
make dev                # 聊天请求产生调用树，Langfuse 页面默认 :3000
make cost-report        # 近 7 天按意图 token 账，写 data/ch09/reports/cost_by_intent.{txt,json}
make flywheel-samples   # 标准化与查重标注样例，门槛 80%
make flywheel           # 未匹配的低置信问题归并到待审队列
make calibrate-confidence # ABC 可答/D 应拒题校准推荐阈值，需嵌入与重排密钥
make eval-flywheel      # ch04 评估集入 eval_runs，需至少跑两轮看趋势
```

聊天页的 👎 可把原问题写入低置信池；知识检索证据不足或自评失败也会入池。`/review` 审核通过先写知识块并向量化，成功后才更新审核状态。`/observability` 从成本产物、`eval_runs` 与校准产物读取三块报表，可在页面发起重跑。推荐阈值需按真实校准报告回填 `app/config.py` 的默认值。

已用真实嵌入与重排完成 240 题校准，默认阈值为 `0.14`；两轮 300 题评估已写入 `eval_runs`。猫窝机洗问题实测走兜底、保留召回快照，经飞轮审核写回后再次检索命中新知识；聊天页 👎 也实测落池并归并。具体指标和证据见 [`dev-notes/ch09.md`](dev-notes/ch09.md)。

## 测试

```bash
make test    # uv run pytest(需 Docker MySQL 运行中)
```

DB 测试连 `mewhelp_test` 库;Milvus 测试用 Standalone 唯一临时集合 + teardown;嵌入/重排/LLM 全 mock,真实链路留冒烟与评估。确定性代码走 TDD,纯 Prompt/数据任务走标注样例验证,前端走浏览器实测。

## 项目结构

```
app/
  api/        chat / agent / conversations / extract / kb / jobs / admin / rageval / review / observability 路由
  core/       llm 工厂 / prompts / memory / budget / summarizer / retrieval / rerank / intent
  graph/      混合图:state / nodes / routing / build / runtime(checkpointer 生命周期)
  db/         models / repository / base(async engine)
  kb/         milvus_client / dualwrite / dedup / documents / sources / mining
  static/     index / admin / kb / rageval / review / observability 页 + acceptance.css/js + admin.js
  tools/      内置工具注册表 / 统一执行引擎 / MCP 客户端
mcp_servers/   物流与售后 Streamable HTTP 服务
data/kb/      知识库 Markdown(含易混型号族规格手册)
sql/          ch02/ch03/ch04/ch07/ch08/ch09 DDL + 种子
scripts/      建库/向量化/挖知识/各章评估/冒烟/演示
tests/        单测 + 评估集 data/eval_ch04.jsonl(300 题)
dev-notes/    逐章开发留痕
```

## 配置说明

`.env`(gitignored,勿提交;仓库 Public)关键项见 `.env.example`:

- `CHAT_BASE_URL` / `CHAT_MODEL` / `CHAT_API_KEY`:DeepSeek 官方,模型名写上游真名(`deepseek-flash`)
- `EMBED_API_KEY` / `RERANK_API_KEY`:硅基流动,嵌入/重排;BASE_URL 有内置默认
- `DATABASE_URL` / `TEST_DATABASE_URL`:MySQL(`mewhelp` / `mewhelp_test`)
- `MODEL_CONTEXT_WINDOW` / `CONTEXT_BUDGET_TURNS`:ch07 窗口预算
- `SUMMARY_MODEL` / `SUMMARY_BASE_URL` / `SUMMARY_API_KEY`:可选的独立摘要上游
- `MCP_LOGISTICS_URL` / `MCP_AFTERSALES_URL`:ch08 两台 MCP 服务地址，默认本机 8101/8102
- `MCP_TOOL_TIMEOUT` / `TOOL_DEFAULT_TIMEOUT` / `TOOL_MAX_RETRIES`:ch08 工具调用超时及只读重试配置；`DEMO_TICKET_DELAY_SECONDS` 仅用于写入超时验收
- `LANGFUSE_HOST` / `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`:ch09 调用树；本地部署另需 `.env.langfuse`

> 内部基础设施标识(数据库名 `mewhelp`、容器/卷 `mewhelp-*`、localStorage 键)为环境绑定标识,与产品品牌名「知行客服」分离,改名不影响运行。

## 开发留痕

逐章设计决策、Ruling、验收进展见 [`dev-notes/`](dev-notes/)。ch03/ch04/ch06 的真实政策验收待嵌入/重排 key 配齐后跑通。
