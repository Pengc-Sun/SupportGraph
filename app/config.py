from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # 这三项故意不给默认值,缺了在启动就报 Field required,直接指向 .env
    chat_model: str
    chat_base_url: str
    chat_api_key: str
    token_budget: int = 2000
    database_url: str = "mysql+asyncmy://root:root@localhost:3306/mewhelp"
    test_database_url: str = "mysql+asyncmy://root:root@localhost:3306/mewhelp_test"
    embed_base_url: str = "https://api.siliconflow.cn/v1"
    embed_api_key: str = ""                 # 真实 key 在 .env 填 EMBED_API_KEY;空值时冒烟/嵌入调用会失败
    embed_model: str = "BAAI/bge-m3"        # 上游真实名,没有别名这一层
    milvus_uri: str = "http://localhost:19530"   # ch04: Lite → Standalone
    retrieval_top_k: int = 3
    retrieval_min_score: float = 0.4
    # ch04 混合检索 + 重排(rerank 走 Jina/Cohere 式 /rerank 协议,单独一组配置)
    rerank_base_url: str = "https://api.siliconflow.cn/v1"
    rerank_api_key: str = ""                # 真实 key 在 .env 填 RERANK_API_KEY;空值时冒烟 SKIP
    rerank_model: str = "BAAI/bge-reranker-v2-m3"    # 上游真名,带 BAAI/ 前缀
    recall_top_k: int = 50        # dense/BM25 各召回 Top-50
    rerank_top_k: int = 10        # 精排出 Top-10
    rerank_min_score: float = 0.3 # 重排最高分低于此 → 检索证据低,拒答
    # ch05 图编排
    max_agent_steps: int = 6              # ReAct 环最大步数(封顶,超则兜底)
    # token 花销不在环里卡:那是成本控制,归 ch09 跟 Langfuse 的账一起看
    checkpointer_db_path: str = "data/ch05_checkpoints.sqlite"  # LangGraph checkpointer(data/*.sqlite* 已 gitignore)

    # ch06 意图识别模型配置(先求准:默认大模型;降级路仅种子,本章不实现运行时)
    intent_model: str = ""            # 意图识别模型名;空=回落 chat_model
    intent_small_model: str = ""      # 降级路小模型(种子,未接运行时)
    intent_mode: str = "accuracy"     # accuracy=只用大模型;cost=小模型判→低置信升级大模型(未实现)
    intent_conf_threshold: float = 0.6  # cost 模式升级阈值(种子)

    # ch07 会话上下文预算
    model_context_window: int = 0
    context_budget_turns: int = 20
    max_user_input_tokens: int = 2000
    max_output_tokens: int = 10000
    system_prompt_tokens: int = 700
    evidence_tokens_per_chunk: int = 160
    layer1_ratio: float = 0.7
    layer2_reply_keep_chars: int = 60
    layer2_tool_keep_tokens: int = 200
    tool_result_max_tokens: int = 3000
    agent_step_ai_tokens: int = 500
    summary_inject_segments: int = 3
    summary_tokens_per_segment: int = 250
    budget_safety_margin: int = 1000
    zh_chars_per_token: float = 1.2
    context_window_max_tokens: int = 0
    summary_model: str = ""
    summary_base_url: str = ""
    summary_api_key: str = ""

    # ch08 工具注册、执行与 MCP 连接
    mcp_logistics_url: str = "http://127.0.0.1:8101/mcp"
    mcp_aftersales_url: str = "http://127.0.0.1:8102/mcp"
    tool_default_timeout: float = 5.0
    mcp_tool_timeout: float = 10.0
    tool_max_retries: int = 2
    demo_ticket_delay_seconds: float = 0.0

    # ch09: optional self-hosted Langfuse tracing.
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = ""
    evidence_confidence_threshold: float = 0.14  # Ch09 eval_ch04 calibration: Youden J=0.911 (240 questions).

settings = Settings()
