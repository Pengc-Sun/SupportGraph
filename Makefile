.PHONY: dev test eval eval-agent seed kb-build kb-vectorize kb-mine eval-retrieval seed-conv eval-mining kb-preview kb-reset milvus-up milvus-down smoke-rag eval-rag eval-check judge-check eval-ch05 mcp-up mcp-down eval-ch08 langfuse-up langfuse-down flywheel flywheel-samples eval-flywheel cost-report calibrate-confidence

calibrate-confidence:  ## ch09 评估集置信度阈值校准
	PYTHONPATH=. uv run python scripts/calibrate_confidence.py

cost-report:  ## ch09 按意图统计 Langfuse token 花销（DAYS=窗口天数）
	PYTHONPATH=. uv run python scripts/cost_by_intent.py --days $(or $(DAYS),7)

eval-flywheel:  ## ch09 定期评估并记录趋势（TRIGGER=手动|定时）
	PYTHONPATH=. uv run python scripts/eval_flywheel.py --triggered-by $(or $(TRIGGER),手动)

flywheel:  ## ch09 批量标准化查重并写入审核队列
	PYTHONPATH=. uv run python scripts/flywheel_pipeline.py

flywheel-samples:  ## ch09 标注样例验证，要求通过率至少 80%
	PYTHONPATH=. uv run python scripts/validate_flywheel_samples.py

langfuse-up:
	@test -f .env.langfuse || { echo "缺少 .env.langfuse；先按 README 的 ch09 步骤生成本机密钥" >&2; exit 1; }
	docker compose -p supportgraph-langfuse --env-file .env.langfuse -f docker-compose.langfuse.yml up -d

langfuse-down:
	docker compose -p supportgraph-langfuse --env-file .env.langfuse -f docker-compose.langfuse.yml down

dev:
	./scripts/dev.sh

test:
	uv run pytest -v

eval:
	uv run python scripts/eval_extract.py

seed:
	docker compose exec -T mysql mysql -uroot -proot mewhelp < sql/ch02-seed.sql

eval-agent:  ## ch05 路由语义标注样例评估(直连图 runtime,需 MySQL)
	PYTHONPATH=. uv run python scripts/eval_agent.py

kb-build:
	PYTHONPATH=. uv run python scripts/build_kb.py

kb-vectorize:
	PYTHONPATH=. uv run python scripts/vectorize_kb.py

kb-mine:
	PYTHONPATH=. uv run python scripts/mine_knowledge.py

eval-retrieval:
	PYTHONPATH=. uv run python scripts/eval_retrieval.py

seed-conv:
	docker exec -i mewhelp-mysql mysql --default-character-set=utf8mb4 -uroot -proot mewhelp < sql/ch03-seed.sql

eval-mining:
	PYTHONPATH=. uv run python scripts/eval_mining.py

kb-preview:
	PYTHONPATH=. uv run python scripts/show_kb.py

kb-reset:
	PYTHONPATH=. uv run python scripts/reset_kb.py

milvus-up:
	docker-compose up -d etcd minio milvus-standalone
	@echo "等待 Milvus 就绪(healthz)..."; \
	for i in $$(seq 1 60); do \
	  curl -sf http://localhost:9091/healthz >/dev/null 2>&1 && echo "Milvus OK" && exit 0; \
	  sleep 3; done; echo "Milvus 未就绪" && exit 1

milvus-down:
	docker-compose stop etcd minio milvus-standalone

smoke-rag:
	PYTHONPATH=. uv run python scripts/smoke_milvus_bm25.py
	PYTHONPATH=. uv run python scripts/smoke_rerank.py

eval-rag:
	PYTHONPATH=. uv run python scripts/eval_ch04.py

eval-check:
	PYTHONPATH=. uv run python scripts/validate_eval_ch04.py

judge-check:
	PYTHONPATH=. uv run python scripts/judge_check.py

eval-ch05:  ## ch05 五验收端到端评估(直连图 runtime,需 MySQL)
	PYTHONPATH=. uv run python -m scripts.eval_ch05


.PHONY: smoke-interrupt
smoke-interrupt:
	uv run python -m scripts.smoke_interrupt

.PHONY: eval-ch06
eval-ch06:
	uv run python -m scripts.eval_ch06

.PHONY: eval-ch07
eval-ch07:
	uv run python -m scripts.eval_ch07

# Two local Streamable HTTP MCP servers (:8101 and :8102).
mcp-up:
	@mkdir -p log data
	@if lsof -nP -iTCP:8101 -sTCP:LISTEN >/dev/null 2>&1; then \
	  echo "MCP logistics :8101 already listening; reusing it"; \
	else \
	  nohup uv run python mcp_servers/logistics_server.py > log/mcp-logistics.log 2>&1 & echo $$! > data/mcp-logistics.pid; \
	  echo "MCP logistics :8101 started"; \
	fi
	@if lsof -nP -iTCP:8102 -sTCP:LISTEN >/dev/null 2>&1; then \
	  echo "MCP aftersales :8102 already listening; reusing it"; \
	else \
	  nohup uv run python mcp_servers/aftersales_server.py > log/mcp-aftersales.log 2>&1 & echo $$! > data/mcp-aftersales.pid; \
	  echo "MCP aftersales :8102 started"; \
	fi
	@uv run python -m scripts.check_mcp_servers

mcp-down:
	@for name in logistics aftersales; do \
	  if test -f data/mcp-$$name.pid; then kill "$$(cat data/mcp-$$name.pid)" 2>/dev/null || true; fi; \
	  rm -f data/mcp-$$name.pid; \
	done
	@echo "MCP servers stopped"

eval-ch08:
	uv run python -m scripts.eval_ch08

# ch10: topic classifier corpus and model quality gate.
ch10-golden:
	PYTHONPATH=. uv run python scripts/ch10/validate_golden.py

ch10-corpus:
	PYTHONPATH=. uv run python scripts/ch10/build_corpus.py
