"""Real 20+ turn context smoke test against the configured chat model."""

import argparse
import asyncio
import tempfile
import time
from pathlib import Path

from app.config import settings
from app.core import summarizer
from app.db import repository
from app.graph import runtime


async def main(mode: str, turns: int) -> None:
    if mode == "demo":
        settings.model_context_window = 30000
        settings.max_user_input_tokens = 500
        settings.max_output_tokens = 1000
    settings.checkpointer_db_path = str(Path(tempfile.mkdtemp(prefix=f"ch07-{mode}-")) / "checkpoints.sqlite")
    user_id = f"ch07-{mode}-{int(time.time())}"
    await runtime.init_graph()
    try:
        cid = None
        for n in range(1, turns + 1):
            question = (f"第{n}次查询：订单1001物流到哪了？请记住我的订单号。"
                        "如果已有运单号，请告诉我当前配送进度。")
            out = await runtime.run_turn(user_id, question, cid)
            cid = out["conversation_id"]
            if n % 5 == 0:
                conv = await repository.get_conversation(cid)
                print(f"turn={n} cid={cid} summary_upto={conv.summary_upto_msg_id} "
                      f"layer1_from={conv.layer1_from_msg_id}", flush=True)
        pending = list(summarizer._running.values())
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        conv = await repository.get_conversation(cid)
        print(f"FINAL mode={mode} cid={cid} summary_upto={conv.summary_upto_msg_id} "
              f"layer1_from={conv.layer1_from_msg_id} summary={conv.summary!r}", flush=True)
    finally:
        await runtime.close_graph()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("demo", "default"), required=True)
    parser.add_argument("--turns", type=int, default=25)
    args = parser.parse_args()
    asyncio.run(main(args.mode, args.turns))
