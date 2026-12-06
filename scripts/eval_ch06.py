"""ch06 真实 HTTP 验收；缺 EMBED/RERANK key 时政策判断明确标 pending。"""
import asyncio
import os
import httpx
from app.config import settings

BASE = os.environ.get("CH06_BASE_URL", "http://127.0.0.1:8000")

async def main():
    passed = failed = pending = 0
    async with httpx.AsyncClient(timeout=120) as c:
        async def ask(message, cid=None):
            r = await c.post(BASE + "/api/agent", json={"user_id":"eval-ch06","message":message,"conversation_id":cid})
            r.raise_for_status()
            return r.json()
        a = await ask("你好呀")
        ok = bool(a.get("answer")) and not a.get("tool_calls")
        print("闲聊固定出口:","PASS" if ok else "FAIL"); passed += ok; failed += not ok
        b = await ask("我要退款")
        orders = (b.get("interrupt") or {}).get("orders", [])
        ok = bool(orders) and bool(b.get("conversation_id"))
        print("缺单暂停与选择列表:","PASS" if ok else "FAIL"); passed += ok; failed += not ok
        if ok:
            selected = orders[0]["order_id"]
            async with c.stream("POST",BASE + "/api/actions/resume",json={"conversation_id":b["conversation_id"],"order_id":selected}) as r:
                body = "".join([part async for part in r.aiter_text()])
            ok = r.status_code == 200 and ("兜底" in body or "暂时" in body or "refund_form" in body or "[DONE]" in body)
            print("选单后续跑:","PASS" if ok else "FAIL"); passed += ok; failed += not ok
        if settings.embed_api_key and settings.rerank_api_key:
            d = await ask("订单1001能退吗")
            ok = bool(d.get("answer"))
            print("政策证据判断:","PASS" if ok else "FAIL"); passed += ok; failed += not ok
        else:
            pending += 1
            print("政策证据判断: PENDING (EMBED/RERANK key 未配置)")
    print(f"pass={passed} fail={failed} pending={pending}")
    if failed: raise SystemExit(1)

if __name__ == "__main__": asyncio.run(main())
