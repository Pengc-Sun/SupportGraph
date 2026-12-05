"""指代消解标注评估:多轮带指代补全 + 已完整透传。需上游可用。
用法:.venv/bin/python -m scripts.eval_coref"""
import asyncio

from app.core.coref import resolve

# (history, query, 期望:'rewrite' 补出实体 / 'passthrough' 原样)
CASES = [
    ("用户:蓝牙耳机什么时候到货\n客服:预计明天送达", "这个能退吗", "rewrite"),
    ("用户:订单1001买的猫粮\n客服:已发货", "它到哪了", "rewrite"),
    ("", "蓝牙耳机的保修期是多久", "passthrough"),
    ("", "退货运费谁承担", "passthrough"),
]


async def main():
    failures = 0
    for hist, q, kind in CASES:
        got = await resolve(q, hist)
        changed = got != q
        ok = (changed and kind == "rewrite") or (not changed and kind == "passthrough")
        failures += not ok
        print(f"{'✅' if ok else '❌'} {q!r} -> {got!r} 期望={kind}")
    print("\n(DeepSeek 非确定性;透传类必须不改,补全类应含上文实体。抖动如实重跑记录)")

    if failures:
        raise SystemExit(1)

if __name__ == "__main__":
    asyncio.run(main())
