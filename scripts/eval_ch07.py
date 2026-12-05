"""Three real-model checks of append-only customer-service summaries."""

import asyncio
import re

from app.core.summarizer import summarize_dialog


CASES = [
    ("事实保留", "", "用户:你好呀。订单1001的猫粮已经签收，但包装破损，我想申请退款。\n客服:已记录订单1001包装破损的退款诉求。", ["1001", "包装破损", "退款"]),
    ("无编造", "", "用户:订单2468的猫砂少发一袋。\n客服:请提供外包装照片以便核实。", ["2468", "少发", "照片"]),
    ("旧段不复述", "订单9999已发货。", "用户:订单9999的收货地址需要改为上海浦东。\n客服:已提醒用户地址变更须由人工核实。", ["9999", "上海浦东", "人工"]),
]


async def main():
    for title, old, dialog, facts in CASES:
        result = await summarize_dialog(old, dialog)
        assert 20 <= len(result) <= 250, (title, "length", result)
        assert all(f in result for f in facts), (title, "missing fact", result)
        assert "你好呀" not in result, (title, "chitchat", result)
        # Explicit numbers in a new segment must be grounded in its source dialog.
        assert set(re.findall(r"\d+", result)) <= set(re.findall(r"\d+", dialog)), (title, "invented number", result)
        print(f"PASS {title}: {result}")
    print("3/3 PASS")


if __name__ == "__main__":
    asyncio.run(main())
