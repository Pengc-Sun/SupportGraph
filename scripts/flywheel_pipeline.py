"""Batch unanswered questions into the review queue (requires MySQL and chat API)."""

import asyncio

from app.core.flywheel import process_pending


async def main() -> None:
    stats = await process_pending(limit=200)
    print(f"本轮处理 {stats['processed']} 条：新建 {stats['created']}，"
          f"归并 {stats['merged']}，跳过待重试 {stats['skipped']}")


if __name__ == "__main__":
    asyncio.run(main())
