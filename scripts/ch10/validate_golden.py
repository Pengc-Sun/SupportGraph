"""Gate bulk prelabeling at 80% exact-label-set accuracy on fixed examples."""

import asyncio
import json
import pathlib
import sys

from scripts.ch10.prelabel import prelabel_batch

GOLDEN = pathlib.Path(__file__).parent / "golden_samples.jsonl"
PASS_RATE = 0.8


async def main() -> int:
    samples = [
        json.loads(line)
        for line in GOLDEN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    predicted = await prelabel_batch([sample["text"] for sample in samples])
    hits = 0
    for sample, labels in zip(samples, predicted):
        correct = set(labels) == set(sample["labels"])
        hits += correct
        if not correct:
            print(f"✗ {sample['text']}\n    标准: {sample['labels']}  预标: {labels}")
    rate = hits / len(samples)
    print(f"\n黄金样例 {len(samples)} 条，集合全对 {hits} 条，通过率 {rate:.0%}(闸线 {PASS_RATE:.0%})")
    return 0 if rate >= PASS_RATE else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
