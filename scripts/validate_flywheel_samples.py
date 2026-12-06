"""Check prompt behavior against labeled normalization and matching examples."""

import asyncio
import json
from pathlib import Path

from app.core.flywheel import normalize_and_match

SAMPLES = Path(__file__).resolve().parent.parent / "tests/data/flywheel_samples.json"
THRESHOLD = 0.8


async def main() -> int:
    samples = json.loads(SAMPLES.read_text(encoding="utf-8"))
    passed = 0
    for sample in samples:
        try:
            result = await normalize_and_match(sample["raw_question"], sample["candidates"])
        except Exception as exc:
            print(f"✗ {sample['raw_question'][:24]}… 调用失败 {type(exc).__name__}")
            continue
        match_ok = result.matched_question_id == sample["expect_match"]
        wording_ok = all(word in result.normalized_question
                         for word in sample["expect_keywords"])
        passed += match_ok and wording_ok
        mark = "✓" if match_ok and wording_ok else "✗"
        print(f"{mark} {sample['raw_question'][:24]}… → {result.normalized_question} "
              f"match={result.matched_question_id}(期望 {sample['expect_match']})")
    rate = passed / len(samples)
    print(f"通过 {passed}/{len(samples)} = {rate:.0%}（线 {THRESHOLD:.0%}）")
    return 0 if rate >= THRESHOLD else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
