"""Pure corpus preparation functions for the ch10 classifier."""

import random
import re

from app.core.taxonomy import LABEL2ID

_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_LONG_DIGITS = re.compile(r"\d{10,}")
_WX_QQ = re.compile(r"(微信|weixin|wx|QQ|qq)[号:： ]*[A-Za-z0-9_-]{5,} ?")


def desensitize(text: str) -> str:
    """Mask phone, long numeric identifier, and WeChat/QQ account strings."""
    text = _PHONE.sub("[手机号]", text)
    text = _LONG_DIGITS.sub("[单号]", text)
    return _WX_QQ.sub(lambda match: match.group(1) + "[账号]", text)


def dedupe(samples: list[dict]) -> list[dict]:
    """Keep the first occurrence of each nonblank, stripped text."""
    seen: set[str] = set()
    output: list[dict] = []
    for sample in samples:
        text = sample["text"].strip()
        if text and text not in seen:
            seen.add(text)
            output.append({**sample, "text": text})
    return output


def split_dataset(
    samples: list[dict], seed: int = 42
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split near 80/10/10 by label combination, folding rare combinations."""
    rng = random.Random(seed)
    combinations: dict[tuple[str, ...], list[dict]] = {}
    for sample in samples:
        key = tuple(sorted(sample["labels"], key=LABEL2ID.get))
        combinations.setdefault(key, []).append(sample)

    strata: dict[tuple[str, ...], list[dict]] = {}
    for key, items in combinations.items():
        target = key if len(items) >= 10 else (min(key, key=LABEL2ID.get),)
        strata.setdefault(target, []).extend(items)

    train: list[dict] = []
    val: list[dict] = []
    test: list[dict] = []
    for key in sorted(strata):
        items = list(strata[key])
        rng.shuffle(items)
        count = len(items)
        test_count = max(1, round(count * 0.1)) if count >= 3 else 0
        val_count = max(1, round(count * 0.1)) if count >= 3 else 0
        test.extend(items[:test_count])
        val.extend(items[test_count:test_count + val_count])
        train.extend(items[test_count + val_count:])
    return train, val, test
