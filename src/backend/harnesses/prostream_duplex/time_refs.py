"""Parse spoken or typed time references for memory retrieval only."""

import re

_DIGITS = dict(zip("零一二三四五六七八九", range(10))) | {"〇": 0, "两": 2}
_UNITS = {"十": 10, "百": 100, "千": 1000}
_CN = re.compile(r"[零一二三四五六七八九〇两十百千]{1,8}(?=\s*[分秒])")
_ONES = "zero one two three four five six seven eight nine".split()
_TEENS = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_NUMBERS = dict(zip(_ONES + _TEENS, range(20))) | dict(zip(_TENS, range(20, 100, 10)))
_EN = re.compile(
    rf"\b(?:{'|'.join(_TENS)})(?:[ -]+(?:{'|'.join(_ONES[1:])}))?(?=\s+(?:minutes?|seconds?)\b)"
    rf"|\b(?:{'|'.join(_ONES + _TEENS)})(?=\s+(?:minutes?|seconds?)\b)",
    re.I,
)
_SECONDS = r"(\d+(?:\.\d+)?)\s*(?:秒钟?|s\b|seconds?\b)"
_REF = re.compile(
    rf"(?<![\d.])(?:(\d{{1,4}})[:：]([0-5]\d)(?!\d)"
    rf"|(\d+)\s*(?:分钟|分(?=\s*\d+\s*秒)|minutes?\b)(?:\s*(?:and\s+)?{_SECONDS})?"
    rf"|{_SECONDS})\s*(前|ago\b)?",
    re.I,
)


def _chinese(match):
    total = digit = 0
    for c in match[0]:
        if c in _UNITS:
            total += (digit or 1) * _UNITS[c]
            digit = 0
        else:
            digit = digit * 10 + _DIGITS[c]
    return str(total + digit)


def _english(match):
    return str(sum(_NUMBERS[w] for w in match[0].lower().replace("-", " ").split()))


def time_targets(question, now):
    """Keep up to four targets in speech order. Never change the user's prompt."""
    normalized = _EN.sub(_english, _CN.sub(_chinese, question))
    points = []
    for ref in _REF.finditer(normalized):
        mm, ss, minutes, rest, seconds, ago = ref.groups()
        t = float(mm or minutes or 0) * 60 + float(ss or rest or seconds or 0)
        points.append(now - t if ago else t)
        if len(points) == 4:
            break
    return points
