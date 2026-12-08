"""Bonus S3: Strict JSON verifier for {"net_quantity": <int>} outputs.

Chặn khóa trùng (duplicate keys) bằng object_pairs_hook, từ chối bool (vì
isinstance(True, int) trong Python), float, chuỗi số, thừa/thiếu khóa, và
completion bị cắt ngang (truncated=True).
"""

import json


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Trùng khóa JSON: {key!r}")
        obj[key] = value
    return obj


def parse_json_net_quantity(text: str) -> int | None:
    """Parse JSON object có duy nhất khóa 'net_quantity' mang giá trị int chuẩn."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        data = json.loads(stripped, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict) or set(data.keys()) != {"net_quantity"}:
        return None
    value = data["net_quantity"]
    if not isinstance(value, int) or isinstance(value, bool):
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm đầu ra JSON {"net_quantity": <int>}. Trả 1.0 nếu khớp answer, ngược lại 0.0."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated:
        return 0.0
    try:
        target = int(answer)
    except ValueError:
        return 0.0
    if str(target) != answer:
        return 0.0
    parsed = parse_json_net_quantity(text)
    if parsed is None:
        return 0.0
    return 1.0 if parsed == target else 0.0
