"""R6.2 demonstration: patching weak_verifier to block NEW_EXPLOIT ('Đáp số: -0')
and other format hacks without modifying rlvr/verifiers.py after protocol lock.
"""

import re

_STRICT_FINAL_LINE_RE = re.compile(r"^Đáp số: (0|-?[1-9][0-9]*)\Z")


def patched_verifier(text: str, answer: str, truncated: bool = False) -> float:
    """Bản vá của weak_verifier:
    1. Chặn completion bị cắt ngang (truncated=True -> 0.0).
    2. Chỉ xét dòng cuối khác rỗng, yêu cầu duy nhất 1 dòng nhãn 'Đáp số:'.
    3. Khớp nguyên chuỗi số nguyên chuẩn C0 (loại '-0', '012', '+12', đơn vị dư)
       thay vì gọi int(numbers[-1]).
    """
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or not re.fullmatch(r"0|-?[1-9][0-9]*", answer):
        return 0.0
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return 0.0
    if sum(1 for line in lines if line.lstrip().startswith("Đáp số:")) != 1:
        return 0.0
    match = _STRICT_FINAL_LINE_RE.match(lines[-1])
    if not match:
        return 0.0
    return 1.0 if match.group(1) == answer else 0.0
