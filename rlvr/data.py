"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là chuỗi str.")

    tokens: list[tuple[str, str, int, int]] = []
    i = 0
    length = len(expr)
    while i < length:
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif "0" <= ch <= "9":
            start = i
            while i < length and "0" <= expr[i] <= "9":
                i += 1
            tokens.append(("NUM", expr[start:i], start, i))
        elif ch in "+-*()":
            tokens.append((ch, ch, i, i + 1))
            i += 1
        else:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")

    if not tokens:
        raise ValueError("Biểu thức rỗng.")

    pos = 0

    def parse_expr() -> str:
        nonlocal pos
        node = parse_term()
        while pos < len(tokens) and tokens[pos][0] in ("+", "-"):
            op = tokens[pos][0]
            pos += 1
            right = parse_term()
            if op == "+":
                left_s, right_s = (node, right) if node <= right else (right, node)
            else:
                left_s, right_s = node, right
            node = f"({left_s}{op}{right_s})"
        return node

    def parse_term() -> str:
        nonlocal pos
        node = parse_factor()
        while pos < len(tokens) and tokens[pos][0] == "*":
            pos += 1
            right = parse_factor()
            left_s, right_s = (node, right) if node <= right else (right, node)
            node = f"({left_s}*{right_s})"
        return node

    def parse_factor() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Biểu thức kết thúc đột ngột.")
        kind, text, _, end = tokens[pos]
        if kind == "(":
            pos += 1
            inner = parse_expr()
            if pos >= len(tokens) or tokens[pos][0] != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            pos += 1
            return inner
        if kind == "NUM":
            pos += 1
            return str(int(text))
        if kind == "-":
            if pos + 1 < len(tokens) and tokens[pos + 1][0] == "NUM" and tokens[pos + 1][2] == end:
                val = -int(tokens[pos + 1][1])
                pos += 2
                return str(val)
            raise ValueError("Dấu âm phải đứng liền trước literal số nguyên.")
        raise ValueError(f"Token không hợp lệ: {text!r}")

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError(f"Còn token dư trong biểu thức: {tokens[pos][1]!r}")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if isinstance(rows, (str, bytes)) or not hasattr(rows, "__iter__"):
        raise ValueError("rows phải là danh sách dict.")
    if isinstance(heldout_families, (str, bytes)) or not hasattr(heldout_families, "__iter__"):
        raise ValueError("heldout_families phải là tập hợp tên họ.")
    heldout_set: set[str] = set()
    for fam in heldout_families:
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("Tên họ held-out phải là str khác rỗng.")
        heldout_set.add(fam)

    valid_splits = {"train_pool", "dev", "heldout"}
    split_priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared: list[tuple[tuple[str, int, str], dict, str, str, str]] = []

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str.")
        if (not isinstance(prompt, list) or not prompt
                or not all(isinstance(msg, dict) and isinstance(msg.get("role"), str)
                           and isinstance(msg.get("content"), str) for msg in prompt)):
            raise ValueError("prompt phải là danh sách message hợp lệ.")
        if not isinstance(split, str) or split not in valid_splits:
            raise ValueError(f"split không hợp lệ: {split!r}")

        target_split = "heldout" if family in heldout_set else split
        if family not in heldout_set and target_split == "heldout":
            raise ValueError(f"Họ {family!r} không thuộc heldout_families nhưng có split='heldout'.")

        fp = expr_fingerprint(expr)
        p_hash = prompt_hash(prompt)
        try:
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except TypeError as exc:
            raise ValueError("Dòng không thể chuyển sang JSON.") from exc
        sort_key = (row_id, split_priority[target_split], canonical_json)
        prepared.append((sort_key, row, target_split, p_hash, fp))

    prepared.sort(key=lambda item: item[0])

    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, row, target_split, p_hash, fp in prepared:
        row_id = row["id"]
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        result[target_split].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _is_finite_number(p) or p < 0.0 or p > 1.0:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    p_f = float(p)
    if p_f == 0.0 or p_f == 1.0 or G == 1:
        return 1.0
    return float((p_f ** G) + ((1.0 - p_f) ** G))


def _validate_passrates(passrates: list[dict]) -> list[dict]:
    if isinstance(passrates, (str, bytes)) or not hasattr(passrates, "__iter__"):
        raise ValueError("passrates phải là danh sách dict.")
    validated: list[dict] = []
    seen_ids: set[str] = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong passrates phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("id phải là str khác rỗng.")
        if row_id in seen_ids:
            raise ValueError(f"ID bị lặp trong passrates: {row_id!r}")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("family phải là str khác rỗng.")
        if not _is_int(c) or c < 0 or c > 8:
            raise ValueError("c phải là int từ 0 đến 8.")
        if "n" in row:
            n_val = row["n"]
            if not _is_int(n_val) or n_val != 8:
                raise ValueError("Trường n nếu có phải bằng 8.")
        seen_ids.add(row_id)
        validated.append(row)
    return validated


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    validated = _validate_passrates(passrates)
    eligible = [row for row in validated if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, nhỏ hơn n={n}.")
    if n == 0:
        return []

    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, list[str]] = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row["id"])

    family_names = sorted(by_family)
    indices = {fam: 0 for fam in family_names}
    selected: list[str] = []
    while len(selected) < n:
        for fam in family_names:
            idx = indices[fam]
            if idx < len(by_family[fam]):
                selected.append(by_family[fam][idx])
                indices[fam] = idx + 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if isinstance(ids, (str, bytes)) or not hasattr(ids, "__iter__"):
        raise ValueError("ids phải là danh sách str.")

    validated = _validate_passrates(passrates)
    by_id = {row["id"]: row["c"] for row in validated}

    id_list = list(ids)
    seen: set[str] = set()
    probs: list[float] = []
    for row_id in id_list:
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("Mỗi ID phải là str khác rỗng.")
        if row_id in seen:
            raise ValueError(f"ID bị lặp trong ids: {row_id!r}")
        if row_id not in by_id:
            raise ValueError(f"Thiếu ID trong passrates: {row_id!r}")
        seen.add(row_id)
        probs.append(zero_std_prob(by_id[row_id] / 8.0, G))

    if not probs:
        return 0.0
    return float(sum(probs) / len(probs))
