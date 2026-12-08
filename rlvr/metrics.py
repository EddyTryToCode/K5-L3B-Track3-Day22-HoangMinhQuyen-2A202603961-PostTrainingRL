"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b và families phải là dict.")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("Ba dict phải có cùng tập ID khác rỗng.")

    by_family: dict[str, list[tuple[str, float]]] = {}
    all_deltas: list[float] = []
    for item_id in a:
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("Mỗi ID phải là str khác rỗng.")
        va = a[item_id]
        vb = b[item_id]
        fam = families[item_id]
        if not _is_finite_number(va) or not _is_finite_number(vb):
            raise ValueError("Giá trị trong a và b phải là số thực hữu hạn.")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("Tên họ phải là str khác rỗng.")
        delta = float(va) - float(vb)
        all_deltas.append(delta)
        by_family.setdefault(fam, []).append((item_id, delta))

    ordered_groups: list[list[float]] = []
    for fam in sorted(by_family):
        pairs = sorted(by_family[fam], key=lambda item: item[0])
        ordered_groups.append([d for _, d in pairs])

    total_n = len(all_deltas)
    point_est = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for group in ordered_groups:
            m = len(group)
            for _ in range(m):
                acc += group[rng.randrange(m)]
        boot_means.append(acc / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return float(point_est), float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _aggregate_subset(rows: list[dict], k_vals: list[int]) -> dict:
    by_id: dict[str, list[dict]] = {}
    greedy_correct: list[int] = []
    formatted_sum = 0
    truncated_sum = 0
    length_sum = 0

    for row in rows:
        formatted_sum += int(row["formatted"])
        truncated_sum += int(row["truncated"])
        length_sum += row["length"]
        if row["greedy"]:
            greedy_correct.append(row["correct"])
        else:
            by_id.setdefault(row["id"], []).append(row)

    total_rows = len(rows)
    out: dict[str, float] = {}
    for k in k_vals:
        scores = [
            pass_at_k(len(samples), sum(s["correct"] for s in samples), k)
            for samples in by_id.values()
        ]
        out[f"pass_at_{k}"] = float(sum(scores) / len(scores))

    out["greedy_accuracy"] = float(sum(greedy_correct) / len(greedy_correct))
    out["format_rate"] = float(formatted_sum / total_rows)
    out["truncation_rate"] = float(truncated_sum / total_rows)
    out["mean_length"] = float(length_sum / total_rows)
    return out


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Ví dụ một ID có hai mẫu thường với một đúng và một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if isinstance(k_list, (str, bytes)) or not hasattr(k_list, "__iter__"):
        raise ValueError("k_list phải là dãy int dương duy nhất.")
    k_vals = list(k_list)
    if not all(_is_int(k) and k >= 1 for k in k_vals) or len(set(k_vals)) != len(k_vals):
        raise ValueError("k_list phải gồm các int dương duy nhất.")

    if isinstance(rows, (str, bytes)) or not hasattr(rows, "__iter__"):
        raise ValueError("rows phải là danh sách dict.")
    row_list = list(rows)
    if not row_list:
        return {}

    by_ckpt: dict[str, list[dict]] = {}
    pair_family: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = {}
    pair_greedy: dict[tuple[str, str], int] = {}
    pair_non_greedy: dict[tuple[str, str], int] = {}

    for row in row_list:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        item_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt.strip():
            raise ValueError("checkpoint phải là str khác rỗng.")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("id phải là str khác rỗng.")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")

        pair = (ckpt, item_id)
        if pair in pair_family:
            if pair_family[pair] != fam:
                raise ValueError(f"Cặp {pair} có nhiều hơn một family.")
        else:
            pair_family[pair] = fam
            pair_samples[pair] = set()
            pair_greedy[pair] = 0
            pair_non_greedy[pair] = 0

        if sample_idx in pair_samples[pair]:
            raise ValueError(f"Trùng sample_idx={sample_idx} cho cặp {pair}.")
        pair_samples[pair].add(sample_idx)
        if greedy:
            pair_greedy[pair] += 1
        else:
            pair_non_greedy[pair] += 1

        by_ckpt.setdefault(ckpt, []).append(row)

    max_k = max(k_vals) if k_vals else 0
    for pair in pair_family:
        if pair_greedy[pair] != 1:
            raise ValueError(f"Cặp {pair} phải có đúng 1 mẫu greedy.")
        if pair_non_greedy[pair] < 1:
            raise ValueError(f"Cặp {pair} phải có ít nhất 1 mẫu thường.")
        if max_k > pair_non_greedy[pair]:
            raise ValueError(f"k={max_k} vượt quá số mẫu thường ({pair_non_greedy[pair]}) của {pair}.")

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt):
        ckpt_rows = by_ckpt[ckpt]
        summary = _aggregate_subset(ckpt_rows, k_vals)
        by_fam_rows: dict[str, list[dict]] = {}
        for row in ckpt_rows:
            by_fam_rows.setdefault(row["family"], []).append(row)
        summary["by_family"] = {
            fam: _aggregate_subset(by_fam_rows[fam], k_vals)
            for fam in sorted(by_fam_rows)
        }
        result[ckpt] = summary
    return result
