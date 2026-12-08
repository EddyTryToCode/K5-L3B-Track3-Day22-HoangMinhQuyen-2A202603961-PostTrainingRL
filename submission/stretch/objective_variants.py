"""Bonus S4: Policy-gradient objective variants (Dr. GRPO and GSPO).

1. Dr. GRPO (Liu et al., 2025):
   - Bỏ chia cho std nhóm (scale="none") để tránh thiên lệch độ khó theo câu hỏi.
   - Gộp loss bằng cách chia tổng token loss của cả batch cho (num_sequences * max_len)
     thay vì trung bình từng completion (GRPO) hay tổng số token hợp lệ (DAPO), giúp
     loại bỏ thiên lệch độ dài (length bias).

   Ví dụ tính tay:
     per_token = [[-1.0], [1.0, 1.0, 1.0]], mask = [[1], [1, 1, 1]], max_len = 4
     - Tổng loss giữ lại = -1 + 1 + 1 + 1 = 2.0
     - Mẫu số = 2 * 4 = 8 -> Dr. GRPO loss = 2.0 / 8 = 0.25
     (So sánh: GRPO = (-1 + 1)/2 = 0.0; DAPO = 2 / 4 = 0.5.)

2. GSPO (Sequence-level Importance Sampling, Zheng et al., 2025):
   - Thay ratio mức token r_t bằng ratio mức chuỗi (trung bình hình học các ratio token):
       s_i = exp(mean_{t: mask_t=1} log(r_t))
   - Sau đó clip s_i trong [1 - eps_low, 1 + eps_high] và tính
       loss_i = -min(s_i * A_i, clip(s_i) * A_i)

   Ví dụ tính tay:
     token_ratios = [1.0, 1.44], mask = [1, 1], adv = 1.0, eps_low = 0.2, eps_high = 0.2
     - s_i = exp((ln(1.0) + ln(1.44)) / 2) = sqrt(1.44) = 1.2
     - clip(1.2, 0.8, 1.2) = 1.2 -> loss_i = -min(1.2 * 1.0, 1.2 * 1.0) = -1.2
"""

import math

from rlvr.objectives import clipped_token_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Dr. GRPO advantage: chỉ trừ trung bình nhóm, không chia std."""
    return group_advantages(rewards, G, scale="none", eps=0.0)


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Dr. GRPO loss aggregation: chia tổng loss token hợp lệ cho (N * max_len)."""
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list cùng độ dài.")
    if not per_token:
        return 0.0

    total_loss = 0.0
    for row_loss, row_mask in zip(per_token, mask):
        if len(row_loss) != len(row_mask):
            raise ValueError("Mỗi hàng của per_token và mask phải cùng độ dài.")
        for val, m in zip(row_loss, row_mask):
            if m not in (0, 1) or isinstance(m, bool):
                raise ValueError("mask chỉ nhận 0 hoặc 1.")
            if m == 1:
                total_loss += float(val)
    return float(total_loss / (len(per_token) * max_len))


def gspo_sequence_loss(
    token_ratios: list[float],
    mask: list[int],
    adv: float,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """GSPO sequence-level importance sampling loss cho một completion."""
    if len(token_ratios) != len(mask):
        raise ValueError("token_ratios và mask phải cùng độ dài.")
    kept_logs: list[float] = []
    for r, m in zip(token_ratios, mask):
        if m not in (0, 1) or isinstance(m, bool):
            raise ValueError("mask chỉ nhận 0 hoặc 1.")
        if m == 1:
            if r <= 0.0 or not math.isfinite(r):
                raise ValueError("ratio mức token phải dương hữu hạn.")
            kept_logs.append(math.log(r))
    if not kept_logs:
        return 0.0
    seq_ratio = math.exp(sum(kept_logs) / len(kept_logs))
    return clipped_token_loss(seq_ratio, adv, eps_low=eps_low, eps_high=eps_high)
