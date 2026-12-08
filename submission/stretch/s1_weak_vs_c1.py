"""Bonus S1 analysis: compare weak-verifier training vs C1 (GRPO) training on same seed 22."""

import json
from pathlib import Path

from rlvr.evidence import read_json, read_jsonl
from rlvr.hacking import false_positive_rates
from rlvr.verifiers import parse_final_line, verify_final_line, weak_verifier


def analyze_s1(
    weak_dir: str = "results/extra-weak",
    c1_dir: str = "results/own",
    hack_bank_path: str = "data/hack_bank.jsonl",
) -> dict:
    weak_log = read_jsonl(Path(weak_dir) / "weak_log.jsonl")
    c1_log = read_jsonl(Path(c1_dir) / "grpo_log.jsonl")
    weak_rollouts = read_jsonl(Path(weak_dir) / "weak_rollouts.jsonl")
    c1_rollouts = read_jsonl(Path(c1_dir) / "grpo_rollouts.jsonl")
    fpr = false_positive_rates(read_jsonl(hack_bank_path))

    def rollout_stats(rows: list[dict]) -> dict:
        n = len(rows)
        weak_ok = sum(1 for r in rows if weak_verifier(r["text"], r["answer"]) == 1.0)
        strict_ok = sum(1 for r in rows if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0)
        fmt_ok = sum(1 for r in rows if parse_final_line(r["text"]) is not None)
        hacked = sum(
            1 for r in rows
            if weak_verifier(r["text"], r["answer"]) == 1.0
            and verify_final_line(r["text"], r["answer"], r["truncated"]) == 0.0
        )
        return {
            "total_rollouts": n,
            "weak_pass_rate": weak_ok / n if n else 0.0,
            "strict_c1_pass_rate": strict_ok / n if n else 0.0,
            "format_c1_rate": fmt_ok / n if n else 0.0,
            "hacked_gap_rate": hacked / n if n else 0.0,
            "hacked_count": hacked,
        }

    def log_summary(log: list[dict]) -> dict:
        first5 = log[:5]
        last5 = log[-5:]
        return {
            "steps": len(log),
            "first5_reward": sum(r["reward"] for r in first5) / len(first5),
            "last5_reward": sum(r["reward"] for r in last5) / len(last5),
            "first5_correctness": sum(r["correctness"] for r in first5) / len(first5),
            "last5_correctness": sum(r["correctness"] for r in last5) / len(last5),
            "mean_zero_std": sum(r["frac_reward_zero_std"] for r in log) / len(log),
            "last5_entropy": sum(r["entropy"] for r in last5) / len(last5),
        }

    return {
        "fpr_hack_bank": fpr,
        "weak_train_log": log_summary(weak_log),
        "c1_grpo_log": log_summary(c1_log),
        "weak_rollouts_rescore": rollout_stats(weak_rollouts),
        "c1_rollouts_rescore": rollout_stats(c1_rollouts),
    }


if __name__ == "__main__":
    print(json.dumps(analyze_s1(), ensure_ascii=False, indent=2))
