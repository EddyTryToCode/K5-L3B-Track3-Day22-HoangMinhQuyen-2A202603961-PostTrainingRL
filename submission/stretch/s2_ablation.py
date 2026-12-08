"""Bonus S2 analysis: ablation GRPO + online_sampling vs baseline GRPO (same seed 22)."""

import json
from pathlib import Path

from rlvr.evidence import read_json, read_jsonl


def analyze_s2(
    abl_dir: str = "results/abl_online_sampling",
    grpo_dir: str = "results/own",
) -> dict:
    abl_manifest = read_json(Path(abl_dir) / "manifest.json")
    grpo_manifest = read_json(Path(grpo_dir) / "manifest.json")
    abl_log = read_jsonl(Path(abl_dir) / "grpo_log.jsonl")
    grpo_log = read_jsonl(Path(grpo_dir) / "grpo_log.jsonl")

    ds_events = abl_manifest["train"]["grpo"]["dynamic_sampling"] or []
    total_generated = sum(e["groups_generated"] for e in ds_events)
    total_kept = sum(len(e["kept"]) for e in ds_events)
    total_filled = sum(len(e["filled"]) for e in ds_events)
    total_dropped = total_generated - total_kept - total_filled
    total_rounds = sum(e["rounds"] for e in ds_events)
    mean_rounds = total_rounds / len(ds_events) if ds_events else 0.0
    mean_signal_rate = sum(e["signal_rate"] for e in ds_events) / len(ds_events) if ds_events else 0.0

    def summarize_log(log: list[dict]) -> dict:
        first5 = log[:5]
        last5 = log[-5:]
        return {
            "steps": len(log),
            "first5_reward": sum(r["reward"] for r in first5) / len(first5),
            "last5_reward": sum(r["reward"] for r in last5) / len(last5),
            "first5_correctness": sum(r["correctness"] for r in first5) / len(first5),
            "last5_correctness": sum(r["correctness"] for r in last5) / len(last5),
            "mean_zero_std": sum(r["frac_reward_zero_std"] for r in log) / len(log),
            "first5_zero_std": sum(r["frac_reward_zero_std"] for r in first5) / len(first5),
            "last5_zero_std": sum(r["frac_reward_zero_std"] for r in last5) / len(last5),
            "mean_entropy": sum(r["entropy"] for r in log) / len(log),
        }

    return {
        "dynamic_sampling_counts": {
            "num_generation_steps": len(ds_events),
            "total_groups_generated": total_generated,
            "total_signal_kept": total_kept,
            "total_zero_std_filled": total_filled,
            "total_groups_dropped": total_dropped,
            "mean_rounds_per_step": mean_rounds,
            "mean_signal_rate": mean_signal_rate,
        },
        "abl_online_sampling_wall_s": abl_manifest["train"]["grpo"]["wall_seconds"],
        "grpo_baseline_wall_s": grpo_manifest["train"]["grpo"]["wall_seconds"],
        "abl_online_sampling_log": summarize_log(abl_log),
        "grpo_baseline_log": summarize_log(grpo_log),
    }


if __name__ == "__main__":
    print(json.dumps(analyze_s2(), ensure_ascii=False, indent=2))
