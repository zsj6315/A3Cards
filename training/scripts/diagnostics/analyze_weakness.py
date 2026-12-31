"""Read-only diagnosis of why the trained policy loses to the heuristic baseline.

Does not modify any existing script. Reproduces the training-time split
(``benchmark.split_samples`` + ``apply_action_cap``) so train vs holdout
numbers are directly comparable with ``training/runs/*/summary.json``.

Usage:
    python training/scripts/diagnostics/analyze_weakness.py \
        --checkpoint training/runs/a3-ai-first-20261231-193111/best.pt \
        --data training/data/selfplay.jsonl \
        --out training/scripts/diagnostics/out/weakness.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from training.a3_ai.benchmark import split_samples  # noqa: E402
from training.a3_ai.features import collate  # noqa: E402
from training.a3_ai.losses import masked_log_softmax  # noqa: E402
from training.a3_ai.model import A3PolicyValueNet, ModelConfig, masked_argmax  # noqa: E402
from training.a3_ai.selfplay_data import (  # noqa: E402
    apply_action_cap,
    group_by_phase,
    load_selfplay_jsonl,
)


def load_checkpoint(path: Path, device: torch.device) -> tuple[A3PolicyValueNet, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = A3PolicyValueNet(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"], strict=False)
    model.to(device)
    model.eval()
    return model, checkpoint


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def auc(scores: list[float], labels: list[int]) -> float | None:
    """Rank AUC for binary labels (ties get the average rank)."""
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(np.asarray(scores, dtype=np.float64), kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = np.asarray(scores, dtype=np.float64)[order]
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        average = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = average
        i = j + 1
    label_array = np.asarray(labels, dtype=np.float64)
    sum_pos = ranks[label_array == 1].sum()
    return float((sum_pos - positives * (positives + 1) / 2.0) / (positives * negatives))


@torch.no_grad()
def run_split(
    model: A3PolicyValueNet,
    samples,
    *,
    device: torch.device,
    batch_size: int,
) -> dict:
    """Per-sample policy/value/rank diagnostics for one split."""

    records: list[dict] = []
    value_pred: list[float] = []
    value_true: list[float] = []
    score_pred: list[float] = []
    score_true: list[float] = []
    round_pred: list[float] = []
    round_true: list[float] = []
    step_pred: list[float] = []
    step_true: list[float] = []
    rank_correct = 0
    rank_n = 0

    groups = group_by_phase(samples)
    for phase, group in groups.items():
        for start in range(0, len(group), batch_size):
            chunk = group[start:start + batch_size]
            batch = collate(
                [s.observation for s in chunk],
                policy_targets=[s.policy for s in chunk],
                value_targets=[s.value for s in chunk],
                score_targets=[s.score for s in chunk],
                rank_targets=[s.rank for s in chunk],
                identity_targets=np.stack([s.identity for s in chunk], axis=0),
                round_reward_targets=[s.round_reward for s in chunk],
                step_reward_targets=[s.step_reward for s in chunk],
                device=device,
            )
            output = model(
                batch.global_feats,
                batch.card_feats,
                batch.player_feats,
                batch.action_type,
                batch.action_card_mask,
                batch.action_feats,
                batch.phase,
            )
            log_probs = masked_log_softmax(output.logits, batch.action_mask)
            probs = log_probs.exp()
            teacher = batch.policy_target.argmax(dim=-1)
            pred = masked_argmax(output.logits, batch.action_mask)
            teacher_prob = probs.gather(1, teacher.unsqueeze(1)).squeeze(1)
            entropy = -(probs * log_probs).sum(dim=-1)
            hit = (pred == teacher)
            # Rank of the teacher action inside the model's own ordering.
            masked = output.logits.masked_fill(
                ~batch.action_mask.bool(), torch.finfo(output.logits.dtype).min
            )
            order = masked.argsort(dim=-1, descending=True)
            teacher_rank = (order == teacher.unsqueeze(1)).float().argmax(dim=1)
            top1_prob = probs.max(dim=-1).values

            value_pred.extend(output.value_team.tolist())
            value_true.extend(batch.value_target.tolist())
            score_pred.extend(output.value_score.tolist())
            score_true.extend(batch.score_target.tolist())
            round_pred.extend(output.round_reward.tolist())
            round_true.extend(batch.round_reward_target.tolist())
            step_pred.extend(output.step_reward.tolist())
            step_true.extend(batch.step_reward_target.tolist())
            rank_correct += int(
                (output.rank_logits.argmax(dim=-1) == batch.rank_target).sum().item()
            )
            rank_n += len(chunk)

            for row, sample in enumerate(chunk):
                actions = sample.observation.actions
                t_idx = int(teacher[row].item())
                p_idx = int(pred[row].item())
                t_feat = actions[t_idx].feats
                p_feat = actions[p_idx].feats
                # Who played the current trick? The trick cards carry an owner
                # one-hot (card feature 23..26) and the viewer's relations are
                # in player feature 9 (teammate) / 10 (enemy).
                card_feats = sample.observation.card_feats
                player_feats = sample.observation.player_feats
                trick_rows = np.where(card_feats[:, 19] > 0.5)[0]
                relation = -1
                if len(trick_rows):
                    owners = card_feats[trick_rows, 23:27].argmax(axis=1)
                    owners = owners[owners > 0]
                    if len(owners):
                        last_seat = int(np.bincount(owners).argmax())
                        if player_feats[last_seat, 9] > 0.5:
                            relation = 1
                        elif player_feats[last_seat, 10] > 0.5:
                            relation = 0
                records.append({
                    "phase": phase.name.lower(),
                    "n_actions": len(actions),
                    "hit": bool(hit[row].item()),
                    "teacher_prob": float(teacher_prob[row].item()),
                    "teacher_rank": int(teacher_rank[row].item()),
                    "top1_prob": float(top1_prob[row].item()),
                    "entropy": float(entropy[row].item()),
                    "teacher_type": int(t_feat[15]),          # pass flag
                    "teacher_d4": float(t_feat[24]),           # diamond four used
                    "teacher_control": float(t_feat[21]),     # control cost / 50
                    "teacher_struct": float(t_feat[20]),      # structure delta / 50
                    "teacher_size": float(t_feat[8]),
                    "model_type": int(p_feat[15]),
                    "model_control": float(p_feat[21]),
                    "model_struct": float(p_feat[20]),
                    "model_size": float(p_feat[8]),
                    "first_play": float(sample.observation.global_feats[33]),
                    "last_play_size": float(sample.observation.global_feats[29]),
                    "passes": float(sample.observation.global_feats[32]),
                    "hand_len": float(sample.observation.global_feats[40]),
                    "trick_passes_1": float(sample.observation.global_feats[32]),
                    "last_relation": relation,
                    "trick_size": float(sample.observation.global_feats[29]) * 5.0,
                })

    n = max(1, len(records))
    hits = sum(1 for r in records if r["hit"])
    def topk(k: int) -> float:
        return sum(1 for r in records if r["teacher_rank"] < k) / n
    return {
        "samples": len(records),
        "policy_top1": hits / n,
        "policy_top2": topk(2),
        "policy_top3": topk(3),
        "policy_top5": topk(5),
        "policy_top10": topk(10),
        "mean_teacher_prob": sum(r["teacher_prob"] for r in records) / n,
        "mean_top1_prob": sum(r["top1_prob"] for r in records) / n,
        "mean_entropy": sum(r["entropy"] for r in records) / n,
        "value_mae": float(np.mean(np.abs(np.asarray(value_pred) - np.asarray(value_true)))),
        "value_pearson": pearson(value_pred, value_true),
        "value_auc": auc(value_pred, [1 if v > 0 else 0 for v in value_true]),
        "value_mean_pred": float(np.mean(value_pred)),
        "value_mean_true": float(np.mean(value_true)),
        "score_mae": float(np.mean(np.abs(np.asarray(score_pred) - np.asarray(score_true)))),
        "score_pearson": pearson(score_pred, score_true),
        "round_reward_mae": float(np.mean(np.abs(np.asarray(round_pred) - np.asarray(round_true)))),
        "round_reward_pearson": pearson(round_pred, round_true),
        "step_reward_mae": float(np.mean(np.abs(np.asarray(step_pred) - np.asarray(step_true)))),
        "step_reward_pearson": pearson(step_pred, step_true),
        "rank_acc": rank_correct / max(1, rank_n),
        "records": records,
    }


def breakdown(records: list[dict], key: str, buckets: list[tuple[str, object, object]]) -> list[dict]:
    out = []
    for name, lo, hi in buckets:
        subset = [r for r in records if (r[key] >= lo if lo is not None else True)
                  and (r[key] < hi if hi is not None else True)]
        if not subset:
            continue
        out.append({
            "bucket": name,
            "n": len(subset),
            "top1": sum(1 for r in subset if r["hit"]) / len(subset),
            "teacher_prob": sum(r["teacher_prob"] for r in subset) / len(subset),
            "entropy": sum(r["entropy"] for r in subset) / len(subset),
        })
    return out


def play_breakdown(records: list[dict]) -> dict:
    play = [r for r in records if r["phase"] == "play"]
    result: dict = {"n": len(play)}

    def group(name: str, subset: list[dict]) -> dict:
        if not subset:
            return {"n": 0}
        agree = [r for r in subset if r["hit"]]
        wrong = [r for r in subset if not r["hit"]]
        entry = {
            "n": len(subset),
            "top1": len(agree) / len(subset),
            "top2": sum(1 for r in subset if r["teacher_rank"] < 2) / len(subset),
            "top3": sum(1 for r in subset if r["teacher_rank"] < 3) / len(subset),
            "top5": sum(1 for r in subset if r["teacher_rank"] < 5) / len(subset),
            "teacher_prob": sum(r["teacher_prob"] for r in subset) / len(subset),
            "entropy": sum(r["entropy"] for r in subset) / len(subset),
            "teacher_pass_rate": sum(r["teacher_type"] for r in subset) / len(subset),
            "model_pass_rate": sum(r["model_type"] for r in subset) / len(subset),
        }
        if wrong:
            entry["on_error_teacher_control"] = sum(r["teacher_control"] for r in wrong) / len(wrong)
            entry["on_error_model_control"] = sum(r["model_control"] for r in wrong) / len(wrong)
            entry["on_error_teacher_struct"] = sum(r["teacher_struct"] for r in wrong) / len(wrong)
            entry["on_error_model_struct"] = sum(r["model_struct"] for r in wrong) / len(wrong)
            entry["on_error_teacher_size"] = sum(r["teacher_size"] for r in wrong) / len(wrong)
            entry["on_error_model_size"] = sum(r["model_size"] for r in wrong) / len(wrong)
            entry["on_error_teacher_prob"] = sum(r["teacher_prob"] for r in wrong) / len(wrong)
        return entry

    result["teacher_plays"] = group("teacher_plays", [r for r in play if r["teacher_type"] == 0])
    result["teacher_passes"] = group("teacher_passes", [r for r in play if r["teacher_type"] == 1])
    result["first_play_d4"] = group("first_play_d4", [r for r in play if r["first_play"] == 0.0])
    result["model_pass_when_teacher_plays"] = group(
        "model_pass_when_teacher_plays", [r for r in play if r["teacher_type"] == 0 and r["model_type"] == 1]
    )
    result["model_plays_when_teacher_passes"] = group(
        "model_plays_when_teacher_passes", [r for r in play if r["teacher_type"] == 1 and r["model_type"] == 0]
    )
    result["by_action_count"] = breakdown(play, "n_actions", [
        ("1-5", 1, 6),
        ("6-10", 6, 11),
        ("11-20", 11, 21),
        ("21-50", 21, 51),
        ("51-100", 51, 101),
        ("101+", 101, None),
    ])
    result["by_hand_size"] = breakdown(play, "hand_len", [
        ("<=2", 0.0, 0.2),
        ("3-5", 0.2, 0.45),
        ("6-9", 0.45, 0.75),
        ("10+", 0.75, None),
    ])
    result["by_passes_in_trick"] = breakdown(play, "passes", [
        ("0", 0.0, 0.01),
        ("1", 0.01, 0.26),
        ("2", 0.26, 0.51),
        ("3+", 0.51, None),
    ])
    # The heuristic passes mainly when the last player is a teammate
    # (src/ai/AiPlayer.ts:344-357). Check whether the model can see that.
    result["teacher_passes_teammate_lead"] = group(
        "teacher_passes_teammate_lead",
        [r for r in play if r["teacher_type"] == 1 and r["last_relation"] == 1],
    )
    result["teacher_passes_enemy_lead"] = group(
        "teacher_passes_enemy_lead",
        [r for r in play if r["teacher_type"] == 1 and r["last_relation"] == 0],
    )
    result["teacher_plays_teammate_lead"] = group(
        "teacher_plays_teammate_lead",
        [r for r in play if r["teacher_type"] == 0 and r["last_relation"] == 1],
    )
    result["teacher_plays_enemy_lead"] = group(
        "teacher_plays_enemy_lead",
        [r for r in play if r["teacher_type"] == 0 and r["last_relation"] == 0],
    )
    result["teammate_lead_big_trick"] = group(
        "teammate_lead_big_trick",
        [r for r in play if r["last_relation"] == 1 and r["trick_size"] >= 5],
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="training/data/selfplay.jsonl")
    parser.add_argument("--max-samples", type=int, default=4000)
    parser.add_argument("--holdout-ratio", type=float, default=0.2)
    parser.add_argument("--holdout-max", type=int, default=800)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-actions", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    model, checkpoint = load_checkpoint(Path(args.checkpoint), device)
    print(f"[diag] checkpoint={args.checkpoint} step={checkpoint.get('step')} device={device}")

    samples = load_selfplay_jsonl(args.data, limit=args.max_samples)
    samples, cap_stats = apply_action_cap(samples, args.max_actions)
    print(f"[diag] samples={len(samples)} cap={cap_stats.as_dict()}")

    train, holdout = split_samples(
        samples,
        holdout_ratio=args.holdout_ratio,
        seed=args.seed,
        max_holdout=args.holdout_max,
    )
    print(f"[diag] train={len(train)} holdout={len(holdout)}")

    report: dict = {
        "checkpoint": str(args.checkpoint),
        "step": checkpoint.get("step"),
        "action_cap_stats": cap_stats.as_dict(),
        "splits": {},
    }

    for name, subset in (("train", train), ("holdout", holdout)):
        print(f"[diag] evaluating {name} ({len(subset)} samples)...")
        stats = run_split(model, subset, device=device, batch_size=args.batch_size)
        records = stats.pop("records")
        by_phase: dict = {}
        for phase in sorted({r["phase"] for r in records}):
            phase_records = [r for r in records if r["phase"] == phase]
            by_phase[phase] = {
                "n": len(phase_records),
                "top1": sum(1 for r in phase_records if r["hit"]) / len(phase_records),
                "teacher_prob": sum(r["teacher_prob"] for r in phase_records) / len(phase_records),
                "entropy": sum(r["entropy"] for r in phase_records) / len(phase_records),
            }
        stats["by_phase"] = by_phase
        stats["play_breakdown"] = play_breakdown(records)
        report["splits"][name] = stats
        print(f"[diag] {name}: " + json.dumps(
            {k: v for k, v in stats.items() if k not in ("by_phase", "play_breakdown")},
            ensure_ascii=False,
        ))

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[diag] wrote {out_path}")


if __name__ == "__main__":
    main()
