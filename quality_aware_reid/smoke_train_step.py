"""
Synthetic smoke tests for model/loss training paths.

This does not replace real MARS experiments. It verifies that the core forward,
loss, degradation, and backward paths run before spending hours on full training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from baseline_model import MeanPoolingVideoReID, SemanticAttentionVideoReID
from degradation import degrade_videos
from losses import (
    LabelSmoothingCrossEntropy,
    QualityRankingLoss,
    QualityRegularizationLoss,
    TripletLoss,
)
from model import QualityAwareVideoReID


def build_smoke_model(model_type: str, num_classes: int, seq_len: int,
                      fusion_mode: str, use_quality_bias: bool):
    if model_type == "quality_aware":
        return QualityAwareVideoReID(
            num_classes=num_classes,
            seq_len=seq_len,
            fusion_mode=fusion_mode,
            use_quality_bias=use_quality_bias,
            pretrained=False,
        )
    if model_type == "semantic_attention":
        return SemanticAttentionVideoReID(num_classes=num_classes, pretrained=False)
    if model_type == "mean_pooling":
        return MeanPoolingVideoReID(num_classes=num_classes, pretrained=False)
    raise ValueError(f"Unknown model type: {model_type}")


def save_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def parse_args():
    parser = argparse.ArgumentParser(description="Run a synthetic one-step training smoke test.")
    parser.add_argument("--model-type",
                        choices=["quality_aware", "semantic_attention", "mean_pooling"],
                        default="quality_aware")
    parser.add_argument("--num-classes", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=2)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--fusion-mode", choices=["additive_log", "multiplicative"],
                        default="additive_log")
    parser.add_argument("--disable-quality-bias", action="store_true")
    parser.add_argument("--quality-rank-weight", type=float, default=0.1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    model = build_smoke_model(
        args.model_type,
        args.num_classes,
        args.seq_len,
        args.fusion_mode,
        not args.disable_quality_bias,
    ).to(device)
    model.train()

    videos = torch.randn(
        args.batch_size,
        args.seq_len,
        3,
        args.height,
        args.width,
        device=device,
    )
    labels = torch.arange(args.batch_size, device=device) % args.num_classes

    ce_crit = LabelSmoothingCrossEntropy(smoothing=0.1)
    tri_crit = TripletLoss(margin=0.3)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
        weight_decay=5e-4,
    )

    optimizer.zero_grad()
    report = {
        "model_type": args.model_type,
        "device": str(device),
        "input_shape": list(videos.shape),
        "fusion_mode": args.fusion_mode if args.model_type == "quality_aware" else "",
        "use_quality_bias": (not args.disable_quality_bias) if args.model_type == "quality_aware" else "",
    }

    if args.model_type == "quality_aware":
        logits, embeddings, quality, attention = model(
            videos, return_embedding=True, return_quality=True)
        quality_loss = QualityRegularizationLoss(diversity_weight=0.05)(quality)
        rank_loss = torch.tensor(0.0, device=device)
        if args.quality_rank_weight > 0:
            degraded = degrade_videos(videos, mode="mixed", severity=0.5)
            _, _, degraded_quality, _ = model(
                degraded, return_embedding=True, return_quality=True)
            rank_loss = QualityRankingLoss(margin=0.05)(quality, degraded_quality)
        report.update({
            "quality_shape": list(quality.shape),
            "attention_shape": list(attention.shape),
            "quality_mean": float(quality.detach().mean().cpu()),
            "attention_row_sum_mean": float(attention.detach().sum(dim=1).mean().cpu()),
        })
    else:
        logits, embeddings = model(videos, return_embedding=True)
        quality_loss = torch.tensor(0.0, device=device)
        rank_loss = torch.tensor(0.0, device=device)

    ce_loss = ce_crit(logits, labels)
    tri_loss = tri_crit(embeddings, labels)
    loss = ce_loss + 0.5 * tri_loss + quality_loss + args.quality_rank_weight * rank_loss
    loss.backward()
    optimizer.step()

    report.update({
        "logits_shape": list(logits.shape),
        "embedding_shape": list(embeddings.shape),
        "ce_loss": float(ce_loss.detach().cpu()),
        "triplet_loss": float(tri_loss.detach().cpu()),
        "quality_loss": float(quality_loss.detach().cpu()),
        "rank_loss": float(rank_loss.detach().cpu()),
        "total_loss": float(loss.detach().cpu()),
        "backward_ok": True,
    })

    print("=" * 70)
    print("Synthetic Training Smoke Test")
    print("=" * 70)
    for key, value in report.items():
        print(f"{key}: {value}")

    if args.output_json:
        save_json(args.output_json, report)
        print(f"Saved report: {args.output_json}")


if __name__ == "__main__":
    main()
