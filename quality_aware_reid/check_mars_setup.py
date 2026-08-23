"""
Preflight checker for MARS video ReID experiments.

This script verifies the dataset layout, official metadata files, basic
tracklet statistics, and optional checkpoint compatibility before long-running
training/evaluation jobs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from scipy.io import loadmat

from eval_mars_official import build_model, load_checkpoint


REQUIRED_LAYOUT = [
    "bbox_train",
    "bbox_test",
    "info/test_name.txt",
    "info/tracks_test_info.mat",
    "info/query_IDX.mat",
]


def exists_report(path: Path):
    return {
        "path": str(path),
        "exists": path.exists(),
        "is_dir": path.is_dir(),
        "is_file": path.is_file(),
    }


def count_pid_folders(path: Path):
    if not path.is_dir():
        return {"pid_folders": 0, "image_files": 0}
    pid_dirs = [p for p in path.iterdir() if p.is_dir()]
    image_count = 0
    for pid_dir in pid_dirs:
        image_count += sum(1 for _ in pid_dir.glob("*.jpg"))
    return {"pid_folders": len(pid_dirs), "image_files": image_count}


def load_names(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def metadata_report(data_root: Path):
    info_dir = data_root / "info"
    report = {
        "ok": False,
        "test_names": 0,
        "test_tracklets": 0,
        "query_indices": 0,
        "unique_test_pids": 0,
        "unique_test_camids": 0,
        "error": "",
    }
    try:
        names = load_names(info_dir / "test_name.txt")
        tracks_mat = loadmat(info_dir / "tracks_test_info.mat")
        query_mat = loadmat(info_dir / "query_IDX.mat")

        if "track_test_info" in tracks_mat:
            tracks = tracks_mat["track_test_info"]
        elif "tracks_test_info" in tracks_mat:
            tracks = tracks_mat["tracks_test_info"]
        else:
            keys = ", ".join(k for k in tracks_mat.keys() if not k.startswith("__"))
            raise KeyError(f"Missing track_test_info/tracks_test_info. Keys: {keys}")

        if "query_IDX" not in query_mat:
            keys = ", ".join(k for k in query_mat.keys() if not k.startswith("__"))
            raise KeyError(f"Missing query_IDX. Keys: {keys}")

        report.update({
            "ok": True,
            "test_names": len(names),
            "test_tracklets": int(tracks.shape[0]),
            "query_indices": int(query_mat["query_IDX"].size),
            "unique_test_pids": int(len(set(int(x) for x in tracks[:, 2]))),
            "unique_test_camids": int(len(set(int(x) for x in tracks[:, 3]))),
        })
    except Exception as exc:
        report["error"] = str(exc)
    return report


def checkpoint_report(checkpoint: Path | None, model_type: str, num_classes: int,
                      seq_len: int, fusion_mode: str, use_quality_bias: bool,
                      pretrained: bool):
    if checkpoint is None:
        return {"checked": False, "ok": False, "error": "No checkpoint provided."}

    report = {
        "checked": True,
        "path": str(checkpoint),
        "exists": checkpoint.exists(),
        "ok": False,
        "error": "",
    }
    if not checkpoint.exists():
        report["error"] = "Checkpoint file does not exist."
        return report

    try:
        model = build_model(
            model_type,
            num_classes,
            seq_len,
            fusion_mode,
            use_quality_bias,
            pretrained,
        )
        load_checkpoint(model, checkpoint, torch.device("cpu"))
        report["ok"] = True
    except Exception as exc:
        report["error"] = str(exc)
    return report


def save_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def parse_args():
    parser = argparse.ArgumentParser(description="Check MARS dataset and checkpoint readiness.")
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Path to MARS root containing bbox_train, bbox_test, and info.")
    parser.add_argument("--checkpoint", type=Path,
                        help="Optional checkpoint to verify against the selected model type.")
    parser.add_argument("--model-type",
                        choices=["quality_aware", "semantic_attention", "mean_pooling"],
                        default="quality_aware")
    parser.add_argument("--num-classes", type=int, default=625)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--fusion-mode", choices=["additive_log", "multiplicative"],
                        default="additive_log")
    parser.add_argument("--disable-quality-bias", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Instantiate ResNet50 without ImageNet weights before loading checkpoint.")
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    layout = {
        item: exists_report(args.data_root / item)
        for item in REQUIRED_LAYOUT
    }
    train_stats = count_pid_folders(args.data_root / "bbox_train")
    test_stats = count_pid_folders(args.data_root / "bbox_test")
    meta = metadata_report(args.data_root)
    ckpt = checkpoint_report(
        args.checkpoint,
        args.model_type,
        args.num_classes,
        args.seq_len,
        args.fusion_mode,
        not args.disable_quality_bias,
        not args.no_pretrained,
    )

    missing = [item for item, row in layout.items() if not row["exists"]]
    ok = not missing and meta["ok"] and (not ckpt["checked"] or ckpt["ok"])
    report = {
        "ok": ok,
        "data_root": str(args.data_root),
        "missing_required_items": missing,
        "layout": layout,
        "train": train_stats,
        "test": test_stats,
        "metadata": meta,
        "checkpoint": ckpt,
    }

    print("=" * 70)
    print("MARS Experiment Preflight")
    print("=" * 70)
    print(f"Data root: {args.data_root}")
    print(f"Required layout: {'OK' if not missing else 'MISSING'}")
    if missing:
        for item in missing:
            print(f"  missing: {item}")
    print(f"Train PID folders/images: {train_stats['pid_folders']} / {train_stats['image_files']}")
    print(f"Test PID folders/images : {test_stats['pid_folders']} / {test_stats['image_files']}")
    print(f"Metadata: {'OK' if meta['ok'] else 'FAILED'}")
    if meta["ok"]:
        print(f"  test tracklets={meta['test_tracklets']} query={meta['query_indices']}")
        print(f"  test pids={meta['unique_test_pids']} camids={meta['unique_test_camids']}")
    else:
        print(f"  error: {meta['error']}")
    if ckpt["checked"]:
        print(f"Checkpoint: {'OK' if ckpt['ok'] else 'FAILED'}")
        if not ckpt["ok"]:
            print(f"  error: {ckpt['error']}")
    print(f"Overall: {'READY' if ok else 'NOT READY'}")

    if args.output_json:
        save_json(args.output_json, report)
        print(f"Saved report: {args.output_json}")

    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
