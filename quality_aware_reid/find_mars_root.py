"""
Find candidate MARS dataset roots on local drives.

A candidate root is a directory containing bbox_train, bbox_test, and info.
Use this when old hard-coded dataset paths no longer exist.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from check_mars_setup import count_pid_folders, metadata_report, save_json


MARS_MARKERS = ["bbox_train", "bbox_test", "info"]


def is_candidate(path: Path):
    try:
        return all((path / marker).exists() for marker in MARS_MARKERS)
    except OSError:
        return False


def candidate_report(path: Path):
    meta = metadata_report(path)
    return {
        "path": str(path),
        "train": count_pid_folders(path / "bbox_train"),
        "test": count_pid_folders(path / "bbox_test"),
        "metadata": meta,
        "ready": meta["ok"],
    }


def iter_dirs(root: Path, max_depth: int):
    root = root.resolve()
    stack = [(root, 0)]
    while stack:
        path, depth = stack.pop()
        yield path
        if depth >= max_depth:
            continue
        try:
            children = [p for p in path.iterdir() if p.is_dir()]
        except Exception:
            continue
        stack.extend((child, depth + 1) for child in children)


def find_candidates(search_roots: list[Path], max_depth: int):
    seen = set()
    candidates = []
    for root in search_roots:
        if not root.exists():
            continue
        for path in iter_dirs(root, max_depth):
            key = str(path).lower()
            if key in seen:
                continue
            seen.add(key)
            if is_candidate(path):
                candidates.append(candidate_report(path))
    return candidates


def default_search_roots():
    roots = []
    for drive in ["C:", "D:", "E:", "F:", "G:"]:
        path = Path(drive + "\\")
        if path.exists():
            roots.append(path)
    return roots


def parse_args():
    parser = argparse.ArgumentParser(description="Find candidate MARS dataset roots.")
    parser.add_argument("--search-root", type=Path, action="append",
                        help="Directory to search. Can be provided multiple times.")
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    roots = args.search_root if args.search_root else default_search_roots()
    candidates = find_candidates(roots, args.max_depth)

    print("=" * 70)
    print("MARS Root Finder")
    print("=" * 70)
    print("Search roots:")
    for root in roots:
        print(f"  {root}")
    print(f"Candidates found: {len(candidates)}")
    for idx, item in enumerate(candidates, start=1):
        train = item["train"]
        test = item["test"]
        meta = item["metadata"]
        print(f"\n[{idx}] {item['path']}")
        print(f"  ready={item['ready']}")
        print(f"  train folders/images={train['pid_folders']}/{train['image_files']}")
        print(f"  test folders/images={test['pid_folders']}/{test['image_files']}")
        if meta["ok"]:
            print(f"  tracklets={meta['test_tracklets']} query={meta['query_indices']}")
        else:
            print(f"  metadata error={meta['error']}")

    if args.output_json:
        save_json(args.output_json, {
            "search_roots": [str(root) for root in roots],
            "max_depth": args.max_depth,
            "candidates": candidates,
        })
        print(f"\nSaved report: {args.output_json}")

    if not candidates:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
