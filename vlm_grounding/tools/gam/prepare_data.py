#!/usr/bin/env python3
"""Check the downloaded videos and build the local manifest: one decode plan per video object.

CPU only, read-only on the data folder.  ``<data_root>/objects/<scope>.jsonl`` records, for every
video object, the video file (relative to the data root), its byte size, a head/tail fingerprint
and the frame-sampling plan the released model was trained and evaluated with.  For every object
of the requested scopes this script resolves the local file and then either

* ``exact``      -- the file has the recorded byte size (and, unless --no-fingerprint, the recorded
                    fingerprint): the recorded plan is used as is (same frame indices, same
                    resized geometry), or
* ``replanned``  -- the file is a different encode of the video: it is probed with decord and the
                    plan is derived again with the same rules (uniform indices over the frame
                    window, smart_resize of the local geometry, the recorded number of time steps), or
* missing/broken -- listed in the report and left out of the manifest.

Annotations whose object is left out are dropped from the emitted subset annotation file, so
the loader never meets an unreadable video.  A scope without any usable video (for example an
evaluation set that was not downloaded) gets no manifest and is skipped by the launchers.

    python -m vlm_grounding.tools.gam.prepare_data --name eval                       # the nine evaluation sets
    python -m vlm_grounding.tools.gam.prepare_data --name train --scopes train       # the training set
    python -m vlm_grounding.tools.gam.prepare_data --name short --scopes train --train-range 0 256
    python -m vlm_grounding.tools.gam.prepare_data --name omtg --scopes train --sources omtg_sft omtg_rl

Outputs under <output_root>/manifests/<name>/:
  <scope>.objects.jsonl   decode plans with absolute local paths (read by data/gam/online_video.py)
  <scope>.annotations.jsonl + <scope>.mapping.{npz,json}   only when filtering queries or objects
                          are dropped (otherwise the files of the data folder are used as they are)
  report*.json            counts, sizes, every dropped object with its reason
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from vlm_grounding.data.gam.manifest import DEFAULT_PATHS, load_paths, manifest_dir, sha
from vlm_grounding.data.gam.sampling import REFERENCE
from vlm_grounding.evaluation.gam import EVAL_SCOPES

FINGERPRINT_SCHEME = "sha256(head262144+tail262144+size)"


def source_fingerprint(path, size):
    """sha256(head 256 KiB + tail 256 KiB + size): the scheme recorded in objects/<scope>.jsonl."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        digest.update(handle.read(262144))
        handle.seek(max(0, size - 262144))
        digest.update(handle.read(262144))
    digest.update(str(size).encode())
    return digest.hexdigest()


def exact_record(oid, plan, path):
    return {
        "object_id": oid, "path": path, "source": plan["source"],
        "source_kind": plan["source_kind"], "T": int(plan["cached_T"]),
        "resized_height": int(plan["resized_height"]), "resized_width": int(plan["resized_width"]),
        "native_height": int(plan["native_height"]), "native_width": int(plan["native_width"]),
        "native_total_frames": int(plan["native_total_frames"]),
        "native_fps": float(plan["native_fps"]), "frame_fps": float(plan.get("frame_fps") or 0.0),
        "frame_start": int(plan["source_frame_start"]),
        "frame_end_exclusive": int(plan["source_frame_end_exclusive"]),
        "indices_sha256": plan.get("global_indices_sha256"), "mode": "exact",
        "original_S": int(plan["S"]),
    }


def verify_decodable(record):
    """Apply the collator's own checks to an ``exact`` video now, at build time: frame count,
    frame rate, geometry, and that the first and last frame of the window decode."""
    from decord import VideoReader, cpu

    reader = VideoReader(record["path"], ctx=cpu(0), num_threads=1)
    total = len(reader)
    if total != record["native_total_frames"]:
        raise RuntimeError(f"decord reads {total} frames, the plan recorded {record['native_total_frames']}")
    fps = float(reader.get_avg_fps())
    if record["native_fps"] > 0 and abs(fps - record["native_fps"]) > 1e-3:
        raise RuntimeError(f"decord reads {fps} fps, the plan recorded {record['native_fps']}")
    first = min(total - 1, max(0, record["frame_start"]))
    last = min(total, max(first + 1, record["frame_end_exclusive"])) - 1
    for index in sorted({first, last}):
        shape = tuple(reader[index].asnumpy().shape)
        if shape != (record["native_height"], record["native_width"], 3):
            raise RuntimeError(f"frame {index} decodes as {shape}, the plan recorded "
                               f"{(record['native_height'], record['native_width'], 3)}")
    del reader


def replanned_record(oid, plan, path, duration_tolerance):
    """Derive the plan again for a different encode of the video, with the recorded rules."""
    from decord import VideoReader, cpu

    reader = VideoReader(path, ctx=cpu(0), num_threads=1)
    total = len(reader)
    fps = float(reader.get_avg_fps())
    if total < 1 or not math.isfinite(fps) or fps <= 0:
        raise RuntimeError(f"invalid video metadata: frames={total} fps={fps}")
    height, width = (int(v) for v in reader[0].asnumpy().shape[:2])
    reader[total - 1]  # the last frame must decode: truncated files fail here, not in training
    del reader
    steps = int(plan["cached_T"])
    original_seconds = plan["native_total_frames"] / plan["native_fps"] if plan["native_fps"] > 0 else None
    local_seconds = total / fps
    if plan.get("clip_start") is not None and plan.get("clip_end") is not None:
        start = min(total - 1, max(0, int(math.floor(float(plan["clip_start"]) * fps))))
        end = min(total, max(start + 1, int(math.ceil(float(plan["clip_end"]) * fps))))
    else:
        start, end = 0, total
        if original_seconds is not None and abs(local_seconds - original_seconds) > max(
                duration_tolerance, 0.02 * original_seconds):
            raise RuntimeError(
                f"duration differs from the original media: local {local_seconds:.2f}s vs "
                f"recorded {original_seconds:.2f}s")
    resized_h, resized_w, _ = REFERENCE.smart_resize_hw(steps * 2, height, width)
    return {
        "object_id": oid, "path": path, "source": plan["source"], "source_kind": "video",
        "T": steps, "resized_height": resized_h, "resized_width": resized_w,
        "native_height": height, "native_width": width, "native_total_frames": total,
        "native_fps": fps, "frame_fps": 0.0, "frame_start": start, "frame_end_exclusive": end,
        "indices_sha256": None, "mode": "replanned", "original_S": int(plan["S"]),
        "original_native": [int(plan["native_height"]), int(plan["native_width"]),
                            int(plan["native_total_frames"]), float(plan["native_fps"])],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", default=DEFAULT_PATHS)
    parser.add_argument("--name", required=True, help="manifest name, e.g. eval or train")
    parser.add_argument("--scopes", nargs="+", default=EVAL_SCOPES,
                        help="train and/or evaluation sets (default: the nine evaluation sets)")
    parser.add_argument("--sources", nargs="+", help="keep only these annotation sources (e.g. omtg_sft omtg_rl)")
    parser.add_argument("--output", help="default: <output_root>/manifests/<name>")
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--no-fingerprint", action="store_true", help="byte size only for exact matches")
    parser.add_argument("--duration-tolerance", type=float, default=1.0)
    parser.add_argument("--limit-objects", type=int, help="debug: only the first N objects per scope")
    parser.add_argument(
        "--train-ids", type=Path, help="exact training sample IDs, one per line, in release order on output"
    )
    parser.add_argument("--train-range", type=int, nargs=2, metavar=("START", "STOP"),
                        help="benchmark a half-open range of train queries sorted by (T, object ID)")
    parser.add_argument("--verify-decode", action="store_true",
                        help="open every exact video with decord and apply the collator's checks (slower)")
    parser.add_argument("--verify-skip-sources", nargs="*", default=[],
                        help="sources that --verify-decode skips")
    args = parser.parse_args()
    if args.train_range is not None and (args.scopes != ["train"] or args.sources or args.limit_objects):
        parser.error("--train-range is for the unfiltered train scope only")

    if args.train_ids and (args.scopes != ["train"] or args.sources or args.limit_objects or args.train_range):
        parser.error("--train-ids is for the unfiltered train scope only")
    paths = load_paths(args.paths)
    data = Path(paths["data_root"])
    output = Path(args.output) if args.output else manifest_dir(paths, args.name)
    output.mkdir(parents=True, exist_ok=True)

    scope_rows = {}
    plans = {}
    for scope in args.scopes:
        for name in (f"annotations/{scope}.jsonl", f"mappings/{scope}.npz", f"objects/{scope}.jsonl"):
            assert (data / name).is_file(), (
                f"{data / name} not found: download the dataset (python -m vlm_grounding.tools.gam.download)"
            )
        annotations = [json.loads(line) for line in (data / "annotations" / f"{scope}.jsonl").open() if line.strip()]
        with np.load(data / "mappings" / f"{scope}.npz", allow_pickle=False) as blob:
            mapping = {key: blob[key] for key in blob.files}
        row_of = {sid.decode(): i for i, sid in enumerate(mapping["sample_id"].tolist())}
        keep = [a for a in annotations if not args.sources or a.get("source") in args.sources]
        if args.train_ids:
            from vlm_grounding.tools.gam.training_subset import select_training_ids
            keep = select_training_ids(annotations, args.train_ids)
        if args.train_range is not None:
            from vlm_grounding.tools.gam.training_subset import training_rows
            start, stop = args.train_range
            rows = training_rows(mapping, start, stop)
            selected = {sid.decode() for sid in mapping["sample_id"][rows]}
            keep = [a for a in keep if str(a["sample_id"]) in selected]
            if len(keep) != stop - start:
                raise ValueError("Incomplete annotation coverage in the selected training range")
        objects = [mapping["object_id"][row_of[str(a["sample_id"])]].decode() for a in keep]
        if args.limit_objects:
            allowed = set(list(dict.fromkeys(objects))[:args.limit_objects])
            keep, objects = map(list, zip(*[(a, o) for a, o in zip(keep, objects) if o in allowed]))
        scope_rows[scope] = (annotations, mapping, row_of, keep, objects)
        wanted = set(objects)
        with (data / "objects" / f"{scope}.jsonl").open() as handle:
            for line in handle:
                row = json.loads(line)
                if row["object_id"] in wanted:
                    plans[row["object_id"]] = row["plan"]
        assert wanted <= set(plans), f"objects/{scope}.jsonl does not cover every mapped object"
    needed = set(plans)

    def resolve(oid):
        plan = plans[oid]
        path = str(data / plan["video"])
        try:
            if plan["source_kind"] == "frames":
                if not os.path.isdir(path):
                    return oid, None, "missing"
                return oid, exact_record(oid, plan, path), None
            try:
                size = os.stat(path).st_size
            except OSError:
                return oid, None, "missing"
            if size == plan.get("raw_size_bytes"):
                recorded = plan.get("raw_content_fingerprint")
                scheme_ok = plan.get("raw_fingerprint_scheme") == FINGERPRINT_SCHEME
                if args.no_fingerprint or not recorded or not scheme_ok or source_fingerprint(path, size) == recorded:
                    record = exact_record(oid, plan, path)
                    if args.verify_decode and plan["source"] not in args.verify_skip_sources:
                        verify_decodable(record)
                    return oid, record, None
            return oid, replanned_record(oid, plan, path, args.duration_tolerance), None
        except Exception as error:  # noqa: BLE001 -- every failure is reported, none is fatal
            return oid, None, f"{type(error).__name__}: {error}"

    started = time.time()
    records, dropped = {}, {}
    with ThreadPoolExecutor(args.threads) as pool:
        for done, (oid, record, reason) in enumerate(pool.map(resolve, sorted(needed)), 1):
            if record is None:
                dropped[oid] = reason
            else:
                records[oid] = record
            if done % 5000 == 0:
                print(f"  {done}/{len(needed)} objects checked ({time.time() - started:.0f}s)", flush=True)

    report = {"name": args.name, "data_root": str(data), "scopes": {}, "sources_filter": args.sources,
              "fingerprint_checked": not args.no_fingerprint, "elapsed_seconds": None}
    for scope, (annotations, mapping, row_of, keep, objects) in scope_rows.items():
        usable = [(a, o) for a, o in zip(keep, objects) if o in records]
        if args.train_ids and len(usable) != len(keep):
            raise ValueError(f"Missing videos for {len(keep) - len(usable)} requested training samples")
        if args.train_range is not None:
            report["train_range"] = args.train_range
            if len(usable) != len(keep):
                raise ValueError(f"Only {len(usable)}/{len(keep)} benchmark queries have usable videos")
        used_objects = sorted({o for _, o in usable})
        if not usable:
            # e.g. an evaluation set whose videos were not downloaded: no manifest, so the launchers skip it
            for stale in (
                f"{scope}.objects.jsonl",
                f"{scope}.annotations.jsonl",
                f"{scope}.mapping.npz",
                f"{scope}.mapping.json",
            ):
                (output / stale).unlink(missing_ok=True)
            report["scopes"][scope] = {
                "queries_packaged": len(annotations),
                "queries_selected": len(keep),
                "queries_usable": 0,
                "objects_selected": len(set(objects)),
                "objects_usable": 0,
                "skipped": True,
            }
            print(f"  {scope}: no usable video under {data / 'videos'}; left out of the manifest", flush=True)
            continue
        with (output / f"{scope}.objects.jsonl").open("w") as handle:
            for oid in used_objects:
                handle.write(json.dumps(records[oid], ensure_ascii=False) + "\n")
        subset = len(usable) != len(annotations)
        for stale in (f"{scope}.annotations.jsonl", f"{scope}.mapping.npz", f"{scope}.mapping.json"):
            (output / stale).unlink(missing_ok=True)  # left by an earlier build of this manifest name
        if subset:
            ann_path = output / f"{scope}.annotations.jsonl"
            with ann_path.open("w") as handle:
                for a, _ in usable:
                    handle.write(json.dumps(a, ensure_ascii=False) + "\n")
            rows = np.array([row_of[str(a["sample_id"])] for a, _ in usable], dtype=np.int64)
            values = {key: (mapping[key] if key == "shards" else mapping[key][rows]) for key in mapping}
            np.savez_compressed(output / f"{scope}.mapping.npz", **values)
            side = json.loads((data / "mappings" / f"{scope}.json").read_text())
            side.update(annotation_path=str(ann_path.resolve()), annotation_sha256=sha(ann_path),
                        num_records=len(usable), num_distinct_objects=len(used_objects),
                        derived_from=str(data / "mappings" / scope), sources_filter=args.sources)
            (output / f"{scope}.mapping.json").write_text(json.dumps(side, indent=2) + "\n")
        by_source = collections.Counter(a.get("source", scope) for a, _ in usable)
        modes = collections.Counter(records[o]["mode"] for o in used_objects)
        tokens = [records[o]["T"] * (records[o]["resized_height"] // 32) * (records[o]["resized_width"] // 32)
                  for o in used_objects]
        lost = collections.Counter(a.get("source", scope) for a, o in zip(keep, objects) if o not in records)
        report["scopes"][scope] = {
            "queries_packaged": len(annotations), "queries_selected": len(keep), "queries_usable": len(usable),
            "objects_selected": len(set(objects)), "objects_usable": len(used_objects),
            "objects_dropped": len(set(objects)) - len(used_objects), "modes": dict(modes),
            "queries_by_source": dict(by_source), "queries_dropped_by_source": dict(lost),
            "subset_files_written": subset,
            "visual_tokens_max": max(tokens) if tokens else 0,
            "visual_tokens_sum_objects": int(sum(tokens)),
            "raw_video_bytes": int(sum(plans[o].get("raw_size_bytes") or 0 for o in used_objects)),
        }
    report["dropped_objects"] = {oid: {"reason": reason, "video": plans[oid]["video"],
                                       "source": plans[oid]["source"]} for oid, reason in sorted(dropped.items())}
    report["dropped_reasons"] = dict(collections.Counter(r.split(":")[0] for r in dropped.values()))
    report["elapsed_seconds"] = time.time() - started
    report_name = "report.json" if args.scopes == ["train"] else "report." + "+".join(args.scopes) + ".json"
    (output / report_name).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "dropped_objects"}, indent=2, ensure_ascii=False))
    print(f"manifest: {output}")


if __name__ == "__main__":
    main()
