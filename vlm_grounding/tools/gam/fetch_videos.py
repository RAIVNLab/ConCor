#!/usr/bin/env python3
"""Get the videos of the GAM datasets from the GAM dataset repositories or from their source datasets.

The GAM dataset repositories hold annotations, frame-sampling plans and a list of every video
(``eval_videos.jsonl`` / ``train_videos.jsonl``: relative path, byte size, sha256, head/tail fingerprint,
the source archive that contains the file and, for the training set, the tar shard of the GAM
repository that stores it).  This script fills ``<data_root>/videos``:

1. it checks which listed videos are already in place (byte size and fingerprint),
2. with ``--repo``, downloads the missing videos that this GAM dataset repository stores itself:
   single files under ``videos/`` (evaluation set) or tar shards under ``video_shards/`` (training set),
3. without ``--repo``, or for videos the repository does not store, downloads the source archives that
   contain them into ``--archives`` (``--no-sources`` skips this step),
4. reads shards and archives and writes every member whose byte size and fingerprint equal a missing
   video to that video's path (members are matched by file name or, for renamed files, by byte size),
5. checks again and reports what is still missing.

    python -m vlm_grounding.tools.gam.fetch_videos --data-root data                       # every video list in data/
    python -m vlm_grounding.tools.gam.fetch_videos --data-root data --scopes omtg_bench coin
    python -m vlm_grounding.tools.gam.fetch_videos --data-root . --lists train_videos.jsonl --folders videos/soccer_gmr
    python -m vlm_grounding.tools.gam.fetch_videos --data-root data --dry-run             # only report what is missing

Nothing is re-encoded: a video written here is byte-identical to the file the released results were
computed on.  Shards and archives are kept in ``--archives`` (default ``<data_root>/_archives``) unless
``--delete-archives`` is given; a file already there with the right size is not downloaded again.
``diiiA22B9S/Soccer-GMR`` is a gated repository: request access on its page, then log in
(``hf auth login``) or set HF_TOKEN.  ``pigz`` makes the .tar.gz archives faster but is optional.

Needs: Python 3.9+, ``huggingface_hub``.
"""
import argparse
import collections
import fnmatch
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

FP = 262144
# Source archives.  ``files`` kinds: zip / tar / tar.gz = every file is one archive; files = plain video
# files; tar-parts / tar.gz-parts = all files together are one split archive.
SOURCES = {
    "omtg_bench": {"repo": "insomnia7/omtg_bench", "pattern": "videos.zip", "kind": "zip"},
    "st_evidence": {
        "repo": "Salesforce/ST-Evidence-Bench",
        "pattern": "st_evidence_gen/videos_6fps.zip",
        "kind": "zip",
    },
    "eg_vqa": {"repo": "lphuang33/EG-VQA", "pattern": "videos.tar", "kind": "tar"},
    "captaincook4d": {"repo": "SabrianLinnn/captain_cook_4d", "pattern": "resolution_360p/*.mp4", "kind": "files"},
    "activitynet": {
        "repo": "friedrichor/ActivityNet_Captions",
        "pattern": "ActivityNet_Videos.tar.part-*",
        "kind": "tar-parts",
    },
    "longvale_test": {"repo": "ttgeng233/LongVALE", "pattern": "raw_videos_test/*.zip", "kind": "zip"},
    "longvale_train": {"repo": "ttgeng233/LongVALE", "pattern": "raw_videos_train/*.zip", "kind": "zip"},
    "qvhighlights": {
        "repo": "yeliudev/VideoMind-Dataset",
        "pattern": "qvhighlights/videos_3fps_480_noaudio.tar.gz.*",
        "kind": "tar.gz-parts",
    },
    "coin": {"repo": "yeliudev/VideoMind-Dataset", "pattern": "coin/videos.tar.gz.*", "kind": "tar.gz-parts"},
    "timelens": {"repo": "TencentARC/TimeLens-100K", "pattern": "video_shards/*/*.tar.gz", "kind": "tar.gz"},
    "omtg56k_sft": {"repo": "insomnia7/omtg56k", "pattern": "sft/videos.tar.gz", "kind": "tar.gz"},
    "omtg56k_rl": {"repo": "insomnia7/omtg56k", "pattern": "rl/videos.tar.gz", "kind": "tar.gz"},
    "soccer_moments": {"repo": "diiiA22B9S/Soccer-GMR", "pattern": "SportsMoments-GMR.tar", "kind": "tar"},
    "soccer_wc2022": {"repo": "diiiA22B9S/Soccer-GMR", "pattern": "WC2022-GMR/*.tar.part*", "kind": "tar-parts"},
    "holoassist": {"repo": "hyf015/holoassist", "pattern": "video_pitch_shifted_part_*", "kind": "tar-parts"},
}
lock = threading.Lock()


def log(*parts):
    with lock:
        print(time.strftime("%H:%M:%S"), *parts, flush=True)


def fingerprint_bytes(data):
    """sha256(first 256 KiB + last 256 KiB + size): the fingerprint recorded for every video."""
    digest = hashlib.sha256()
    digest.update(data[:FP])
    digest.update(data[max(0, len(data) - FP):])
    digest.update(str(len(data)).encode())
    return digest.hexdigest()


def fingerprint_file(path, size):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        digest.update(handle.read(FP))
        handle.seek(max(0, size - FP))
        digest.update(handle.read(FP))
    digest.update(str(size).encode())
    return digest.hexdigest()


def repo_folder(archives, repo):
    return Path(archives) / repo.replace("/", "__")


class Parts(io.RawIOBase):
    """The files of a split archive, read as one stream."""

    def __init__(self, paths):
        self.paths, self.handle = list(paths), None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.handle is None:
                if not self.paths:
                    return 0
                self.handle = open(self.paths.pop(0), "rb")
            count = self.handle.readinto(buffer)
            if count:
                return count
            self.handle.close()
            self.handle = None


def members(kind, paths):
    """Yield (member name, byte size, read()) for every file of one archive (``paths``: its file or parts)."""
    if kind == "files":
        for path in paths:
            yield os.path.basename(path), os.path.getsize(path), lambda p=path: Path(p).read_bytes()
    elif kind == "zip":
        with zipfile.ZipFile(paths[0]) as archive:
            for info in archive.infolist():
                if not info.is_dir():
                    yield info.filename, info.file_size, lambda i=info: archive.read(i)
    else:
        process = None
        if "gz" in kind and shutil.which("pigz"):
            command = "cat " + " ".join("'" + str(p) + "'" for p in paths) + " | pigz -dc"
            process = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, bufsize=1 << 24)
            stream, mode = process.stdout, "r|"
        else:
            stream, mode = io.BufferedReader(Parts(paths), 1 << 24), ("r|gz" if "gz" in kind else "r|")
        with tarfile.open(fileobj=stream, mode=mode) as archive:
            for member in archive:
                if member.isfile():
                    yield member.name, member.size, lambda m=member: archive.extractfile(m).read()
        if process is not None:
            process.wait()


class Needs:
    """The wanted videos and whether each one is in place."""

    def __init__(self, data, rows):
        self.data, self.items = Path(data), {}
        for row in rows:
            self.items[row["video"]] = {"size": row["bytes"], "fp": row["fingerprint"], "source": row.get("source"),
                                       "shard": row.get("shard"), "done": False}
        self.by_name, self.by_size = collections.defaultdict(list), collections.defaultdict(list)
        for video, item in self.items.items():
            self.by_name[os.path.basename(video)].append(video)
            self.by_size[item["size"]].append(video)
        self.written = 0

    def scan(self):
        def one(video):
            item, path = self.items[video], self.data / video
            try:
                item["done"] = (
                    os.stat(path).st_size == item["size"] and fingerprint_file(path, item["size"]) == item["fp"]
                )
            except OSError:
                item["done"] = False
        with ThreadPoolExecutor(32) as pool:
            list(pool.map(one, list(self.items)))

    def missing(self):
        return [video for video, item in self.items.items() if not item["done"]]

    def offer(self, name, size, read):
        """Give one archive member; returns how many missing videos it filled."""
        candidates = [v for v in self.by_name.get(os.path.basename(name), []) if self.items[v]["size"] == size]
        candidates += [v for v in self.by_size.get(size, []) if v not in candidates]
        candidates = [v for v in candidates if not self.items[v]["done"]]
        if not candidates:
            return 0
        data = read()
        if data is None or len(data) != size:
            return 0
        fingerprint, kept = fingerprint_bytes(data), 0
        for video in candidates:
            item = self.items[video]
            if item["fp"] != fingerprint or item["done"]:
                continue
            target = self.data / video
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(str(target) + ".part", "wb") as handle:
                handle.write(data)
            os.replace(str(target) + ".part", target)
            with lock:
                item["done"] = True
                self.written += size
            kept += 1
        return kept

    def summary(self):
        table = collections.defaultdict(lambda: [0, 0, 0])
        for video, item in self.items.items():
            parts = video.split("/")
            key = "/".join(parts[:3]) if parts[1] in ("longvale", "omtg56k", "timelens100k") else "/".join(parts[:2])
            table[key][0] += 1
            table[key][1] += item["done"]
            table[key][2] += item["size"] * (not item["done"])
        return {
            k: f"{d}/{n}" + (f" ({b / 1e9:.1f} GB missing)" if d < n else "") for k, (n, d, b) in sorted(table.items())
        }


@cache
def _repo_sizes(repo):
    from huggingface_hub import HfApi

    return {
        item.path: item.size for item in HfApi().list_repo_tree(repo, repo_type="dataset", recursive=True)
        if getattr(item, "size", None) is not None
    }


def remote_files(job):
    source = SOURCES[job]
    sizes = _repo_sizes(source["repo"])
    return {path: size for path, size in sizes.items() if fnmatch.fnmatchcase(path, source["pattern"])}


def download(job, names, archives, workers):
    """Download files of one source into <archives>/<owner>__<name>/; returns their local paths."""
    from huggingface_hub import hf_hub_download
    source = SOURCES[job]
    folder = repo_folder(archives, source["repo"])
    sizes = remote_files(job)

    def one(name):
        path = folder / name
        if path.is_file() and path.stat().st_size == sizes[name]:
            return str(path)
        for attempt in range(10):
            try:
                local = hf_hub_download(source["repo"], name, repo_type="dataset", local_dir=str(folder))
                assert os.path.getsize(local) == sizes[name], f"{name}: wrong size after download"
                return local
            except Exception as error:  # noqa: BLE001 -- network errors are retried
                if attempt == 9 or "401" in str(error) or "403" in str(error):
                    raise RuntimeError(
                        f"cannot download {source['repo']}/{name}: {type(error).__name__}: {str(error)[:200]}"
                    ) from error
                log(f"  retry {attempt + 1} for {name}: {type(error).__name__}")
                time.sleep(20 * (attempt + 1))

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, names))


def download_hosted(needs, repo, workers):
    """Download the missing videos that the GAM dataset repository itself stores (same path, same size)."""
    from huggingface_hub import HfApi, hf_hub_download
    try:
        hosted = {
            item.path: item.size
            for item in HfApi().list_repo_tree(repo, path_in_repo="videos", repo_type="dataset", recursive=True)
            if getattr(item, "size", None) is not None
        }
    except Exception as error:  # noqa: BLE001
        if "404" not in str(error):  # 404: the repository stores no videos at all
            raise
        hosted = {}
    names = [video for video in needs.missing() if hosted.get(video) == needs.items[video]["size"]]
    if not names:
        return 0
    log(
        f"{len(names)} videos ({sum(needs.items[v]['size'] for v in names) / 1e9:.1f} GB) "
        f"are stored in {repo}: downloading"
    )

    def one(name):
        for attempt in range(10):
            try:
                return hf_hub_download(repo, name, repo_type="dataset", local_dir=str(needs.data))
            except Exception:  # noqa: BLE001 -- network errors and rate limits are retried
                if attempt == 9:
                    raise
                time.sleep(20 * (attempt + 1))

    with ThreadPoolExecutor(max(8, workers)) as pool:
        for done, _ in enumerate(pool.map(one, names), 1):
            if done % 500 == 0 or done == len(names):
                log(f"  {done}/{len(names)} files")
    needs.scan()
    return len(names)


def report_hosted(needs, repo):
    """--dry-run: count the missing videos the GAM repository stores; mark them so the source plan skips them."""
    from huggingface_hub import HfApi
    try:
        tree = {item.path: item.size for item in HfApi().list_repo_tree(repo, repo_type="dataset", recursive=True)
                if getattr(item, "size", None) is not None}
    except Exception as error:  # noqa: BLE001
        log(f"cannot list {repo} ({type(error).__name__})")
        return
    files = [v for v in needs.missing() if tree.get(v) == needs.items[v]["size"]]
    shards = collections.Counter(
        needs.items[v]["shard"] for v in needs.missing() if v not in files and needs.items[v]["shard"] in tree
    )
    for video in needs.missing():
        if video in files or needs.items[video]["shard"] in shards:
            needs.items[video]["done"] = True
    if files:
        log(f"from {repo}: {len(files)} video files ({sum(needs.items[v]['size'] for v in files) / 1e9:.1f} GB)")
    if shards:
        log(
            f"from {repo}: {sum(shards.values())} videos in {len(shards)} shards "
            f"({sum(tree[s] for s in shards) / 1e9:.1f} GB)"
        )


def download_shards(needs, repo, archives, workers, delete):
    """Read the tar shards of the GAM dataset repository that hold missing videos (``shard`` of each video)."""
    wanted = collections.Counter(
        needs.items[video]["shard"] for video in needs.missing() if needs.items[video]["shard"]
    )
    if not wanted:
        return
    SOURCES["hosted"] = {"repo": repo, "pattern": "video_shards/*.tar", "kind": "tar"}
    try:
        files = remote_files("hosted")
    except Exception as error:  # noqa: BLE001
        log(f"cannot list {repo} ({type(error).__name__}); using the source archives")
        return
    units = [shard for shard in wanted if shard in files]
    if not units:
        return
    log(f"{sum(wanted[s] for s in units)} videos are stored in {len(units)} shards of {repo} "
        f"({sum(files[s] for s in units) / 1e9:.1f} GB): downloading")
    failed = []

    def run(shard):
        try:
            process_unit(needs, "hosted", shard, [shard], archives, workers, delete)
        except Exception as error:  # noqa: BLE001
            failed.append(shard)
            log(f"[hosted] {shard} FAILED: {type(error).__name__}: {error}")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, units))
    if failed:
        log(f"failed shards: {failed}")


def process_unit(needs, job, unit, names, archives, workers, delete):
    source = SOURCES[job]
    size = sum(remote_files(job)[name] for name in names)
    log(f"[{job}] {unit}: getting {len(names)} file(s), {size / 1e9:.1f} GB (skipped if already in {archives})")
    paths = download(job, names, archives, workers)
    started, seen, kept = time.time(), 0, 0
    for name, member_size, read in members(source["kind"], paths):
        seen += 1
        kept += needs.offer(name, member_size, read)
    log(f"[{job}] {unit}: {seen} members read, {kept} videos written in {time.time() - started:.0f}s")
    if delete:
        for path in paths:
            os.remove(path)
    return kept


def plan_units(needs, jobs=None):
    """Archives to read for the missing videos: [(job, unit, files)], by the ``source`` of each video."""
    wanted = collections.OrderedDict()
    unknown = 0
    for video in needs.missing():
        source = needs.items[video]["source"]
        if not source:
            unknown += 1
            continue
        if jobs and source["job"] not in jobs:
            continue
        wanted.setdefault((source["job"], source["file"]), 0)
        wanted[(source["job"], source["file"])] += 1
    plan, blocked = [], {}
    for (job, unit), count in wanted.items():
        try:
            files = remote_files(job)
        except Exception as error:  # noqa: BLE001 -- e.g. a gated repository without access
            blocked[SOURCES[job]["repo"]] = f"{type(error).__name__}: {str(error).splitlines()[0][:120]}"
            continue
        names = sorted(files) if SOURCES[job]["kind"].endswith("-parts") else [unit]
        assert all(name in files for name in names) and names, f"{SOURCES[job]['repo']} has no file {unit}"
        plan.append((job, unit, names, count))
    for repo, reason in blocked.items():
        log(f"cannot list {repo} ({reason}); its videos stay missing. Gated repository? Request access and log in.")
    return plan, unknown


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True, help="folder with eval_videos.jsonl and/or train_videos.jsonl")
    parser.add_argument(
        "--lists", nargs="+", help="video lists to use (default: every *_videos.jsonl of the data root)"
    )
    parser.add_argument("--scopes", nargs="+", help="only videos of these evaluation sets (eval list)")
    parser.add_argument(
        "--folders", nargs="+", help="only videos under these folders, e.g. videos/coin videos/omtg56k/sft"
    )
    parser.add_argument(
        "--repo", help="GAM dataset repository to take already stored videos from, e.g. King477/GAM_eval_dataset"
    )
    parser.add_argument("--archives", help="folder for the downloaded archives (default: <data_root>/_archives)")
    parser.add_argument("--delete-archives", action="store_true", help="remove each shard or archive after it was read")
    parser.add_argument("--no-sources", action="store_true", help="do not use the source archives (only --repo)")
    parser.add_argument("--workers", type=int, default=4, help="parallel downloads and parallel archives")
    parser.add_argument(
        "--dry-run", action="store_true", help="report what is missing and which archives would be read"
    )
    args = parser.parse_args()
    data = Path(args.data_root)
    lists = [data / name for name in args.lists] if args.lists else sorted(data.glob("*_videos.jsonl"))
    assert lists, f"no *_videos.jsonl in {data}: download the dataset repository first"
    rows = {}
    for path in lists:
        for line in path.open():
            row = json.loads(line)
            if args.scopes and not set(args.scopes) & set(row.get("scopes", [])):
                continue
            if args.folders and not any(row["video"].startswith(folder.rstrip("/") + "/") for folder in args.folders):
                continue
            rows.setdefault(row["video"], row)
    needs = Needs(data, rows.values())
    needs.scan()
    total = sum(item["size"] for item in needs.items.values())
    absent = needs.missing()
    log(f"{len(needs.items)} videos wanted ({total / 1e9:.1f} GB); in place: {len(needs.items) - len(absent)}; "
        f"missing: {len(absent)} ({sum(needs.items[v]['size'] for v in absent) / 1e9:.1f} GB)")
    archives = Path(args.archives) if args.archives else data / "_archives"
    if absent and args.repo and args.dry_run:
        report_hosted(needs, args.repo)
        absent = needs.missing()
    elif absent and args.repo:
        download_hosted(needs, args.repo, args.workers)
        download_shards(needs, args.repo, archives, args.workers, args.delete_archives)
        needs.scan()
        absent = needs.missing()
    if not absent:
        log("nothing else to download" if args.dry_run else "ALL VIDEOS PRESENT")
        return 0
    if args.no_sources:
        log(f"INCOMPLETE: {len(absent)} videos missing (--no-sources)")
        return 1
    plan, unknown = plan_units(needs)
    if unknown:
        log(f"{unknown} missing videos have no source archive recorded")
    size = sum(remote_files(job)[name] for job, _, names, _ in plan for name in names)
    log(f"archives to read: {len(plan)} ({size / 1e9:.1f} GB to download if not already in --archives)")
    for job, unit, names, count in plan:
        log(
            f"  {SOURCES[job]['repo']}  {unit}  "
            f"({sum(remote_files(job)[n] for n in names) / 1e9:.1f} GB) -> {count} videos"
        )
    if args.dry_run:
        return 0
    failed = []

    def run(item):
        job, unit, names, _ = item
        try:
            process_unit(needs, job, unit, names, archives, args.workers, args.delete_archives)
        except Exception as error:  # noqa: BLE001
            failed.append(unit)
            log(f"[{job}] {unit} FAILED: {type(error).__name__}: {error}")

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run, plan))
    needs.scan()
    absent = needs.missing()
    log("videos in place per folder:", json.dumps(needs.summary()))
    log(
        f"written {needs.written / 1e9:.1f} GB; missing {len(absent)}"
        + (f"; failed archives: {failed}" if failed else "")
    )
    for video in absent[:20]:
        log("  missing", video)
    log("ALL VIDEOS PRESENT" if not absent else "INCOMPLETE")
    return 0 if not absent else 1


if __name__ == "__main__":
    sys.exit(main())
