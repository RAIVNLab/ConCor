#!/usr/bin/env python3
# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
r"""Extract the video frames that the released annotation files list.

The annotation files hold no media. For the sources below, a video row names its frames in
`frame_names_json`: frame `i` of the row is the file `<media folder>/<video_key>/<name>.jpg`,
and a name is the 0-based index of the frame in the decoded video. For one source this script
reads the rows of the requested splits, takes the union of the listed frames of every video,
finds the downloaded video, decodes it once in presentation order and writes the listed frames
with the settings of the frames used in the paper.

    python tools/extract_frames.py --source sav --annotations /data/ConCor-2-Data \
        --videos /data/SA-V/sav_train --output /data/SA-V/frames_2fps --workers 16

`--annotations` is the folder of the released annotation files (`train/<file>.parquet`,
`validation/<file>.parquet`). `--videos` is the folder of the downloaded videos; it is searched
recursively and a video is found by its file name, in whatever sub-folder it is. `--output` is
the media folder to create, the one that the data-paths file names for the source.

    source        annotation file  file under --videos                     frames written
    ------------  ---------------  --------------------------------------  ---------------------------
    vidstg        vidstg_cap       VidOR video <video_id>.mp4              Pillow JPEG, quality 95
    sav           sav              SA-V video <video_id>.mp4               OpenCV JPEG, quality 90,
                                                                           long side at most 1280
    rdcap         rdcap            SA-V video <video_id>.mp4               Pillow JPEG, quality 95
    coin          coin             COIN video <video_id>.<ext>             Pillow JPEG, quality 95
    eventlens     eventlens        ET-Instruct-164K video <video_id>.mp4   Pillow JPEG, quality 90
    qvhighlights  qvhighlights     QVHighlights clip <video_id>.mp4        Pillow JPEG, quality 90
    egvqa         egvqa            EG-VQA video <video_id>.<ext>           Pillow JPEG, quality 90
    longvale      longvale         LongVALE video <YouTube id>.mp4         Pillow JPEG, quality 90
    vicas         vicas            ViCaS video <video_id>_<title>.mp4      ffmpeg JPEG, 30 fps, -q:v 1
    ytvis         ytvis            YouTube-VIS 2021 images                 one H.264 video per row
                                   train/JPEGImages/<video>/<name>.jpg

Video files. `<video_id>` is the column of the rows: the VidOR id (`vidstg`), the SA-V id such
as `sav_000001` (`sav`, `rdcap`), the YouTube id (`coin`, `egvqa`), or
`<YouTube id>_<start>_<end>` (`qvhighlights`). LongVALE names its files by the YouTube id, which
the rows prefix with `longvale_train__`. A ViCaS file name starts with the six-digit video id,
followed by an underscore and the title. `sav` and `rdcap` read the same SA-V training videos
but write different frames: give them different output folders.

Frames. All sources but `vicas` and `ytvis` are decoded with PyAV: frame `n` is the `n`-th frame
that the first video stream yields, at its coded size and without rotation. `vicas` runs
`ffmpeg -i <video> -r 30 -q:v 1 -start_number 0 %05d.jpg` and keeps the listed frames. With the
library versions that wrote the frames of the paper (PyAV 15, Pillow 11, OpenCV 4.13,
ffmpeg 7.1) the files are identical to them, byte for byte; other versions can differ in a few
pixel values. One exception: the paper's frames of 1,068 `eventlens` videos are JPEG files of
an earlier export of the same decoded frames, and the files written here differ from those by
about 1 of 255 per pixel. The frame names index the video files that the annotations were made
from: another encoding of a video (another frame rate, another cut) holds other frames at these
positions.

`ytvis` is different. Its training rows read `train/videos/<video>.mp4`, a video file that holds
the annotated frames of the row in order, while YouTube-VIS distributes images. `--videos` is
then the folder of the YouTube-VIS 2021 release, and the images
`train/JPEGImages/<video>/<name>.jpg` of the names that a row lists are encoded into
`<output>/train/videos/<video>.mp4`, one video frame per image (ffmpeg, libopenh264, 4 Mbit/s,
limited range). The encoder settings of the paper's video files are not recorded; these come
close to them, and the decoded frames differ by about 3 of 255 per pixel. The validation rows of
`ytvis` read the released images directly.

Not covered: `videoloom` ships its frames as images inside its annotation release, so there is
no video to decode; `omtg` reads its video files directly; the other video sources distribute
frames.

A video whose listed frames all exist is skipped, so an interrupted run can be repeated;
`--overwrite` writes them again. Files are written under a temporary name and renamed. Videos
that are not found, that match several files, that end before a listed frame or that cannot be
read are listed at the end, and the exit code is then 1.

Requirements: `pyarrow`; `av` and `pillow` for the decoded sources, `opencv-python` in addition
for `sav`; the `ffmpeg` program for `vicas` and `ytvis` (with the libopenh264 encoder for
`ytvis`).
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import av

# Allocator hints that must be set before NumPy and Arrow are imported (they are imported where
# they are used): on hosts that compact transparent huge pages on demand, large array and table
# allocations can otherwise stall for seconds. They do not change any value.
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

SPLITS = ("train", "validation")
ROW_COLUMNS = ("video_key", "video_id", "frame_names_json")
VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".webm", ".mov", ".avi", ".flv", ".m4v"})
PROGRESS_INTERVAL_SECONDS = 30.0

# ffmpeg arguments. ViCaS: every frame at 30 fps, numbered from 00000. YouTube-VIS: the images of
# a row, six per second, as H.264 at 4 Mbit/s in limited range.
VICAS_FRAMES = ("-r", "30", "-q:v", "1", "-start_number", "0", "%05d.jpg")
YTVIS_IMAGES = ("-framerate", "6", "-i", "%05d.jpg")
YTVIS_VIDEO = ("-vf", "scale=out_range=tv", "-c:v", "libopenh264", "-b:v", "4M", "-pix_fmt", "yuv420p")

# Kinds of videos that could not be completed, with the heading of their list in the final report.
PROBLEMS = {
    "missing": "videos not found under --videos",
    "ambiguous": "videos found more than once under --videos",
    "short": "videos without some of the listed frames",
    "failed": "videos that failed",
}


class Problem(Exception):
    """A video that could not be completed: `kind` is a key of `PROBLEMS`, `files` the number written before it."""

    def __init__(self, kind: str, detail: str, files: int = 0) -> None:
        super().__init__(detail)
        self.kind = kind
        self.files = files


@dataclass(frozen=True)
class Video:
    """The listed frames of one video."""

    key: str  # `video_key`: folder (or file) of the video under the media folder
    video_id: str  # `video_id`: names the downloaded video
    frame_names: tuple[str, ...]  # without extension, in the order in which the rows list them


@dataclass(frozen=True)
class Job:
    """The work on one video, as it is sent to a worker process."""

    source: str  # key of `SOURCES`
    video: Video
    video_files: tuple[str, ...]  # the files under --videos that carry the id of the video
    videos_root: str
    output_root: str
    overwrite: bool


@dataclass(frozen=True)
class Result:
    """What a worker did with one video."""

    video_key: str
    status: str  # "written", "complete" (nothing to do) or a key of `PROBLEMS`
    files: int = 0  # files written
    detail: str = ""


def plural(number: int, noun: str) -> str:
    """`1 file`, `3 files`."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


# ── JPEG encoders ────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PillowJpeg:
    """Pillow JPEG of the RGB frame: `frame.to_image().save(file, format="JPEG", quality=quality)`."""

    quality: int

    def encode(self, frame: av.VideoFrame) -> bytes:
        buffer = io.BytesIO()
        frame.to_image().save(buffer, format="JPEG", quality=self.quality)
        return buffer.getvalue()


@dataclass(frozen=True)
class OpenCVJpeg:
    """OpenCV JPEG of the BGR frame, reduced with INTER_AREA when its long side exceeds `max_long_side`."""

    quality: int
    max_long_side: int

    def encode(self, frame: av.VideoFrame) -> bytes:
        import cv2

        image = frame.to_ndarray(format="bgr24")
        height, width = image.shape[:2]
        scale = min(1.0, self.max_long_side / max(height, width))
        if scale < 1:
            image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        encoded, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not encoded:
            raise RuntimeError("OpenCV could not encode the frame")
        return data.tobytes()


# ── helpers of the per-video functions ───────────────────────────────────────────────────


def write_file(path: Path, data: bytes) -> None:
    """Write under a temporary name, then rename: an interrupted run leaves no partial file."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def frames_to_write(job: Job) -> dict[str, Path]:
    """The file of every listed frame that has to be written: all with --overwrite, else those that are missing."""
    folder = Path(job.output_root, job.video.key)
    existing = set() if job.overwrite or not folder.is_dir() else set(os.listdir(folder))
    return {name: folder / f"{name}.jpg" for name in job.video.frame_names if f"{name}.jpg" not in existing}


def video_file_of(job: Job) -> str:
    """The one downloaded file of the video."""
    if not job.video_files:
        raise Problem("missing", f"no video file of `{job.video.video_id}`")
    if len(job.video_files) > 1:
        raise Problem("ambiguous", ", ".join(sorted(job.video_files)))
    return job.video_files[0]


def lacks_frames(names: Sequence[str], found: str, written: int = 0) -> Problem:
    """The problem of a video that does not hold the listed frames `names`."""
    names = sorted(names)
    return Problem("short", f"{found}; {plural(len(names), 'listed frame')} not written, from {names[0]} on", written)


def run_ffmpeg(arguments: Sequence[str], working_folder: str) -> None:
    """Run ffmpeg quietly in `working_folder`; an error carries its last messages."""
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *arguments]
    completed = subprocess.run(command, cwd=working_folder, capture_output=True, check=False)
    if completed.returncode != 0:
        messages = completed.stderr.decode(errors="replace").splitlines()
        raise RuntimeError(f"ffmpeg exit code {completed.returncode}: {' | '.join(messages[-3:])}")


# ── one video ────────────────────────────────────────────────────────────────────────────


def extract_listed_frames(job: Job) -> int:
    """Decode the video in presentation order and write its listed frames; returns the number of files written."""
    import av

    source = SOURCES[job.source]
    targets = {int(name): path for name, path in frames_to_write(job).items()}
    if not targets:
        return 0
    video_file = video_file_of(job)
    wanted, last_index = len(targets), max(targets)
    decoded, interruption = 0, ""
    with av.open(video_file) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = source.decoder_threads
        Path(job.output_root, job.video.key).mkdir(parents=True, exist_ok=True)  # only for a video that opens
        try:
            for index, frame in enumerate(container.decode(stream)):
                decoded = index + 1
                if index in targets:
                    write_file(targets.pop(index), source.jpeg.encode(frame))
                if index == last_index:
                    break
        except av.error.FFmpegError as error:  # the frames before a damaged part are kept
            interruption = f", then {error}"
    if targets:
        absent = [path.stem for path in targets.values()]
        raise lacks_frames(absent, f"{plural(decoded, 'frame')} decoded{interruption}", wanted - len(absent))
    return wanted


def dump_frames_with_ffmpeg(job: Job) -> int:
    """ViCaS: write every frame at 30 fps with ffmpeg and keep the listed ones; returns the number of files kept."""
    targets = frames_to_write(job)
    if not targets:
        return 0
    video_file = video_file_of(job)
    folder = Path(job.output_root, job.video.key)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=f"{folder.name}.tmp-") as dump:
        run_ffmpeg(["-i", video_file, *VICAS_FRAMES], dump)
        dumped = set(os.listdir(dump))
        absent = [name for name in targets if f"{name}.jpg" not in dumped]
        folder.mkdir(exist_ok=True)
        for name in targets.keys() - set(absent):
            os.replace(Path(dump, f"{name}.jpg"), targets[name])
    if absent:
        raise lacks_frames(absent, f"{plural(len(dumped), 'frame')} at 30 fps", len(targets) - len(absent))
    return len(targets)


def image_folder_of(video_key: str) -> Path:
    """`train/videos/<video>.mp4` -> `train/JPEGImages/<video>`, the released images of a YouTube-VIS video."""
    video = Path(video_key)
    return video.parent.with_name("JPEGImages") / video.stem


def encode_images_with_ffmpeg(job: Job) -> int:
    """YouTube-VIS: encode the listed images of a row, in order, into its video file; returns 1 when written."""
    target = Path(job.output_root, job.video.key)
    if target.exists() and not job.overwrite:
        return 0
    folder = Path(job.videos_root) / image_folder_of(job.video.key)
    if not folder.is_dir():
        raise Problem("missing", f"no folder {folder}")
    released = set(os.listdir(folder))
    absent = [name for name in job.video.frame_names if f"{name}.jpg" not in released]
    if absent:
        raise lacks_frames(absent, f"{plural(len(released), 'file')} in {folder}")
    with tempfile.TemporaryDirectory() as scratch:  # the images of the row under consecutive numbers, then the video
        for position, name in enumerate(job.video.frame_names):
            os.symlink(folder / f"{name}.jpg", Path(scratch, f"{position:05d}.jpg"))
        run_ffmpeg([*YTVIS_IMAGES, *YTVIS_VIDEO, "video.mp4"], scratch)
        target.parent.mkdir(parents=True, exist_ok=True)
        write_file(target, Path(scratch, "video.mp4").read_bytes())
    return 1


def run_job(job: Job) -> Result:
    """Build the media of one video. Problems are returned, not raised, so that the other videos go on."""
    try:
        files = SOURCES[job.source].build(job)
    except Problem as problem:
        return Result(job.video.key, problem.kind, problem.files, str(problem))
    except Exception as error:
        return Result(job.video.key, "failed", detail=f"{type(error).__name__}: {error}")
    return Result(job.video.key, "written" if files else "complete", files)


# ── sources ──────────────────────────────────────────────────────────────────────────────


def file_stem(stem: str) -> str:
    """The file name without extension is the video id."""
    return stem


def vicas_video_id(stem: str) -> str:
    """ViCaS files are named `<video_id>_<title>`."""
    return stem.partition("_")[0]


def longvale_video_id(stem: str) -> str:
    """LongVALE files are named by the YouTube id, which the rows prefix."""
    return f"longvale_train__{stem}"


@dataclass(frozen=True)
class Source:
    """How the media of one source is built from the downloaded files."""

    annotation_files: tuple[str, ...]  # the files `<split>/<name>.parquet` whose rows read this media
    build: Callable[[Job], int]  # writes the missing files of one video and returns their number
    splits: tuple[str, ...] = ("train",)  # the splits whose rows list media that has to be built
    video_id_of: Callable[[str], str] | None = file_stem  # video id of a file name without extension; None: images
    jpeg: PillowJpeg | OpenCVJpeg | None = None  # encoder of the decoded frames
    decoder_threads: str = "SLICE"  # PyAV `thread_type` of the decoder, as for the frames of the paper
    modules: tuple[str, ...] = ("av", "PIL")  # Python modules that `build` imports
    programs: tuple[str, ...] = ()  # programs that `build` runs


SOURCES: dict[str, Source] = {
    "vidstg": Source(("vidstg_cap",), extract_listed_frames, jpeg=PillowJpeg(95)),
    "sav": Source(("sav",), extract_listed_frames, jpeg=OpenCVJpeg(90, max_long_side=1280), modules=("av", "cv2")),
    "rdcap": Source(("rdcap",), extract_listed_frames, jpeg=PillowJpeg(95)),
    "coin": Source(("coin",), extract_listed_frames, jpeg=PillowJpeg(95), decoder_threads="AUTO"),
    "eventlens": Source(("eventlens",), extract_listed_frames, jpeg=PillowJpeg(90)),
    "qvhighlights": Source(("qvhighlights",), extract_listed_frames, jpeg=PillowJpeg(90)),
    "egvqa": Source(("egvqa",), extract_listed_frames, jpeg=PillowJpeg(90)),
    "longvale": Source(("longvale",), extract_listed_frames, video_id_of=longvale_video_id, jpeg=PillowJpeg(90)),
    "vicas": Source(("vicas",), dump_frames_with_ffmpeg, SPLITS, vicas_video_id, modules=(), programs=("ffmpeg",)),
    "ytvis": Source(("ytvis",), encode_images_with_ffmpeg, video_id_of=None, modules=(), programs=("ffmpeg",)),
}


# ── annotations and downloaded files ─────────────────────────────────────────────────────


def read_videos(annotation_root: Path, source: Source, splits: Sequence[str]) -> list[Video]:
    """The videos of the splits, each with the union of the frame names that its rows list."""
    import pyarrow.parquet as pq

    video_ids: dict[str, str] = {}
    frame_names: dict[str, dict[str, None]] = {}
    for split in splits:
        for name in source.annotation_files:
            path = annotation_root / split / f"{name}.parquet"
            if not path.is_file():
                raise SystemExit(f"annotation file not found: {path}")
            table = pq.read_table(path, columns=list(ROW_COLUMNS))
            rows = zip(*(table.column(column).to_pylist() for column in ROW_COLUMNS), strict=True)
            for key, video_id, names in rows:
                video_ids[key] = video_id
                frame_names.setdefault(key, {}).update(dict.fromkeys(json.loads(names)))
    return [Video(key, video_ids[key], tuple(names)) for key, names in frame_names.items()]


def index_video_files(root: Path, video_id_of: Callable[[str], str]) -> dict[str, list[str]]:
    """Video id -> the video files with this id, over all video files under `root` (one recursive scan)."""
    index: dict[str, list[str]] = {}
    folders = [str(root)]
    while folders:
        with os.scandir(folders.pop()) as entries:
            for entry in entries:
                stem, extension = os.path.splitext(entry.name)
                if entry.is_dir():
                    folders.append(entry.path)
                elif extension.lower() in VIDEO_EXTENSIONS:
                    index.setdefault(video_id_of(stem), []).append(entry.path)
    return index


def missing_requirements(source: Source) -> list[str]:
    """The Python modules and programs that the source needs and that are not installed."""
    modules = [name for name in source.modules if importlib.util.find_spec(name) is None]
    programs = [name for name in source.programs if shutil.which(name) is None]
    return modules + programs


# ── run ──────────────────────────────────────────────────────────────────────────────────


def run_jobs(jobs: Sequence[Job], workers: int) -> list[Result]:
    """Run the jobs in worker processes and print the progress; the results are in the order of the jobs."""
    results: dict[int, Result] = {}
    last_progress = time.monotonic()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(run_job, job): position for position, job in enumerate(jobs)}
        for future in as_completed(futures):
            position = futures[future]
            try:
                results[position] = future.result()
            except Exception as error:  # the worker process itself stopped
                results[position] = Result(jobs[position].video.key, "failed", detail=f"worker process: {error}")
            if len(results) == len(jobs) or time.monotonic() - last_progress > PROGRESS_INTERVAL_SECONDS:
                last_progress = time.monotonic()
                files = sum(result.files for result in results.values())
                print(f"{len(results)}/{plural(len(jobs), 'video')}, {plural(files, 'file')} written", flush=True)
    return [results[position] for position in range(len(jobs))]


def report(results: Sequence[Result]) -> int:
    """Print the totals and every video with a problem; returns the exit code."""
    statuses = Counter(result.status for result in results)
    problems = [result for result in results if result.status in PROBLEMS]
    written, complete = statuses["written"], statuses["complete"]
    print(f"videos written: {written}; already complete: {complete}; with problems: {len(problems)}")
    for kind, heading in PROBLEMS.items():
        videos = [result for result in problems if result.status == kind]
        if videos:
            print(f"{heading}: {len(videos)}")
            for result in videos:
                print(f"  {result.video_key}: {result.detail}")
    return 1 if problems else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, choices=list(SOURCES), help="media source to build")
    parser.add_argument("--annotations", required=True, type=Path, help="folder of the released annotation files")
    parser.add_argument("--videos", required=True, type=Path, help="folder of the downloaded videos")
    parser.add_argument("--output", required=True, type=Path, help="media folder to create")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, help="splits to read (default: all of the source)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="worker processes")
    parser.add_argument("--limit", type=int, help="only the first N videos, to try the script")
    parser.add_argument("--overwrite", action="store_true", help="write the files that exist again")
    args = parser.parse_args()

    source = SOURCES[args.source]
    args.splits = args.splits or list(source.splits)
    unused = [split for split in args.splits if split not in source.splits]
    if unused:
        parser.error(f"`{args.source}` has nothing to build for the split(s) {', '.join(unused)}")
    for folder in (args.annotations, args.videos):
        if not folder.is_dir():
            parser.error(f"not a folder: {folder}")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be at least 1")
    missing = missing_requirements(source)
    if missing:
        parser.error(f"`{args.source}` needs {', '.join(missing)}, which is not installed (requirements: --help)")
    return args


def main() -> int:
    args = parse_args()
    source = SOURCES[args.source]
    videos = read_videos(args.annotations, source, args.splits)[: args.limit]
    frames = sum(len(video.frame_names) for video in videos)
    splits = ", ".join(args.splits)
    print(f"{args.source} ({splits}): {plural(len(videos), 'video')}, {plural(frames, 'listed frame')}", flush=True)

    videos_root = args.videos.absolute()
    video_files: dict[str, list[str]] = {}
    if source.video_id_of is not None:
        video_files = index_video_files(videos_root, source.video_id_of)
        print(f"{plural(sum(map(len, video_files.values())), 'video file')} under {videos_root}", flush=True)
    jobs = [
        Job(
            source=args.source,
            video=video,
            video_files=tuple(video_files.get(video.video_id, ())),
            videos_root=str(videos_root),
            output_root=str(args.output.absolute()),
            overwrite=args.overwrite,
        )
        for video in videos
    ]
    return report(run_jobs(jobs, args.workers))


if __name__ == "__main__":
    sys.exit(main())
