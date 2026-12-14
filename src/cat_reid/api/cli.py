"""Command line entry point: ``cat-reid run | live | make-test-video | download``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2

from cat_reid.models.config import DEVICE_CHOICES, PipelineConfig
from cat_reid.models.errors import AppError, ConfigError
from cat_reid.repositories.artifact_store import ArtifactStore, read_ground_truth
from cat_reid.repositories.youtube_source import download_video, resolve_stream_url
from cat_reid.services.live import LiveFrameResult, run_live_session
from cat_reid.services.pipeline import RunOutput, run_pipeline
from cat_reid.services.report_builder import write_report
from cat_reid.services.test_video import build_test_video, parse_segment_spec

LOGGER = logging.getLogger("cat_reid")
DEFAULT_OUTPUT_ROOT = Path("out")
DEFAULT_DATA_DIR = Path("data")
EXIT_OK = 0
EXIT_APP_ERROR = 1
DEFAULTS = PipelineConfig()
DEFAULT_LIVE_URL = "https://www.youtube.com/watch?v=Wmk_-Y0_OVM"
DEFAULT_MAX_HEIGHT = 1080
WINDOW_NAME = "cat-reid live"
QUIT_KEYS = (ord("q"), 27)
WAIT_KEY_MS = 1


def _add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, help="output directory")
    parser.add_argument("--detector", default=DEFAULTS.detector_weights)
    parser.add_argument(
        "--classes",
        default=",".join(DEFAULTS.detected_classes),
        help="comma-separated detector class names, for example person or cat,dog",
    )
    parser.add_argument("--confidence", type=float, default=DEFAULTS.detection_confidence)
    parser.add_argument("--tiles", default=f"{DEFAULTS.tile_columns}x{DEFAULTS.tile_rows}")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default=DEFAULTS.device)
    parser.add_argument("--target-fps", type=float, default=DEFAULTS.target_fps)
    parser.add_argument("--max-seconds", type=float, default=DEFAULTS.max_seconds)
    parser.add_argument("--threshold", type=float, default=DEFAULTS.min_merge_similarity)
    parser.add_argument("--min-detections", type=int, default=DEFAULTS.min_tracklet_detections)
    parser.add_argument(
        "--no-faces",
        action="store_true",
        help="do not use face recognition, even when person is among --classes",
    )


def _add_run_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    run = subparsers.add_parser("run", help="re-identify cats, or --classes, in a video file")
    run.add_argument("--video", type=Path, required=True)
    run.add_argument("--truth", type=Path, help="ground truth JSON for evaluation")
    _add_model_options(run)


def _add_live_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    live = subparsers.add_parser("live", help="re-identify cats, or --classes, on a live stream")
    live.add_argument("--url", default=DEFAULT_LIVE_URL)
    live.add_argument("--max-height", type=int, default=DEFAULT_MAX_HEIGHT)
    live.add_argument("--no-window", action="store_true", help="do not open a preview window")
    live.add_argument("--cookies-from-browser", help="for example edge or chrome")
    _add_model_options(live)


def _parse_tiles(text: str) -> tuple[int, int]:
    columns, _, rows = text.lower().partition("x")
    try:
        return int(columns), int(rows)
    except ValueError as error:
        raise ConfigError(f"--tiles must look like 4x3, got {text!r}") from error


def parse_classes(text: str) -> tuple[str, ...]:
    """``"Teddy-Bear, cat"`` gives ``("teddy bear", "cat")``, as COCO spells them."""
    names = (part.strip().lower().replace("-", " ").replace("_", " ") for part in text.split(","))
    return tuple(name for name in names if name)


def _config_from_args(args: argparse.Namespace) -> PipelineConfig:
    columns, rows = _parse_tiles(args.tiles)
    return PipelineConfig(
        detector_weights=args.detector,
        detected_classes=parse_classes(args.classes),
        detection_confidence=args.confidence,
        tile_columns=columns,
        tile_rows=rows,
        device=args.device,
        target_fps=args.target_fps,
        max_seconds=args.max_seconds,
        min_merge_similarity=args.threshold,
        min_tracklet_detections=args.min_detections,
        use_faces=not args.no_faces,
    )


def _finish(run: RunOutput, config: PipelineConfig, output_dir: Path) -> None:
    report = write_report(run, config, ArtifactStore(output_dir))
    LOGGER.info("%d identities. Report: %s", len(run.result.identities), report.resolve())
    if run.result.evaluation is not None:
        LOGGER.info("pairwise F1 against ground truth: %.3f", run.result.evaluation.pairwise_f1)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cat-reid", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_run_parser(subparsers)
    _add_live_parser(subparsers)
    test = subparsers.add_parser("make-test-video", help="interleave single-cat clips")
    test.add_argument("--segment", action="append", required=True, help="path:start:duration:label")
    test.add_argument("--out", type=Path, default=DEFAULT_DATA_DIR / "test_cats")
    download = subparsers.add_parser("download", help="download a video with yt-dlp")
    download.add_argument("--url", required=True)
    download.add_argument("--out", type=Path, default=DEFAULT_DATA_DIR)
    download.add_argument("--cookies-from-browser", help="for example edge or chrome")
    return parser


def _command_run(args: argparse.Namespace) -> None:
    config = _config_from_args(args)
    output_dir = args.out or DEFAULT_OUTPUT_ROOT / args.video.stem
    truth = read_ground_truth(args.truth) if args.truth else None
    _finish(run_pipeline(args.video, output_dir, config, truth), config, output_dir)


def _show_frame(result: LiveFrameResult) -> bool:
    """Preview window. Returns False when the user presses q or Esc."""
    cv2.imshow(WINDOW_NAME, result.annotated)
    return (cv2.waitKey(WAIT_KEY_MS) & 0xFF) not in QUIT_KEYS


def _command_live(args: argparse.Namespace) -> None:
    config = _config_from_args(args)
    output_dir = args.out or DEFAULT_OUTPUT_ROOT / "live"
    stream_url = resolve_stream_url(args.url, args.max_height, args.cookies_from_browser)
    LOGGER.info("live stream resolved. Press q in the window or Ctrl+C to stop")
    show = None if args.no_window else _show_frame
    try:
        run = run_live_session(config, stream_url, output_dir, show)
    finally:
        if show is not None:
            cv2.destroyAllWindows()
    _finish(run, config, output_dir)


def _command_make_test_video(args: argparse.Namespace) -> None:
    specs = [parse_segment_spec(text) for text in args.segment]
    video, truth = build_test_video(specs, args.out)
    LOGGER.info("test video: %s, ground truth: %s", video, truth)


def _command_download(args: argparse.Namespace) -> None:
    path = download_video(args.url, args.out, args.cookies_from_browser)
    LOGGER.info("downloaded: %s", path)


COMMANDS = {
    "run": _command_run,
    "live": _command_live,
    "make-test-video": _command_make_test_video,
    "download": _command_download,
}


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _build_parser().parse_args(argv)
    try:
        COMMANDS[args.command](args)
    except AppError as error:
        LOGGER.error("%s: %s", type(error).__name__, error)
        return EXIT_APP_ERROR
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
