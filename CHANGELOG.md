# Changelog

**Status:** Active
**Last reviewed:** 2026-12-14
**Owner:** Can Yılmaz

## Unreleased

- Live mode samples the stream at `target_fps` in stream time instead of taking only the newest frame. The GPU no longer idles between HLS segments. See DR-0009.
- Detection sends all tiles of a frame to YOLO in one batched call.
- The annotated live video is encoded on a background thread and capped at 720p. It now plays at real speed when processing keeps up.
- A live stream that drops mid-session now ends the session normally and the report is still written.
- The end of a live session logs how many samples were dropped because processing was too slow.

## 0.2.0 - 2026-12-14

- `cat-reid live` processes a YouTube live stream and shows the visible and unique cat counts in a window.
- Detection runs on overlapping tiles with `yolo11m.pt` by default. Use `--detector yolo11n.pt --tiles 1x1` for the old behaviour.
- `--device` selects CPU or CUDA. The default `auto` uses the GPU when PyTorch sees one.
- The default `target_fps` is now 2 and `min_box_side_px` is now 20.

## 0.1.0 - 2026-12-14

First demo.

- `cat-reid run` detects, tracks and re-identifies cats and writes `report.html`, `report.json` and an annotated video.
- `cat-reid make-test-video` builds a labelled multi-shot video from single-cat clips.
- `cat-reid download` fetches a source video with yt-dlp, optionally with browser cookies.
