# Changelog

**Status:** Active
**Last reviewed:** 2026-12-14
**Owner:** Can Yılmaz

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
