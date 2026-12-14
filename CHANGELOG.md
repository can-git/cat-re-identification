# Changelog

**Status:** Active
**Last reviewed:** 2026-12-14
**Owner:** Can Yılmaz

## Unreleased

- `--classes` selects the detector classes, for example `--classes person`. Labels, the overlay and the report name the subject. The default stays `cat,dog`. See DR-0010.
- People are identified by face where a face is visible, with InsightFace ArcFace. Tracklets are cut where their faces show a tracker id swap. `--no-faces` turns this off. See DR-0011.
- People seen without a face join a face identity only by elimination and background-free likeness, and otherwise stay uncertain. The report counts only people a face vouches for, lists uncertain appearances collapsed at the bottom, and numbers people in order of first appearance. See DR-0012.
- `--truth` also reads hand labels per tracklet key, for real footage with several people in one frame.
- With `--tiles 1x1` only the full-frame pass runs. Both passes together drew two boxes around one person.
- The report table has a `Faces` column, and `report.json` a `face_count` per tracklet.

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
