# Cat re-identification demo

**Status:** Draft
**Last reviewed:** 2026-12-14
**Owner:** Can Yılmaz

The demo watches the Friends of Felines Rescue Center live camera at <https://www.youtube.com/watch?v=Wmk_-Y0_OVM> and answers two questions. How many cats are visible right now. How many different cats have been seen so far. Each cat gets one identity that survives hiding, occlusion and tracker id switches. Recorded video files work the same way.

Other COCO classes can be tracked with `--classes`. For people, faces decide identity whenever they are visible. See [People and faces](#people-and-faces).

The output is a preview window, an annotated video, an HTML gallery with one row per cat, and a JSON summary.

Repository prose is English. Code identifiers, paths and commands stay as they are.

## Current state

Read this before trusting any number from the demo.

| Area | State |
|---|---|
| Live stream | Connects and processes. On an RTX 4060 Laptop GPU it keeps up with `--target-fps 3` and drops about 3 percent of samples at 4. On CPU it handles about one frame every 6 to 7 s. See DR-0009. |
| Detection | `yolo11m.pt` on 4 by 3 tiles plus one full-frame pass. Found 16 of about 17 visible cats in one test frame. See DR-0007. |
| Re-identification accuracy | Measured only on a synthetic video of four clearly different cats. Pairwise F1 was 1.000 there. Not measured on the shelter camera. |
| Merge threshold | `min_merge_similarity = 0.65`, tuned on that synthetic video only. See DR-0003. |
| Embedding model | DINOv2 ViT-S/14 used as is, without training on cats. See DR-0001. |
| People | Faces by InsightFace ArcFace. On a 2-minute TV clip with hand labels, faced tracklets reached pairwise precision 0.97 and recall 0.75, against 0.60 and 0.29 with body appearance only. Of 22 tracklets seen only from behind, 4 join the right person, 1 a wrong one, and 17 stay uncertain and uncounted. See DR-0011 and DR-0012. |
| GPU | Tested on Windows 11 with an RTX 4060 Laptop GPU, PyTorch 2.11 and CUDA 12.8 wheels. |

Similar-looking cats in the same room are the hard case. The shelter has several black cats and several tabbies. Expect the unique-cat count to be too high when one cat is split into two identities, and too low when two lookalikes merge.

## Install

> **Prerequisite:** Python 3.11 or newer and git.

```powershell
git clone https://github.com/can-git/cat-re-identification.git
cd cat-re-identification
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS activate with `source .venv/bin/activate` instead.

### On a machine with an NVIDIA GPU

Install the CUDA build of PyTorch first. Pick the command for the installed CUDA version at <https://pytorch.org/get-started/locally/>. Then install the project and check that CUDA is visible.

```powershell
pip install -e ".[dev]"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The second command must print `True` and the GPU name. With `--device auto`, the default, both YOLO and DINOv2 then run on the GPU.

For people, also install the face models. `onnxruntime-gpu` 1.32 needs CUDA 13, so torch must be the CUDA 13 build. The CPU package `onnxruntime`, which InsightFace pulls in, must be removed.

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[dev,faces]"
pip uninstall -y onnxruntime
pip install --force-reinstall --no-deps onnxruntime-gpu
```

The first `person` run downloads the `buffalo_l` face models to `~/.insightface`. Its log must show `face models buffalo_l on CUDAExecutionProvider`.

### On a CPU-only machine

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

The first run downloads `yolo11m.pt` from GitHub and the DINOv2 weights from Hugging Face.

## Run on the live camera

```powershell
cat-reid live
```

A window shows the camera with one labelled box per cat. The bottom line shows `visible now`, `unique cats so far` and the elapsed time. Press `q` in the window or Ctrl+C in the terminal to stop. The report is written to `out/live/report.html` on stop, and also when the stream drops mid-session.

Useful options:

```powershell
cat-reid live --max-seconds 600
cat-reid live --target-fps 3
cat-reid live --no-window --max-seconds 3600 --out out/live-1h
cat-reid live --detector yolo11x.pt --tiles 5x4
```

A cat counts as unique only after it has been seen for `min_identity_seconds`, 5 s by default. This keeps a single false detection out of the count.

## Run on a video file

Put the file in `data/` and run:

```powershell
cat-reid run --video data/shelter.mp4
```

Open `out/shelter/report.html` in a browser.

## People and faces

> **Licence:** The `buffalo_l` face models are for non-commercial research only. This project uses them for teaching and private tests. A commercial use needs other weights.

With `person` among `--classes`, each tracklet also collects ArcFace face embeddings. A face does not change with shot size or background, so it ties a close-up and a medium shot of one person together. Where a tracklet's faces switch from one person to another, the tracker swapped people, and the tracklet is cut there. `--no-faces` turns all of this off.

People seen only from behind have no face. They join a person whose face was seen within 30 s when two things agree: nobody else could be them, because the others are visible in the same frame, and their hair, clothes and background-free look match that person clearly better than anyone else. Otherwise they are listed as uncertain at the bottom of the report, drawn as a thin grey box and not counted. See DR-0012.

For a TV episode or film, cuts are frequent and people overlap. A full-frame pass and a higher sampling rate work best:

```powershell
cat-reid run --video data/episode.mp4 --classes person --tiles 1x1 --target-fps 12
```

The report counts only people that a face vouches for, numbered in order of first appearance. It shows how many appearances of each person had a face.

## Synthetic test video

The four source clips are listed under [Test data](#test-data). Download them into `data/` with the names `groom.webm`, `bw.ogv`, `lap.webm` and `lizard.webm`, then run:

```powershell
cat-reid make-test-video --out data/test_cats `
  --segment data/groom.webm:0:6:dark-tabby --segment data/bw.ogv:0:4.5:white-calico `
  --segment data/lap.webm:0:6:orange --segment data/lizard.webm:0:6:tabby-kitten `
  --segment data/groom.webm:14:6:dark-tabby --segment data/bw.ogv:4.5:4.3:white-calico `
  --segment data/lap.webm:15:7:orange
cat-reid run --video data/test_cats.webm --truth data/test_cats.truth.json --detector yolo11n.pt --tiles 1x1 --target-fps 6
```

These cats fill the frame, so the run uses the small detector without tiles. Result on 2026-12-14:

| Metric | Value |
|---|---|
| True cats | 4 |
| Predicted cats | 4 |
| Pairwise F1 | 1.000 |
| Lowest same-cat similarity | 0.786 |
| Highest different-cat similarity | 0.557 |

## Configuration

Every key lives in `src/cat_reid/models/config.py`. An invalid value raises `ConfigError` before any model loads, and the CLI exits with code 1.

| Key | CLI flag | Default | Valid range |
|---|---|---|---|
| `detector_weights` | `--detector` | `yolo11m.pt` | Any Ultralytics COCO detection weights |
| `detected_classes` | `--classes` | `cat,dog` | Class names of the detector, comma-separated. `teddy-bear` stands for `teddy bear`. The first names the subject in labels. |
| `detection_confidence` | `--confidence` | 0.25 | Above 0 and below 1 |
| `detector_image_size` | none | 640 | 32 or more. Applies to each tile. |
| `tile_columns`, `tile_rows` | `--tiles` | `4x3` | 1 or more each |
| `tile_overlap` | none | 0.2 | 0 up to 0.5 |
| `full_frame_pass` | none | true | true or false |
| `device` | `--device` | `auto` | `auto`, `cpu` or `cuda` |
| `target_fps` | `--target-fps` | 2.0 | Above 0 |
| `max_seconds` | `--max-seconds` | no limit | Above 0 |
| `shot_cut_threshold` | none | 0.5 | Above 0 and below 1 |
| `min_tracklet_detections` | `--min-detections` | 4 | 1 or more |
| `min_box_side_px` | none | 20 | 1 or more |
| `max_crops_per_tracklet` | none | 16 | 2 or more |
| `embedding_model` | none | `vit_small_patch14_dinov2.lvd142m` | A timm model name |
| `embedding_image_size` | none | 224 | Multiple of 14 |
| `min_merge_similarity` | `--threshold` | 0.65 | From -1 to 1 |
| `min_identity_seconds` | none | 5.0 | 0 or more |
| `recluster_every_frames` | none | 5 | 1 or more |
| `use_faces` | `--no-faces` | true | Applies only when `person` is a detected class |
| `face_model_pack` | none | `buffalo_l` | An InsightFace model pack |
| `min_face_side_px` | none | 40 | 16 or more |
| `min_face_score` | none | 0.6 | Above 0 and below 1 |
| `face_match_similarity` | none | 0.40 | Above `face_conflict_similarity` |
| `face_conflict_similarity` | none | 0.20 | From -1, below `face_match_similarity`. Faces less alike never merge. |
| `face_same_person_similarity` | none | 0.60 | From `face_match_similarity` to 1. Faces this alike merge even when the tracklets share a frame. |
| `anchor_min_similarity` | none | 0.50 | From -1 to 1. Least likeness for a person seen without a face to join a face identity. |
| `anchor_min_margin` | none | 0.10 | 0 or more. Lead the best candidate needs over the second. |
| `anchor_window_s` | none | 30.0 | 0 or more. Candidates must be seen this close in time. |
| `person_mask_weights` | none | `yolo11m-seg.pt` | Ultralytics segmentation weights, used to remove the background |

`target_fps` sets the sampling rate for video files and for the live stream, in stream time. The annotated live video plays at that rate and is capped at 720p. When processing is slower than `target_fps`, live mode drops the oldest samples and logs how many at the end. Lower `--target-fps` if that warning appears.

A lower `--threshold` merges more tracklets and risks joining two cats. A higher one splits one cat into several identities. The `Nearest other cat` column in the report shows how close each decision was.

An unknown `--detector` file raises `ModelLoadError`. A `--tiles` value that is not of the form `4x3` raises `ConfigError`.

## Architecture

YOLO detects cats on overlapping tiles, and duplicate boxes from neighbouring tiles are merged. ByteTrack links the boxes from frame to frame into tracklets. DINOv2 embeds crops of each tracklet, and each tracklet keeps the mean embedding. Constrained clustering merges tracklets into identities and never merges two tracklets that share a frame. For people, ArcFace face embeddings replace the body similarity where both tracklets show a face, as described in DR-0011. In live mode the clustering reruns every few frames and the ids on screen are carried over between runs.

```mermaid
flowchart LR
    V[Stream or file] --> D[Tiled YOLO]
    D --> T[ByteTrack]
    T --> C[Crops per tracklet]
    C --> E[DINOv2 embedding]
    E --> K[Constrained clustering]
    K --> L[Stable ids]
    L --> R[Window, video, report]
    classDef main fill:#EDEFF3,stroke:#33415A,color:#33415A
    classDef key fill:#EDEFF3,stroke:#2F6F6B,color:#2F6F6B
    class V,D,T,C,R main
    class E,K,L key
```

The highlighted nodes do the re-identification. The others are detection and tracking.

| Layer | Path | Holds |
|---|---|---|
| api | `src/cat_reid/api/cli.py` | Argument parsing, preview window, exit codes |
| services | `src/cat_reid/services/` | Detection, tracking, embedding, clustering, live session, report |
| repositories | `src/cat_reid/repositories/` | Video files, live stream reader, yt-dlp, output files, templates |
| models | `src/cat_reid/models/` | Dataclasses, configuration, errors |

## Tests

```powershell
python -m pytest
ruff check src tests
mypy src tests
```

Unit tests cover tiling, box merging, clustering, constraint inheritance, face rules, face-to-box assignment, tracklet splitting, stable relabelling, evaluation metrics, stream sampling, background video writing, crop thinning and input parsing. They do not load YOLO, DINOv2 or the face models. The synthetic run above is the end-to-end check.

## Output files

| File | Content |
|---|---|
| `out/<name>/report.html` | Summary, gallery per cat, tracklet table |
| `out/<name>/report.json` | Same data for scripts, including nearest-other similarity |
| `out/<name>/annotated.webm` | Processed frames with one coloured, labelled box per cat |
| `out/<name>/crops/` | One thumbnail per tracklet |

## Test data

| Local name | Source | Author | Licence |
|---|---|---|---|
| `groom.webm` | [Housecat Grooming Itself](https://commons.wikimedia.org/wiki/File:Housecat_Grooming_Itself.webm) | Thebombzen | CC BY-SA 4.0 |
| `bw.ogv` | [Black and white cat drinks from a puddle](https://commons.wikimedia.org/wiki/File:Black_and_white_cat_drinks_from_a_puddle.ogv) | Mattes | Public domain |
| `lap.webm` | [Cat lapping water off ground in slow motion](https://commons.wikimedia.org/wiki/File:Cat_lapping_water_off_ground_in_slow_motion.gk.webm) | Grendelkhan | CC BY-SA 4.0 |
| `lizard.webm` | [Cat playing with a lizard](https://commons.wikimedia.org/wiki/File:Cat_playing_with_a_lizard.webm) | Basile Morin | CC BY-SA 4.0 |

The derived `data/test_cats.webm` inherits CC BY-SA 4.0. Neither the clips nor any stream recording is committed. `data/` and `out/` are git-ignored.

## Further reading

- [docs/design-decisions.md](docs/design-decisions.md)
- [docs/troubleshooting.md](docs/troubleshooting.md)
- [docs/ui-design.md](docs/ui-design.md)
- [TODO.md](TODO.md)
