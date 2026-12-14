# Design decisions

**Status:** Active
**Last reviewed:** 2026-12-14
**Owner:** Can Yılmaz

Newest first. Numbers are never reused.

## DR-0012: People seen without a face join a face identity by elimination and likeness

**Date:** 2026-12-14
**Status:** Accepted
**Related code:** `services/anchoring.py`, `services/appearance.py`, `cluster_tracklets`, `PipelineResult.uncertain_identities`

### Context
After DR-0011 the TV clip report showed 29 identities for about 11 people. Most extra ones were people seen only from behind, plus logos and hands. The owner pointed out how a viewer handles this: having seen a face, they know that person from behind too, from who else is around and from hair and clothes.

The clip was labelled again, now including 22 tracklets without a face. Backs were labelled from hair and clothes, and false detections each got a label of their own, so that joining one to a person counts as an error.

### Decision
1. With faces in use, clustering never joins a tracklet without a face to one with a face. Body likeness had done that for 9 of the 22 faceless tracklets, all wrongly, because the whole-crop DINOv2 embedding matched the shared background and the shot framing.
2. Afterwards each faceless tracklet may join a face identity. The candidates are the face identities seen within 30 s. Any identity visible in the same frame is ruled out. The best candidate must reach a similarity of 0.50 and lead the second by 0.10. The clearest case goes first and then counts as a member, so two backs in one frame never join the same person.
3. Likeness here uses a separate appearance vector: DINOv2 on the crop with the background painted out by `yolo11m-seg`, joined with HSV histograms of the hair band and the torso band.
4. What stays unassigned is uncertain. It is listed collapsed at the bottom of the report, drawn as a thin grey box without a label, and not counted. People are numbered in order of first appearance.

Faceless tracklets on the labelled clip, best rule found for each appearance feature:

| Feature for likeness | Right | Wrong | Left uncertain |
|---|---|---|---|
| Body likeness during clustering, before this decision | 2 | 9 | 11 |
| Kept apart, whole-crop DINOv2 | 2 | 0 | 20 |
| Kept apart, hair and torso colours | 3 | 1 | 18 |
| Kept apart, background-free DINOv2 | 2 | 0 | 20 |
| Kept apart, background-free DINOv2 and colours | 4 | 0 | 18 |

The full pipeline with this decision scored pairwise precision 0.95, recall 0.60, F1 0.74 on the 80 labelled tracklets, against 0.92, 0.57 and 0.70 before. Faceless tracklets came out 4 right, 1 wrong, 17 uncertain. The report showed 14 people instead of 29.

### Alternatives
A person re-id model such as OSNet, trained to match people from behind by clothes. `torchreid` has no Windows wheel, and `boxmot` needed many more packages, so it was not tried. Reasoning about seating and shot-reverse-shot, which a viewer also uses, is not implemented.

### Consequences
Most people seen only from behind stay uncertain rather than wrong. Accuracy is chosen over coverage. A person mask pass runs on every crop of a person run, which adds a few seconds per minute of video. Live mode has no crops to build the appearance vector from, so it anchors on the whole-crop embedding.

## DR-0011: Faces identify people, and cut tracklets where the tracker swaps people

**Date:** 2026-12-14
**Status:** Accepted
**Related code:** `services/faces.py`, `split_by_faces`, `services/identity.py`, `MergeRule`, `PipelineConfig.use_faces`

### Context
The owner wants people in a TV episode recognised directly in close-ups and medium shots, for teaching and private tests, with accuracy first. On a 2-minute clip with frequent cuts, DINOv2 body embeddings split one person by shot size and merged people in similar dark clothes.

The clip was hand-labelled per tracklet, by appearance only. Old footage and new footage of the same people got separate labels, and pairs across the two eras were left out of the score.

### Decision
Detect faces with SCRFD and embed them with ArcFace, both from the InsightFace `buffalo_l` pack, on the GPU through onnxruntime. Faces are on by default whenever `person` is a detected class.

1. A face belongs to a person box when it lies inside the box, in its upper part, and spans at least a fifth of the box width. A box with two such faces gets none. This rejects the far face inside the box of someone seen from behind.
2. A tracklet keeps up to 32 faces. Faces that disagree with the medoid are dropped. Without a majority the tracklet has no face.
3. Where a tracklet's faces form runs of different people in time, the tracklet is cut between the runs.
4. Where both tracklets have a face, face similarity replaces body similarity. Faces below 0.20 never merge. Faces at 0.60 or above merge even when the tracklets share a frame, because one of them is a second box around the same person.

Pairwise scores on the labelled clip, with `--tiles 1x1`:

| Setup | Precision | Recall | F1 |
|---|---|---|---|
| Body only, 6 fps | 0.60 | 0.29 | 0.39 |
| Faces, without cutting, 6 fps, first face-to-box rule | 0.88 | 0.48 | 0.62 |
| Faces and cutting, 12 fps | 0.97 | 0.52 | 0.68 |
| Faces, cutting and the shared-frame override at 0.60, 12 fps | 0.97 | 0.75 | 0.84 |

Cutting lowered the share of tracklets that held two people's faces from 21 percent to 3 percent.

### Alternatives
OpenCV YuNet and SFace ship with `opencv-python` under Apache 2.0, but recognise less accurately. A person re-id model such as OSNet would help people seen from behind, but not across shot sizes.

### Consequences
The `buffalo_l` weights are for non-commercial research only. Face embeddings are biometric data, so they are never written to the report. `onnxruntime-gpu` and torch must share a CUDA major version, see docs/troubleshooting.md. Live mode collects faces but does not cut tracklets yet. People seen only from behind still rely on body appearance. The thresholds were checked on one clip only, and an override at 0.50 scored 0.88 there, which was not adopted to avoid fitting that clip.

## DR-0010: Detected classes are configurable

**Date:** 2026-12-14
**Status:** Accepted
**Related code:** `PipelineConfig.detected_classes`, `resolve_class_ids`, `models/subject.py`

### Context
The owner wanted to try the pipeline on other subjects, first people in a TV clip. The detector classes were fixed to COCO cat and dog.

### Decision
`--classes` takes detector class names. They are resolved against the loaded model, and an unknown name raises `ConfigError` listing the valid ones. All selected classes form one subject, named after the first class in labels, the overlay and the report. The default stays `cat,dog`, per DR-0007.

### Alternatives
A separate pipeline per subject. Most of the pipeline does not depend on the subject, so one switch is enough.

### Consequences
The embedding choice of DR-0001 still applies to every subject. People additionally get faces, see DR-0011.

## DR-0009: Live mode samples at target_fps into a bounded queue

**Date:** 2026-12-14
**Status:** Accepted
**Related code:** `repositories/stream_reader.py`, `FrameSampler`, `repositories/video_io.py`, `BackgroundVideoWriter`, `services/live.py`

### Context
The first GPU run, on an RTX 4060 Laptop GPU with the 1080p stream, processed about one frame per second. Profiling showed two causes.

YouTube delivers the HLS stream in segments of about 2 s that arrive in bursts. Taking only the newest frame skipped most of each burst, and the GPU then waited about 1.5 s for the next segment.

VP8 encoding of the 1080p annotated frame took about 0.45 s on the CPU. That was twice the detection time and ran in the same loop.

### Decision
A background thread decodes every frame and queues every `stream_fps / target_fps`-th one. Timestamps come from the frame count, so samples are evenly spaced in stream time. The queue holds about 4 s of samples. When it is full the oldest sample is dropped and counted.

The annotated video is scaled to at most 720p and encoded on its own thread, which blocks the loop only when its queue of 8 frames is full. Both models run once on a blank frame before the stream opens, so the first CUDA call does not drop samples.

Measured on the shelter stream at 1080p:

| Setup | Processed frames per second | Samples dropped |
|---|---|---|
| Newest frame, 1080p video in the loop | about 1.0 | not counted |
| Sampled queue, 1080p video in the loop, `--target-fps 2` | about 1.5 | 60 of 247 |
| Sampled queue, 720p video on a thread, `--target-fps 2` | 2.0 | 0 of 243 |
| Same, `--target-fps 3` | 3.0 | 0 of 185 |
| Same, `--target-fps 4` | about 3.9 | 7 of 231 |

Tiles are also sent to YOLO as one batch. That cut tile detection from 330 ms to 130 ms per frame.

### Alternatives
Keep taking the newest frame but wait for a fresh segment. The GPU would still idle between bursts. Re-encode with an external ffmpeg binary, which is faster but adds a system dependency, see DR-0004.

### Consequences
When processing is slower than `target_fps`, the overlay lags the broadcast by up to about 4 s instead of staying on the newest frame. The annotated video is 720p even for a 1080p stream. The preview window stays at full size.

## DR-0008: Live mode processes the newest frame and re-clusters periodically

**Date:** 2026-12-14
**Status:** Superseded in part by DR-0009. Frame selection changed. Re-clustering is unchanged.
**Related code:** `repositories/stream_reader.py`, `services/live.py`, `stable_relabel`

### Context
Detection takes longer than one broadcast frame, even on a GPU with tiling. Reading frames in order would build a growing backlog. Identities must also appear on screen while the stream runs, not only at the end.

### Decision
A background thread decodes the stream and keeps only the newest frame. The processing loop always takes that frame and drops the rest. New crops are embedded as they arrive, one in every three detections of a tracklet. Every `recluster_every_frames` frames all tracklets are clustered again with the offline algorithm of DR-0003. `stable_relabel` then maps the new clusters onto the ids already on screen. A cat counts as unique only after `min_identity_seconds`.

### Alternatives
Online gallery matching that assigns each new tracklet once and never revisits it. It is cheaper but cannot repair an early wrong merge or split.

### Consequences
The processing rate depends on the hardware, so the gap between processed frames varies. ByteTrack copes with gaps of a few seconds because most cats move slowly. Clustering cost grows with the number of tracklets, which grows with session length. Sessions of several hours are untested.

## DR-0007: Tiled detection with a larger model, counting dogs as cats

**Date:** 2026-12-14
**Status:** Accepted
**Related code:** `services/detection.py`, `tile_windows`, `merge_boxes`, `DEFAULT_DETECTED_CLASSES`

### Context
The shelter camera is a fixed wide shot of one room. Most cats are 30 to 80 px tall in a 1280 by 720 frame. The owner asked for detection accuracy first and will run on a GPU.

One test frame with about 17 visible cats, counted by eye, gave these results on CPU:

| Setup | Cats found | Time per frame |
|---|---|---|
| yolo11n, full frame at 640 px | 0 | 0.07 s |
| yolo11m, full frame at 1280 px | 6 | 1.4 s |
| yolo11s, 4 by 3 tiles | 10 | 2.0 s |
| yolo11m, 4 by 3 tiles, cat and dog | 16 | 5.9 s |

### Decision
Run `yolo11m.pt` on 4 by 3 tiles with 20 percent overlap, plus one full-frame pass at 1280 px for cats close to the camera. Accept COCO classes cat and dog, and label both as cat. Merge duplicates when IoU exceeds 0.5 or when intersection over the smaller box exceeds 0.7.

### Alternatives
An open-vocabulary detector such as YOLO-World or Grounding DINO. Fine-tuning YOLO on labelled frames from this camera, which would likely be the most accurate option but needs labelling work.

### Consequences
Detection costs 13 model passes per frame. A plush toy or a cat picture can be detected as a cat. The test frame showed none, but long sessions may. Cats inside boxes or behind furniture remain invisible to any detector.

## DR-0006: Cats are the re-identification subject

**Date:** 2026-12-14
**Status:** Accepted, extended by DR-0010
**Related code:** `services/detection.py`, `PipelineConfig.detected_classes`

### Context
The owner linked the Friends of Felines Rescue Center live camera. It shows one room with 15 or more cats and occasionally a staff member.

### Decision
Detect and re-identify cats only. People are ignored.

### Alternatives
Person re-identification with a person-specific model such as OSNet. It does not answer the owner's question of how many cats are in the room.

### Consequences
Switching subject means changing the detected classes and revisiting DR-0001, because the embedding choice depends on the subject.

## DR-0005: Synthetic interleaved video as ground truth

**Date:** 2026-12-14
**Status:** Accepted
**Related code:** `services/test_video.py`, `services/evaluation.py`

### Context
The shelter video has no identity labels. YouTube also refused the download from the development network. A correctness check needs a video where the right answer is known.

### Decision
Build a test video by interleaving clips of four different cats as A, B, C, D, A, B, C. The `make-test-video` command writes a `.truth.json` timeline next to the video. The pipeline scores tracklets with pairwise precision, recall and F1.

### Alternatives
Hand-labelling the real video. This gives a realistic score but needs the video and several hours of labelling.

### Consequences
The test is easy. Each cat returns with the same background, which inflates same-cat similarity. A good score here proves the plumbing, not real-world accuracy.

## DR-0004: VP8 WebM output with mp4v fallback

**Date:** 2026-12-14
**Status:** Accepted
**Related code:** `repositories/video_io.py`, `WRITER_CODECS`

### Context
The HTML report embeds the annotated video. Browsers do not play the mp4v codec. The `opencv-python` wheel has no H.264 encoder without a separately installed OpenH264 library.

### Decision
Write VP8 in WebM first, which every current browser plays. Fall back to mp4v when the VP8 writer cannot open.

### Alternatives
Re-encode with an external ffmpeg binary. This gives H.264 and smaller files but adds a system dependency.

### Consequences
OpenCV prints a harmless `tag 'VP80' is not supported` line. Files are large, about 27 MB for 40 s at 720p and 6 fps. With the fallback, the report shows a note instead of a player.

## DR-0003: Constrained average-linkage clustering with a fixed threshold

**Date:** 2026-12-14
**Status:** Accepted
**Related code:** `services/identity.py`, `cluster_embeddings`, `PipelineConfig.min_merge_similarity`

### Context
The number of cats in the video is unknown. Two cats visible in the same frame are certainly different, and that fact is free information.

### Decision
Merge tracklets greedily by average cosine similarity until no pair reaches `min_merge_similarity`. A pair that shares a frame is never merged, and the constraint carries over to the merged cluster. The default threshold is 0.65.

Measured on the synthetic video with DINOv2 CLS features at 224 px:

| Statistic | Value |
|---|---|
| Lowest same-cat similarity | 0.786 |
| Highest different-cat similarity | 0.557 |

The threshold sits inside that gap, closer to the different-cat side.

### Alternatives
DBSCAN or HDBSCAN cannot express the cannot-link constraint. K-means needs the number of cats in advance.

### Consequences
The threshold is tuned on one easy video. Real footage with similar cats will likely need a different value. The report column `Nearest other cat` exists to make that tuning visible.

## DR-0002: Tracklets end at shot boundaries

**Date:** 2026-12-14
**Status:** Accepted
**Related code:** `services/shot_detection.py`, `services/tracklets.py`, `tracklet_key`

### Context
ByteTrack links boxes by position and motion. Across a hard cut it can hand a track id from one cat to a different cat in the same screen area. That error would poison the tracklet embedding.

### Decision
Detect hard cuts from the HSV histogram correlation of consecutive sampled frames. A correlation below `shot_cut_threshold` starts a new shot. The tracklet key combines shot index and ByteTrack id, so no tracklet crosses a cut.

### Alternatives
Trust ByteTrack across cuts. Use a learned shot detector such as TransNetV2, which is more accurate but adds a model.

### Consequences
A fast pan or a lighting change can register as a false cut. That only splits a tracklet, and clustering usually rejoins it.

## DR-0001: DINOv2 CLS embeddings without fine-tuning

**Date:** 2026-12-14
**Status:** Accepted
**Related code:** `services/embedding.py`, `CropEmbedder`

### Context
Standard re-id models such as OSNet are trained on people. No pretrained cat re-id model with a clear licence was found. The demo runs on CPU and has no labelled cat data for training.

### Decision
Use `vit_small_patch14_dinov2.lvd142m` from timm at 224 px. The CLS token of each crop is L2-normalised, and a tracklet takes the normalised mean of its crops.

Separation between the lowest same-cat and the highest different-cat similarity on the synthetic video:

| Variant | Gap |
|---|---|
| CLS token, 224 px | 0.229 |
| CLS token, 336 px | 0.266 |
| Mean patch token, 224 px | 0.134 |
| CLS and mean patch concatenated, 224 px | 0.183 |

### Alternatives
CLS at 336 px separates slightly better but costs about 2.25 times the compute. CLIP image features were not measured.

### Consequences
Crops include background, and DINOv2 encodes it. Same-place reappearances therefore look more similar than they should. Masking the background with a segmentation model is the next step if real footage shows this problem.
