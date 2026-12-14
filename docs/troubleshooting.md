# Troubleshooting

**Status:** Active
**Last reviewed:** 2026-12-14
**Owner:** Can Yılmaz

Every error the CLI prints has the form `ERROR <ErrorType>: <message>` and exits with code 1.

## YouTube asks to confirm you are not a bot

### Symptom
`download` fails with `DownloadError` and the message contains `Sign in to confirm you're not a bot` or `HTTP Error 429`.

### First check
Whether the same URL plays in a browser on the same machine.

### Cause
YouTube throttles anonymous automated clients on some networks. Corporate and cloud IP addresses hit this most often.

### Fix
Pass the browser that holds a YouTube session. Alternatively download the file by hand and put it in `data/`.

```powershell
.\.venv\Scripts\cat-reid.exe download --url "<url>" --cookies-from-browser edge
```

### Verification
A file named `<video id>.mp4` appears in `data/`.

## Live stream stops or does not open

### Symptom
`StreamError: OpenCV cannot open the live stream URL`, `StreamError: the live stream ended or dropped` or `StreamError: no new frame within 30 s`.

### First check
Whether the stream plays in a browser right now.

### Cause
The broadcast is offline, the network dropped, or the resolved stream URL expired. YouTube stream URLs expire after a few hours.

### Fix
Start `cat-reid live` again. Every start resolves a fresh URL. The report of the interrupted session is still written.

### Verification
The log shows `live stream resolved` followed by `visible now` lines.

## No cats are detected or many are missed

### Symptom
The live window shows `visible now: 0` or far fewer boxes than cats on screen.

### First check
Whether the run uses the defaults `--detector yolo11m.pt --tiles 4x3`.

### Cause
Cats on a wide camera are too small for a single full-frame pass. See DR-0007.

### Fix
Keep tiling on. On a GPU try a larger model or more tiles.

```powershell
cat-reid live --detector yolo11x.pt --tiles 5x4
```

### Verification
The boxes in the window cover the visible cats.

## Video file cannot be opened

### Symptom
`VideoOpenError: video file not found` or `VideoOpenError: OpenCV cannot decode video`.

### First check
Whether the path in `--video` exists relative to the current directory.

### Cause
A wrong path, or a codec missing from the OpenCV build. AV1 is the usual missing codec.

### Fix
Correct the path. For a codec problem, convert the file to H.264 MP4 with any video converter.

### Verification
The run logs a line starting with `video` that shows fps and resolution.

## Output video cannot be written

### Symptom
`VideoWriteError: no codec in ... could open`.

### First check
Whether the output directory is writable.

### Cause
Neither VP8 nor mp4v is available in the installed OpenCV build, or the directory is read-only.

### Fix
Reinstall `opencv-python` from PyPI, or pass a writable `--out` directory.

### Verification
`annotated.webm` or `annotated.mp4` appears in the output directory.

## Model weights cannot be loaded

### Symptom
`ModelLoadError: cannot load detector weights` or `ModelLoadError: cannot load embedding model`.

### First check
Whether the machine reaches `github.com` and `huggingface.co`.

### Cause
The first run downloads weights. A proxy or firewall that blocks either host stops the download.

### Fix
Allow both hosts, or copy `yolo11n.pt` into the working directory and the timm weights into the Hugging Face cache by hand.

### Verification
The log shows `Loading pretrained weights from Hugging Face hub` followed by the clustering result.

## Ground truth or segment spec is rejected

### Symptom
`GroundTruthError: segment must be path:start:duration:label` or `GroundTruthError: cannot read ground truth file`.

### First check
Whether each `--segment` has exactly four colon-separated parts after the path.

### Cause
A missing field, a non-numeric time, or a JSON file without a `segments` list.

### Fix
Use the form `data/clip.webm:0:6:label`. Regenerate the truth file with `make-test-video`.

### Verification
`make-test-video` logs the paths of the video and the truth file.

## A setting is rejected

### Symptom
`ConfigError: <key> must be ...`.

### First check
The valid range for that key in the README configuration table.

### Cause
A CLI flag or config value outside its range.

### Fix
Pass a value inside the range.

### Verification
The run proceeds to the `video` log line.

## OpenCV prints "tag 'VP80' is not supported"

### Symptom
The line `OpenCV: FFMPEG: tag 0x30385056/'VP80' is not supported with codec id 139` appears during a run.

### First check
Whether `annotated.webm` exists and plays in a browser.

### Cause
FFmpeg reports that the FourCC tag differs from the WebM container's own tag. It still selects the VP8 encoder. See DR-0004.

### Fix
No action is needed.

### Verification
The video plays inside `report.html`.

## Face models run on the CPU

### Symptom
A `person` run logs `face models fell back to the CPU`, or `face models buffalo_l on CPUExecutionProvider`. onnxruntime may also print `Failed to load cudart64_13.dll`.

### First check
Which CUDA version each library was built for.

```powershell
.\.venv\Scripts\python.exe -c "import torch, onnxruntime; print(torch.version.cuda, onnxruntime.__version__, onnxruntime.get_available_providers())"
```

### Cause
`onnxruntime-gpu` finds the CUDA libraries that the torch wheel ships. The two must be built for the same CUDA major version. `onnxruntime-gpu` 1.32 needs CUDA 13. The CPU package `onnxruntime`, which InsightFace pulls in, also hides the GPU build when both are installed.

### Fix
Install the torch build for the CUDA version of `onnxruntime-gpu`, and keep only the GPU build of onnxruntime.

```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip uninstall -y onnxruntime
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps onnxruntime-gpu
```

### Verification
The log of the next run shows `face models buffalo_l on CUDAExecutionProvider`.

## Face recognition is not installed

### Symptom
`ModelLoadError: face recognition needs InsightFace` on a run with `--classes person`.

### Cause
Faces are on by default for people, and InsightFace is an optional dependency.

### Fix
Install it with `pip install -e ".[faces]"`, then apply the previous section on a GPU machine. Pass `--no-faces` to run on whole-body appearance only.

### Verification
The run logs `face models buffalo_l on ...`.
