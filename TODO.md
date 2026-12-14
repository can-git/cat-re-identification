# TODO

**Status:** Active
**Last reviewed:** 2026-12-14
**Owner:** Can Yılmaz

Priority order. Owners and targets are initial placeholders until the team assigns them.

| # | Item | Owner | Target |
|---|---|---|---|
| 1 | Label identities in 2 to 3 minutes of the shelter camera and measure pairwise F1. | Can Yılmaz | 2026-12-23 |
| 2 | Re-tune `min_merge_similarity` on that labelled clip. Update DR-0003. | Can Yılmaz | 2026-12-23 |
| 3 | Add ignore regions for the static overlays: logo, QR code and clock. | Can Yılmaz | 2026-12-23 |
| 4 | Test background masking with a segmentation model if lookalike cats get merged. See DR-0001. | Can Yılmaz | 2027-01-08 |
| 5 | Compare CLIP and a cat-specific embedding against DINOv2 on the labelled clip. | Can Yılmaz | 2027-01-08 |
| 6 | Fine-tune YOLO on labelled frames from this camera. See DR-0007. | Can Yılmaz | 2027-01-15 |
| 7 | Measure clustering cost in sessions longer than one hour. See DR-0008. | Can Yılmaz | 2027-01-15 |
| 8 | Draw tracked cats that have no identity yet. The live window counts them in `visible now` but shows no box. | Can Yılmaz | 2026-12-16 |
| 9 | Re-check box merging on the live camera after the tile-edge fix in `merge_boxes`. Piles of cats were drawn as one box before it. | Can Yılmaz | 2026-12-16 |
| 10 | Cut tracklets at face switches in live mode as well. Only video files do it now. See DR-0011. | Can Yılmaz | 2027-01-15 |
| 11 | Improve people seen from behind: 17 of 22 stay uncertain. Try OSNet once it installs on Windows, and seating or shot-reverse-shot reasoning. See DR-0012. | Can Yılmaz | 2027-01-15 |
| 12 | Make `--truth` able to skip pairs across eras, for clips that mix old and new footage of the same people. | Can Yılmaz | 2027-01-15 |
