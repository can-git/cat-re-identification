# TODO

**Status:** Active
**Last reviewed:** 2026-12-14
**Owner:** Can Yılmaz

Priority order. Owners and targets are initial placeholders until the team assigns them.

| # | Item | Owner | Target |
|---|---|---|---|
| 1 | Run `cat-reid live` on the home GPU machine and note the frames per second. | Can Yılmaz | 2026-12-16 |
| 2 | Label identities in 2 to 3 minutes of the shelter camera and measure pairwise F1. | Can Yılmaz | 2026-12-23 |
| 3 | Re-tune `min_merge_similarity` on that labelled clip. Update DR-0003. | Can Yılmaz | 2026-12-23 |
| 4 | Add ignore regions for the static overlays: logo, QR code and clock. | Can Yılmaz | 2026-12-23 |
| 5 | Test background masking with a segmentation model if lookalike cats get merged. See DR-0001. | Can Yılmaz | 2027-01-08 |
| 6 | Compare CLIP and a cat-specific embedding against DINOv2 on the labelled clip. | Can Yılmaz | 2027-01-08 |
| 7 | Fine-tune YOLO on labelled frames from this camera. See DR-0007. | Can Yılmaz | 2027-01-15 |
| 8 | Measure clustering cost in sessions longer than one hour. See DR-0008. | Can Yılmaz | 2027-01-15 |
| 9 | Draw tracked cats that have no identity yet. The live window counts them in `visible now` but shows no box. | Can Yılmaz | 2026-12-16 |
| 10 | Re-check box merging on the live camera after the tile-edge fix in `merge_boxes`. Piles of cats were drawn as one box before it. | Can Yılmaz | 2026-12-16 |
