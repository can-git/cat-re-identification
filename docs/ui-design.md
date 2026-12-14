# UI design

**Status:** Active
**Last reviewed:** 2026-12-14
**Owner:** Can Yılmaz

The only interface is the generated `report.html`. Tokens are declared in `src/cat_reid/templates/tokens.css` and follow the workspace UI conventions unchanged. The brand group keeps the workspace default.

## State mapping

| Element | Step | Text shown next to it |
|---|---|---|
| Input badge, synthetic video | `warning` | Synthetic test video with ground truth. Not real shelter footage. |
| Input badge, real video | `neutral` | Real footage. No ground truth. |
| Evaluation badge, F1 at 0.9 or above | `success` | Matches ground truth |
| Evaluation badge, F1 below 0.9 | `warning` | Partial match |

## Identity markers

Each cat gets a categorical colour for its box in the video and its row in the gallery. These colours mark which cat, not a system state. They are declared once in `src/cat_reid/services/palette.py` as RGB values because the OpenCV overlay needs them as numbers. A marker is always drawn next to the label `Cat N`. Colours repeat after eight cats, and the label keeps identities distinct.

## Layout

The primary box states how many cats were identified and links to the annotated video. Inputs and settings sit in the left column. The video, the gallery and the tracklet table sit in the right column. The tracklet table scrolls horizontally inside its card, and its cells never wrap.
