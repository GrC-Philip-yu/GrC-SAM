# GrC-SAM2 Research Demo

Explore benchmark masks and recorded three-way decisions from GrC-SAM2, built on
the frozen SAM 2.1 backbone. Open `index.html` in a modern browser with the complete
`demo/` folder alongside it. For local HTTP access and PNG downloads, run
`python -m http.server 8000 --directory docs` from the repository root, then visit
<http://localhost:8000/demo/>.

## Explore

- Select among eight COCO2017, PASCAL VOC 2012, and BIG examples, including a degraded case.
- Drag the initial/refined comparison, toggle masks, and switch object/full-image fit.
- Inspect correct/incorrect ADD and REMOVE changes against ground truth.
- Explore recorded Root/Child Accept, Revise, and Defer supports by level, with hover details and playback.
- Download the current view as PNG or the example evidence as JSON.
- Browse the architecture and full-split benchmark tables.

Per-instance IoUs use native-resolution evaluation masks. BIG pixel-change counts
use the labelled exported preview grid. `provenance.json` records dataset-relative
sample identifiers, metrics, image dimensions, counts, and decision traces. Missing
traces are marked unavailable. Per-sample lambda values are unrecorded in the source
metadata; benchmark operating points appear separately in Benchmarks.

## Reviewer documents

- [One-page demo guide](GrC_SAM2_Demo_Guide.pdf)
- [Manuscript with supplementary material](assets/paper.pdf)
- [Separate supplementary material](assets/supplementary.pdf)

## GitHub Pages and checks

In repository **Settings > Pages**, choose **Deploy from a branch**, **main**, and
**/docs**. Once deployment completes, the demo is served at
<https://grc-philip-yu.github.io/GrC-SAM/demo/>.

Run `node docs/demo/tests/smoke.cjs` from the repository root to check the
interactions using a CPU DOM/canvas stand-in. Results are written to `TEST_RESULTS.json`.

## Licenses and data attribution

Examples are attributed to COCO2017, PASCAL VOC 2012, and BIG through their dataset
and sample identifiers. Dataset images retain their original licensing terms.
Lucide icons use the ISC license; Inter uses the SIL Open Font License.
See [third-party notices](THIRD_PARTY_NOTICES.md) and the bundled license files.
