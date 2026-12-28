# GrC-SAM2 Research Demo

Open `index.html` in a modern browser. No server, account, GPU, model weights,
package installation, or network access is required for the example explorer.

This is a **saved-result research demo**, not an online inference endpoint.
It does not accept arbitrary uploads or simulate model predictions. The upstream
SAM 2 video demo under `grc-sam/demo` is unrelated and remains unchanged.

## Reviewer documents

- [One-page demo guide](GrC_SAM2_Demo_Guide.pdf)
- [Manuscript with supplementary material](assets/paper.pdf)
- [Separate supplementary material](assets/supplementary.pdf)

The public model name is **GrC-SAM2**. The existing GitHub repository URL and
`grc_sam` Python package name are retained for compatibility.

## Included interactions

- Dataset/sample selection, including a degraded example.
- Draggable initial/final mask comparison, overlay toggle, object/full-image fit.
- Correct/incorrect ADD and REMOVE endpoint changes, evaluated post hoc using GT.
- Saved Root/Child A/R/D support footprints by level, with hover provenance.
- Playback of recorded decision levels, not reconstructed intermediate masks.
- Current-view PNG and per-example JSON downloads.
- Manuscript architecture, benchmark tables, paper PDF, and repository links.

## Evidence and limits

Examples come from the existing paper figure bundle:
`artifacts/grc_sam_p1_optionb_20261226/vis_bundle`.
`provenance.json` contains the exact source directories, saved metrics, exported
image sizes, native trace dimensions, counts, and original decision records.
Missing traces are displayed as unavailable; actions are never inferred from
endpoint masks. BIG display images are downsampled exports; its IoUs use saved
metadata and pixel-change counts use the explicitly labelled preview grid.
Case-selection is illustrative, not a random evaluation set. Summary benchmark
metrics come from the current `IEEE/grc-sam-ieee.tex`, not the selected examples.
The qualitative-run operating point is not claimed to equal the main-table point.

## Deployment and checks

For GitHub Pages, select **Deploy from a branch**, branch **main**, folder **/docs**
in repository Settings > Pages. The expected demo URL uses the existing repository
address: https://grc-philip-yu.github.io/GrC-SAM/demo/ . Uploading these files alone
does not activate hosting.

Run `node docs/demo/tests/smoke.cjs` from the repository root for the CPU interaction
checks. These checks use a mock DOM/canvas, not a real-browser visual test.
Some browsers restrict PNG export for `file://` pages; a local HTTP server avoids
that browser restriction. No inference service or GPU is required.

The icon bundle is Lucide (ISC license); the bundled Inter font is retained from
the existing SAM 2 demo. Dataset images retain their original licensing terms;
review dataset redistribution terms before publishing the example assets publicly.
