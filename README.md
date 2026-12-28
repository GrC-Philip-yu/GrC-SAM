# GrC-SAM2

**GrC-SAM2: Granularity-Driven Sequential Three-Way Decisions for SAM Mask Refinement**

## Interactive Demo

The [saved-result explorer](docs/demo/) provides interactive initial/final mask
comparisons, pixel changes, and recorded three-way decisions. It does not run
live inference. See the [one-page reviewer guide](docs/demo/GrC_SAM2_Demo_Guide.pdf),
[manuscript](docs/demo/assets/paper.pdf), and
[supplementary material](docs/demo/assets/supplementary.pdf).

The public model name is **GrC-SAM2**. The existing repository URL and `grc_sam`
package name remain unchanged so links, imports, and checkpoints stay compatible.

Granular three-way process control for prompt-free mask refinement using a frozen
SAM 2.1 Hiera-Large backbone, native 64x64 RGB/current/initial-mask child detail,
parent-anchored residual evidence, local refinement memory, and residual-risk control.
Accept keeps a region; repair edits directional evidence; defer evaluates children.
Training uses a straight-through soft risk surrogate; inference uses feasible minimum risk.

This private research repository accompanies an IEEE TIP manuscript. Bibliographic
details and the final citation will be added after publication; no publication is claimed.

## Setup

Use Python 3.10 and install PyTorch with the CUDA build appropriate for your GPU.
Install the official SAM 2 repository separately (validated source revision
`2b90b9f5ceec907a1c18123530e92e794ad901a4`), then `pip install -r requirements.txt`.
The frozen backbone is loaded strictly from its external checkpoint. Dataset and model
weights are not distributed under this repository's MIT license; their licenses apply.
The validated environment uses CUDA 12.1, PyTorch 2.5.1, and SAM 2.1 Hiera-Large.

Keep weights outside this source tree: `SAM2_CHECKPOINT` points to the SAM 2.1
weights; `--checkpoint` points to a trained GrC-SAM2 checkpoint. Existing checkpoint
filenames can be used unchanged. Parameter keys are preserved and loaded strictly.
The COCO/VOC/BIG YAML files lock compute-risk scales and removal-logit shifts.

## Commands

```bash
export SAM2_CHECKPOINT=/path/to/sam2.1_hiera_large.pt
python tests/test_smoke.py
python tools/infer.py --config configs/coco2017.yaml --checkpoint /path/to/refiner.pt --image image.jpg --initial-mask initial.png --output-dir outputs/infer
python tools/eval.py --config configs/coco2017.yaml --checkpoint /path/to/refiner.pt --manifest /path/to/test_manifest.json --variant Full --output outputs/eval.json
python tools/train_phase_a.py --config configs/coco2017.yaml --checkpoint /path/to/refiner.pt --train-manifest train.json --val-manifest val.json --output-dir outputs/localizer
python tools/train_phase_b.py --config configs/coco2017.yaml --checkpoint /path/to/refiner.pt --train-manifest train.json --val-manifest val.json --output-dir outputs/refiner
```

Phase A supports checkpoint warm starts, localization training, and held-out directional
threshold calibration. Phase B freezes localization and trains evidence, memory, child
detail, and residual risk with the locked loss equations. It also supports domain adaptation.
Use a trained full-model initialization for the supplied Phase A warm-start command.

Manifests contain an `instances` list of `id`, `image`, `init_mask`, and `gt_mask`;
paths may be absolute or relative to the manifest. Training also accepts `npz` with
`initial` and `gt` arrays. Inference requires an initial object mask from an external
generator, without interactive point or box prompts; it does not discover objects.

Evaluation supports Full, B2, entropy B3, A1 through A9, alternate-generator manifests,
and `--neighbor-wake K`. Reports include IoU, boundary IoU, positive success ratio,
degradation rate, process counts, latency, and operation-count estimates.
ECE and locator calibration utilities are provided separately. The child boundary
band receives total weight three, alongside mask, evidence, risk, and residual penalties.

Tests cover imports, configs, strict checkpoint loading when externally provided,
parent-anchor zero-initialization, disjoint ownership, and the conditional-risk identity.
GPU evaluation requires SAM 2; CPU unit tests do not load backbone weights.
