# DEX-AR

### [Explainability for Autoregressive Vision-Language Models](https://walidbousselham.com/)

_[Walid Bousselham](https://walidbousselham.com/)<sup>1</sup>, [Angie Boggust](http://angieboggust.com/)<sup>2</sup>, [Hendrik Strobelt](http://hendrik.strobelt.com/)<sup>3,4</sup> and [Hilde Kuehne](https://hildekuehne.github.io/)<sup>1,3</sup>_

<sup>1</sup> Tuebingen AI Center & University of Tuebingen,
<sup>2</sup> MIT CSAIL,
<sup>3</sup> MIT-IBM Watson AI Lab,
<sup>4</sup> IBM Research.

<a href="https://arxiv.org/abs/2603.06302"><img src="https://img.shields.io/badge/arXiv-Paper-<color>"></a>
<a href="https://walidbousselham.com/DEX-AR"><img src="https://img.shields.io/badge/Project-Website-red"></a>

DEX-AR is an explainability method for autoregressive Vision-Language Models (VLMs) such as LLaVA. It produces spatial heatmaps that highlight which image regions the model relies on when generating each token of its response.

The method works by:
1. Computing layer-wise gradients of intermediate logits w.r.t. attention maps (logit lens).
2. Applying dynamic head filtering — weighting each attention head by how much it focuses on visual vs. textual tokens.
3. Aggregating per-token heatmaps into a sentence-level explainability map using visual relevance weights.

The following is the code for a wrapper around [HuggingFace Transformers](https://github.com/huggingface/transformers) LLaVA models to equip them with DEX-AR.


## :hammer: Installation

`dexar_torch` can be installed via pip:
```bash
pip install -e .
```

Or directly:
```bash
pip install dexar_torch
```

## :rocket: Demo

Run [`playground.py`](./playground.py) for a usage example:
```bash
python playground.py
```

## :computer: Usage

### Basic Example

```python
from PIL import Image
from dexar import DexarWrapper, visualize

# --- Load model ---
model = DexarWrapper.from_pretrained("llava-hf/llava-1.5-7b-hf", device="cuda")

# --- Load image ---
image = Image.open("./assets/cat_and_dog.jpg").convert("RGB").resize(336, 336)

# --- Compute DEX-AR ---
result = model.compute_dexar(
    image=image,
    target_sentence="The image features a dog and a cat sitting together in a grassy field",
    prompt="USER: <image>\nDescribe the image. ASSISTANT:",
)

# --- Visualize sentence-level heatmap ---
visualize(image=image, heatmap=result.sentence_heatmap, title="Sentence heatmap")
```

### Outputs

`compute_dexar` returns a `DexarResult` with:

| Attribute | Shape | Description |
|---|---|---|
| `per_token_heatmaps` | `[T, H, W]` | Filtered per-token heatmaps (head filtering applied, Eq. 5) |
| `per_token_heatmaps_unfiltered` | `[T, H, W]` | Unfiltered per-token heatmaps (plain sum over heads/layers) |
| `token_weights` | `[T]` | Visual relevance weights per token (Eq. 6) |
| `sentence_heatmap` | `[H, W]` | Filtered sentence-level heatmap (Eq. 6) |
| `sentence_heatmap_unfiltered` | `[H, W]` | Unfiltered sentence-level heatmap |
| `tokens` | `list[str]` | Decoded token strings |

### Per-Token Visualization

```python
from dexar import visualize_multi
import torch.nn.functional as F

# Upscale heatmaps for visualization
per_token = F.interpolate(
    result.per_token_heatmaps[None], scale_factor=14, mode="bilinear"
)[0]
visualize_multi(image=image, heatmaps=per_token, tokens=result.tokens)
```

### Supported Models

| Model | HuggingFace ID |
|---|---|
| LLaVA-1.5-7B | `llava-hf/llava-1.5-7b-hf` |
| BakLLaVA | `llava-hf/bakLlava-v1-hf` |

### Parameters

- **`layer_index`** (default: `-10`): Starting depth for gradient computation. Negative values count from the last layer.
- **`prompt`**: Prompt template with `<image>` placeholder for the visual input.

## :star: Acknowledgement

This code is built as a wrapper around [HuggingFace Transformers](https://github.com/huggingface/transformers). This project also takes inspiration from [LeGrad](https://github.com/WalBouss/LeGrad).

## :books: Citation

If you find this repository useful, please consider citing our work :pencil: and giving a star :star2: :
```
@article{bousselham2026dexar,
  author    = {Bousselham, Walid and Boggust, Angie and Strobelt, Hendrik and Kuehne, Hilde},
  title     = {DEX-AR: A Dynamic Explainability Method for Autoregressive Vision-Language Models},
  journal   = {arXiv preprint arXiv:2603.06302},
  year      = {2026},
}
```

---

## Full PascalVOC evaluation with the rank prefilter

This fork adds a reproduction harness for the paper's PascalVOC segmentation
protocol, extends the wrapper to Qwen3-VL, GLM-4.6V and the LLaVA-OneVision
family, and adds one optional change to Eq. 5.

### The rank prefilter

Eq. 5 scores an attention head by `topk_norm(., k=1)` — its single tallest
image cell. A head whose map is one isolated spike therefore scores as highly as
a head that has found the object. The prefilter replaces each per-(token, layer,
head) image map by the **k-th order statistic of each cell's 3×3
neighbourhood** before Eq. 5 sees it, which an isolated cell cannot survive (its
neighbourhood holds 8 small values) but a coherent region can. `S_img` is then
rescaled per (token, layer) by
`median_heads(S_img_orig) / median_heads(S_img_filt)`, because `S_text` lives on
the 1-D token sequence and receives no matching operation — without the rescale
the subtraction in Eq. 5 compares a filtered quantity against an unfiltered one.

Eq. 5 and Eq. 6 are otherwise unmodified. It is off by default: with no
`map_filter` this is DEX-AR exactly as published.

```python
out = wrapper.compute_dexar(image, prompt=prompt, map_filter="rank:2")
```

`rank:0` is erosion, `rank:4` the median, `rank:8` dilation. `rank:1` and
`rank:2` are the useful settings; above the median the maps collapse back to
chance. `rank:k:noscale` ablates the `S_img` rescale.

### Environments

The models do not share a transformers version, and neither version runs all of
them. Two conda envs, both Python 3.10 and torch 2.13.0+cu130:

| env | transformers | models |
|---|---|---|
| `dexar` | 4.57.6 | LLaVA-1.5, BakLLaVA, Qwen3-VL, **LLaVA-OneVision-1.5** |
| `dexar-tf5` | 5.15.1 | **GLM-4.6V-Flash**, **LLaVA-OneVision-2** |

Why each model is pinned where it is:

- **GLM-4.6V-Flash** — its config targets transformers 5 and omits
  `rope_scaling`, so it cannot load on 4.57.
- **LLaVA-OneVision-2** — needs transformers 5; its encoder dereferences
  `patch_positions`, which the 4.x path does not pass through.
- **LLaVA-OneVision-1.5** — ships transformers-4 modeling code. Transformers 5
  dropped the `'default'` key from `ROPE_INIT_FUNCTIONS`, which its
  `RotaryEmbedding` indexes unconditionally, so it must stay on 4.57.
- **Qwen3-VL / LLaVA-1.5** — run on either; the two envs were verified to give
  identical VOC metrics on BakLLaVA.

```bash
conda create -n dexar     python=3.10 && conda activate dexar
pip install -e . && pip install "transformers==4.57.6" accelerate

conda create -n dexar-tf5 python=3.10 && conda activate dexar-tf5
pip install -e . && pip install "transformers==5.15.1" accelerate
```

`attn_implementation="eager"` is required and is set by the wrapper: the fused
attention kernels never materialise the probability matrix DEX-AR
differentiates through.

### Data

PascalVOC 2012 (the `val` segmentation split, 1449 images). Point `VOC_ROOT` at
the directory holding `ImageSets/`, `JPEGImages/` and `SegmentationClass/`:

```bash
export VOC_ROOT=/path/to/VOCdevkit/VOC2012
```

No path in this repo is hardcoded. `DEXAR_REPO` overrides the repo root if a
script is run from elsewhere; every other setting is an environment variable.

### Running one evaluation

```bash
MODEL=Qwen/Qwen3-VL-8B-Instruct \
IMG_SIZE=native \        # or a pixel count, e.g. 336 for LLaVA-1.5
LAYER_INDEX=0 \          # 0 = all layers, the paper's Eq. 5
MAP_FILTER=rank:2 \      # omit for DEX-AR as published
LIMIT=0 \                # 0 = the whole val split; use 2 for a smoke test
TAG_SUFFIX=_full1449 \
  python experiments/eval_masks.py
```

Results land in `results/<tag>/` as `metrics.txt` and `per_image.json`. The
protocol is the paper's: the model **free-runs** from "Classify the image."
(segmentation is not teacher-forced), ground truth is the union of every object
present, soft-IoU is threshold-free, IoU takes the best of 20 thresholds, and
EPG is `SAM/SA`. All metrics ×100.

Other knobs: `DROP_DELTA=1` sets the Eq. 6 token weights `δᵗ` to 1 (keep it off
— dropping `δᵗ` costs SNR), `TEXT_SET` selects the `S_text` token set
(`all_non_image` is the published one), `MAX_NEW_TOKENS`, `N_THRESH`, `PROMPT`,
`RESULTS_DIR`.

### Running the full sweep

One Slurm job per (model, arm); each smoke-tests on 2 images before committing
to the split. Edit the `#SBATCH` partition line for your cluster.

```bash
mkdir -p logs
export VOC_ROOT=/path/to/VOCdevkit/VOC2012
for spec in \
  "Qwen/Qwen3-VL-8B-Instruct                     dexar     native qwen3vl" \
  "lmms-lab/LLaVA-OneVision-1.5-8B-Instruct      dexar     native ov15"    \
  "lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct dexar-tf5 native ov2"    \
  "zai-org/GLM-4.6V-Flash                        dexar-tf5 native glm"     ; do
  set -- $spec
  for ARM in baseline rank2; do
    sbatch --job-name="voc-$4-$ARM" \
      --export=ALL,MODEL=$1,ENV=$2,IMG_SIZE=$3,ARM=$ARM slurm/voc_full.sbatch
  done
done
```

`ARM=baseline` is DEX-AR as published; `ARM=rank2` / `ARM=rank1` set the
prefilter. Run both — a prefilter number is only readable against the
as-published number **on the same images**, since every one of these metrics
moves with object area.

### Reading the results

```bash
python experiments/voc_nulls.py     # chance lines for this split (CPU, ~10 min)
python experiments/voc_table.py     # the cross-model table
python experiments/compare_arms.py <baseline_dir> <arm_dir>   # paired stats
```

`voc_nulls.py` matters. On the 1449-image split a **random smooth map** scores
soft-IoU 18.41 / IoU 25.46 / EPG 25.24 / SNR −0.01, and a **uniform map** scores
25.24 on all three of the paper's metrics. Soft-IoU and EPG both rise with
object area, so neither separates signal from noise on its own; quote every
number against these lines, and prefer SNR, which is the only one of the four
with a defined zero. `compare_arms.py` reports per-image paired differences, a
bootstrap CI, a sign-flip permutation p, and the gain split by object area — an
intervention that merely spreads map mass shows a gain that grows with area.
