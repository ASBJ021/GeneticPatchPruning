# Genetic Patch Pruning (GPP)

![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-CLIP%20ViT--B%2F16-ee4c2c) ![Status](https://img.shields.io/badge/status-master's%20thesis-lightgrey)

**Making CLIP's Vision Transformer cheaper by deciding which image patches it actually needs.**

A CLIP ViT-B/16 turns a 224×224 image into 196 patch tokens (14×14 grid), and the cost of self-attention grows with the number of tokens. GPP uses a **genetic algorithm (GA)** to find small subsets of patches that still let CLIP classify the image correctly, then **distills** those GA decisions into a tiny **patch selector** network. At inference the selector picks the patches in one forward pass, so there is no search at test time. CLIP then runs on roughly half of the tokens.

Master's thesis project, Akash Bhansali (thesis slides list the author as Akashkumar Jain, **TODO: confirm**), FAU Erlangen-Nürnberg / UTN.

## Contents

1. [Motivation](#motivation)
2. [Method](#method)
3. [Repository structure](#repository-structure)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Results](#results)
7. [Reproducing the results](#reproducing-the-results)
8. [Limitations and future work](#limitations-and-future-work)
9. [Citation and license](#citation-and-license)

---

## Motivation

Vision-language models such as CLIP are expensive: high inference latency, large runtime memory, and heavy cost to fine-tune. Much of that cost comes from the ViT image encoder, which processes every patch even though many (sky, background, uniform texture) carry little class information.

Existing token-reduction work either merges tokens inside the transformer (ToMe), drops a fixed number of patches (PreViT-style), or prunes tokens layer by layer (EViT). The question this project asks:

> *Can we make a Vision Transformer cheaper by dynamically reducing the number of image patches, with the amount and location chosen per image?*

The search space is the obstacle. Choosing a subset of 196 patches is combinatorial (for example C(196, 98) ≈ 10^58 subsets), so brute force is impossible. GPP searches it with a GA offline, and learns a fast selector from the results.

## Method

![Overall architecture](assets/architecture_pipeline.png)

*Inference pipeline: image → patches → **Patch Selector** → selected patches → CLIP ViT → image embedding → cosine similarity with the text embeddings → logits.*

The idea started as this sketch: patchify, let a GA pick patches, check CLIP's prediction against the ground truth, and repeat if it is wrong.

<img src="assets/architecture_sketch.jpeg" alt="Original whiteboard sketch of the GA loop" width="600">

The pipeline has three stages.

### 1. Genetic algorithm (offline data collection)

For each image the GA evolves candidate sets of patches to keep. Each individual is a set of patch indices, and the fitness of a set combines two signals computed by running CLIP with the other patches masked out:

| Term | What it measures |
|------|------------------|
| **Confidence score** | How confident CLIP is in the target class using only the kept patches (cosine similarity to the text embeddings). |
| **Feature-preservation score** | Cosine similarity between the CLS embedding of the masked image and of the original full image. |
| **Keep penalty** | Optional pressure towards fewer patches (`keep_penalty`). With `optimize_keep: true` the GA also searches the keep ratio between `min_keep_pct` and `max_keep_pct`. |

`fitness = 0.4 · confidence + 0.6 · feature_preservation` by default (`gpp/genetic_algo/scoring.py`), minus the keep penalty. GA defaults (`gpp/genetic_algo/ga.py`): population 20, 30 generations, mutation rate 0.1, with selection, crossover and mutation on patch-index sets.

The best set per image is saved as one JSONL record:

```json
{"image_id": 0, "pred": 91, "gt": 91, "selected_indices": [0, 2, 3, 5, "..."], "keep_count": 94, "keep_pct": 0.48}
```

The two score distributions below come from the collected GA data and show why both signals are useful. Confidence is concentrated in a narrow band, while feature preservation is spread widely and carries more information to rank candidate subsets.

<p>
  <img src="assets/conf_vs_fp.png" alt="Confidence score vs feature preservation score distributions" width="560">
  <img src="assets/kl_div.png" alt="KL divergence distribution between full and masked logits" width="330">
</p>

*Left: confidence score (about 0.00105–0.00120) vs. feature-preservation score (centered near 0.8). Right: KL divergence between the full-image and masked-image class distributions, which stays small (mostly below 4·10⁻⁴), so the selected subsets preserve CLIP's output distribution closely.*

### 2. Patch selector (distillation)

A small network takes the patch embeddings and outputs a keep-probability for each of the 196 patches. The main model is `PatchSelector` in `gpp/model/model.py`: a per-patch linear embedding, MLP-Mixer blocks (token mixing and channel mixing), adaptive pooling and a classifier head. Other variants (`LightweightPatchSelector`, `SimplePatchSelector`, `PatchSelectorWithSoftmax`, `PatchSelectorResBlock`, …) are in the same file and selected with the `mlp:` config key.

It is trained on the GA annotations with a combined loss (`weights:` block in the training config):

| Loss | Purpose |
|------|---------|
| BCE (with logits) | Match the GA's keep/drop decision per patch. |
| Dice | Match the set overlap, robust to class imbalance. |
| Count | Match the number of patches the GA kept. |
| Fitness (differentiable) | Reward selections that CLIP itself scores highly (`conf` / `feat` weights). |

### 3. Adaptive selection at inference

Selector scores are turned into a hard keep-set by one of two modes (`selection.mode`):

| Mode | Behaviour |
|------|-----------|
| `adaptive_topk` | Chooses how many patches to keep per image from the scores, bounded by `min_keep_tokens` / `max_keep_tokens`. |
| `otsu` | Thresholds the scores with Otsu's method. |

CLIP's ViT then runs on only the kept tokens.

## Repository structure

```text
.
├── assets/                          # images used in this README
├── config/                          # YAML configs for every stage
│   ├── data_colletion.yaml          #   GA data collection (single process)
│   ├── p_data_collection.yaml       #   GA data collection (parallel / multi-GPU)
│   ├── training_config_ga_distill.yaml   # selector distillation (current)
│   ├── benchmark_ga_distill.yaml    #   evaluation vs. CLIP (current)
│   ├── benchmark.yaml, training_config.yaml, config.yaml   # older pipeline
│   └── cmd.txt                      #   example multi-dataset benchmark command
├── gpp/
│   ├── genetic_algo/                # GA (ga.py), fitness (scoring.py), runners, stats
│   ├── data_collection/             # genetic_patch_pruning.py (single), parallel_gpp.py (multi-GPU)
│   ├── dataset/                     # dataset classes and loaders
│   ├── model/                       # CLIP helpers (clip_model.py), patch selectors (model.py)
│   ├── train/                       # ga_distill_train.py (current); p_train, train, new_train, adaptive_train (older)
│   ├── eval/                        # benchmarks, baselines, patch-overlap comparison
│   └── utils/                       # patchify and visualisation helpers
├── job_files/                       # SLURM job scripts (HPC)
├── merge_jsonl.py                   # merge and de-duplicate annotation shards
├── sample_jsonl_per_class.py        # sample N annotations per class
├── requirement.txt                  # minimal dependencies
└── full_requirements.txt, all_req.txt   # fuller dependency lists
```

`ga_distill_train.py` and `benchmark_ga_distill_multi.py` / `eval_ga_distill.py` are the current pipeline. The other scripts are earlier experiments kept for reference.

## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirement.txt            # minimal
# pip install -r full_requirements.txt    # broader set used for benchmarks
```

The dependencies include `torch`, `torchvision`, OpenAI CLIP (installed from GitHub), `timm`, `datasets`, `pyyaml`, `matplotlib`, `scikit-learn` and `tqdm`. CLIP ViT-B/16 weights are downloaded automatically on first use (`model_id: "ViT-B/16"`).

**Hardware.** A CUDA GPU is needed for realistic runs. GA data collection is the expensive step (many CLIP forward passes per image). `parallel_gpp.py` shards the dataset across ranks via SLURM, and `job_files/parallel_data_collection.job` shows an 8×A40 run. Selector training and evaluation run on a single GPU.

**Data.** The experiments use ImageNet-1k (`ILSVRC/imagenet-1k`, Hugging Face format, local copy via `use_local_data: true` or downloaded via `datasets`). Benchmarking pulls the other datasets from the Hugging Face Hub (see [Results](#cross-dataset-zero-shot-benchmark)).

> **Paths.** The YAML files contain absolute paths from the author's cluster (`data_dir`, `cache_dir`, checkpoint and annotation paths). Edit them before running. Some older scripts also hard-code a config path: `parallel_gpp.py` (line 25) and `random_benchmark.py` / `benchmark.py` (`cfg_path`). Check those too.

## Usage

Run everything from the repository root.

### 1. Collect GA annotations

Configure `config/data_colletion.yaml`. The main keys are listed below.

| Key | Meaning |
|-----|---------|
| `dataset_name`, `data_dir`, `use_local_data`, `split` | Which images to process. |
| `num_samples` | Number of images (`0` means all). |
| `optimize_keep` | Let the GA also pick how many patches to keep. |
| `min_keep_pct` / `max_keep_pct` | Bounds on the keep ratio (0.1 / 0.95 in the shipped config). |
| `keep_penalty` | Penalty for keeping more patches (0.3 in the shipped config). |
| `use_clip_labels` | Use CLIP's own prediction as the target instead of the dataset label. |
| `ga_visualization` | Save per-generation GA logs and overlays. |
| `save_path` | Output folder for the JSONL files. |

```bash
python gpp/data_collection/genetic_patch_pruning.py        # reads ./config/data_colletion.yaml

# multi-GPU on SLURM (edit config path in parallel_gpp.py first)
sbatch job_files/parallel_data_collection.job              # runs: srun python gpp/data_collection/parallel_gpp.py

# merge shards, then optionally sample N annotations per class
python merge_jsonl.py "path/to/shards/*.jsonl" -o merged.jsonl
python sample_jsonl_per_class.py merged.jsonl --help       # see options (--samples-per-class, --outputs, ...)
```

### 2. Train the patch selector

Set `annotation_path` in `config/training_config_ga_distill.yaml` to your merged JSONL, then:

```bash
python gpp/train/ga_distill_train.py --config config/training_config_ga_distill.yaml
```

| Key | Meaning (shipped value) |
|-----|------------------------|
| `mlp` | Selector architecture (`PatchSelector`). |
| `mixer_mlp_ratio` | Mixer MLP ratio, a float or a `[min, max]` range sampled per epoch (`[0.5, 1.0]`). |
| `data_split_ratio` | Train, val and test split (`[0.75, 0.24, 0.01]`). |
| `lr`, `lr_scheduler`, `weight_decay`, `selector_dropout` | Optimisation (`1e-5`, cosine, `0.05`, `0.2`). |
| `epochs`, `batch_size`, `seed` | `100`, `32`, `42`. |
| `selection.mode`, `min_keep_tokens`, `max_keep_tokens` | Selection rule used for logging and validation (`adaptive_topk`, `20`, `0`). |
| `weights.{bce_loss,dice_loss,count_loss,fitness_loss}` | Loss weights (all `1.0`). |
| `weights.conf` / `weights.feat` | Confidence and feature weights inside the fitness loss (`0.4` / `0.6`). |
| `keep_penalty` | Keep-ratio penalty in the fitness loss (`0.0`). |
| `resume_training`, `resume_checkpoint_path` | Resume from a checkpoint. |

Checkpoints (`checkpoint_best_{total,bce,dice,count,fitness}.pt` and per-epoch files), `training_log.txt` and a copy of the config are written to `save_dir`. The older scripts (`p_train.py`, `train.py`, `adaptive_train.py`) are not part of the current pipeline.

### 3. Evaluate

Set `gpp_model_checkpoint` in `config/benchmark_ga_distill.yaml`.

```bash
# single dataset (ImageNet-1k by default): accuracy, time, keep %, overlap with GA annotations
python gpp/eval/eval_ga_distill.py --config config/benchmark_ga_distill.yaml

# many datasets, GPP vs. full CLIP, written to JSONL
python gpp/eval/benchmark_ga_distill_multi.py \
  --config config/benchmark_ga_distill.yaml \
  --datasets cifar100 mnist fashion_mnist Caltech101 OxfordPets Flowers102 FGVCAircraft DTD \
  --split test --num_samples 0 --output multi_dataset_results.jsonl

# Otsu selection variant
python gpp/eval/eval_ga_distill_otsu.py --config config/benchmark_ga_distill.yaml

# visual + overlap comparison between selector output and GA annotations
python gpp/eval/patch_compare_ga_distill.py --config config/benchmark_ga_distill.yaml \
  --annotation_path path/to/annotations.jsonl --limit 100 --save_vis
```

`strategies: ["gpp", "clip"]` in the config controls which methods are compared. Metrics are `accuracy`, `avg_inference_time` and `avg_tokens_used`, plus optional per-image time, memory and keep %.

Baselines: `gpp/eval/random_benchmark.py` (random and uniform patch selection at fixed keep ratios, uses `config/benchmark.yaml` with a hard-coded path, see the note above) and `gpp/eval/evaluate_cnn_og.py` / `compare_og_ga.py` (older comparisons).

## Results

All numbers come from this repository's logs (`Model_*/…/eval-res.txt`, `multi_dataset_results.jsonl`, `random-eval.txt`) and the thesis slides. The model is CLIP ViT-B/16 with zero-shot text prompts, evaluated at about 50% of patches kept.

### ImageNet-1k (validation, 50,000 images)

| Method | Patches kept | Top-1 acc. | Time / image |
|--------|-------------:|-----------:|-------------:|
| CLIP ViT-B/16 (full) | 100% | **64.49%** | 0.0351 s |
| Random patches | 50% | 54.50% | 0.0023 s¹ |
| Uniform (grid) patches | 50% | 48.70% | 0.0023 s¹ |
| **GPP selector, GA-distilled** (`adaptive_topk`) | ≈50% | **≈59–60%**² | ≈0.017 s |
| GPP selector, trained on CLIP labels | 50.18% | 60.65% | 0.0085 s |
| GPP selector (CNN), 1k training images | – | 62.52% | 0.0089 s |

¹ Random and uniform runs come from a separate benchmark script (`random-eval.txt`), and their times are not comparable with the GPP and CLIP rows.
² Range over the checkpoints and selector variants in the logs (58.3% to 60.3%, best single run 60.30% at 50.87% keep). Variants with `mixer_mlp_ratio` `[0.5, 1.0]`, `[0.5, 2.0]` and `[0.5, 4.0]` and different fitness/CLS weightings all land within about 1.5 points of each other.

Other methods reported in the thesis for context, not directly comparable because of different weights, training or token-reduction mechanism:

| Method | Notes | Top-1 acc. |
|--------|-------|-----------:|
| ToMe (AugReg ViT-B/16, r=16) | merges tokens inside the transformer, different backbone weights | 82.43% (0.0432 s/img) |
| EViT (original) | 50% keep, different backbone | 78.6% |
| EViT (retrained, 200k) | 50% keep | 58.13% |
| Patch Ranking | 60% keep | 60% |

**Takeaways.** At about half the patches, the learned selector recovers roughly 5 to 6 points over random or uniform selection (≈60% vs 54.5% / 48.7%) and stays about 4.5 points below full CLIP (64.49%). The selector tracks the GA targets closely in size (mean predicted keep 50.8% vs target 49.1%, mean absolute difference about 6.5 tokens out of 196) but only partially in *which* patches (IoU ≈ 0.35, F1 ≈ 0.52, exact match 0%). Many different subsets work equally well, so exact agreement is not expected.

### Cross-dataset zero-shot benchmark

`benchmark_ga_distill_multi.py`, ImageNet-trained selector applied to other datasets with no retraining (`multi_dataset_results.jsonl`):

| Dataset | Split | Keep % | GPP acc. | CLIP acc. | Δ acc. |
|---------|-------|-------:|---------:|----------:|-------:|
| Caltech101 | train | 50.17 | 85.06% | 85.63% | −0.6 |
| OxfordPets | test | 50.12 | 84.93% | 87.41% | −2.5 |
| FGVC Aircraft | test | 48.44 | 32.46% | 32.94% | −0.5 |
| DTD | test | 48.65 | 40.53% | 42.93% | −2.4 |
| CIFAR-100 | test | 49.71 | 59.72% | 67.01% | −7.3 |
| Fashion-MNIST | test | 49.84 | 59.09% | 66.59% | −7.5 |
| MNIST | test | 47.75 | 23.47% | 17.58% | +5.9 |

Roughly half the patches give near-CLIP accuracy on Caltech101, Oxford Pets, FGVC Aircraft and DTD (within 2.5 points). Accuracy falls more on the low-resolution CIFAR-100 and Fashion-MNIST images (about −7 points), which are upsampled to 224 px and have little redundancy to prune. The Flowers102 run (about 1%) is excluded: CLIP itself scores near chance there, which most likely points to a label or prompt mapping problem rather than a real result. Stanford Cars and Food101 failed to load (dataset hub error and a decoding error) and have no results.

**Latency.** On these small-image datasets the GPP pipeline was *slower* than full CLIP (for example CIFAR-100: 6.1 ms vs 3.7 ms per image). At 196 tokens the ViT is cheap enough that the selector's overhead and token gathering cost more than the saved attention. The speed-up shows on ImageNet-sized runs (about 0.017 s vs 0.035 s per image, above), but the timing methodology differs between runs, so treat these numbers as indicative only.

### Qualitative examples

Red boxes mark the patches kept by the selector (ImageNet validation, `PS_ga_distill_mlp_ratio_0.5_1.0`, `adaptive_topk`). Filenames give the ground-truth label and the predicted class.

<p>
  <img src="assets/examples/image_000000_label_91_pred_91.jpg" alt="label 91, predicted 91" height="260">
  <img src="assets/examples/image_000002_label_980_pred_980.jpg" alt="label 980, predicted 980" height="260">
  <img src="assets/examples/image_000004_label_19_pred_19.jpg" alt="label 19, predicted 19" height="260">
  <img src="assets/examples/image_000003_label_218_pred_156.jpg" alt="label 218, predicted 156 (failure case)" height="260">
</p>

*The first three are correct. The last one (label 218, predicted 156) is a failure case.* The selector keeps the object and its texture and drops most of the uniform background, which is the intended behaviour.

## Reproducing the results

1. Collect GA annotations on ImageNet-1k train (shipped config: `optimize_keep: true`, `min_keep_pct: 0.1`, `max_keep_pct: 0.95`, `keep_penalty: 0.3`). Merge the shards with `merge_jsonl.py`. `job_files/parallel_data_collection.job` is the SLURM script for the parallel run (8×A40, 24 h allocation).
2. Train with `config/training_config_ga_distill.yaml` (seed 42, 100 epochs, batch 32, lr 1e-5 cosine). Point `annotation_path` at your merged file. The `PatchSelector200k` runs in the logs used about 200k annotated images, and `mixer_mlp_ratio` in `[0.5, 1.0]`, `[0.5, 2.0]` and `[0.5, 4.0]`. **TODO: exact annotation file and training time per run are not recorded in the repo.**
3. Evaluate with `eval_ga_distill.py` on ImageNet-1k validation, using `checkpoint_best_fitness.pt` or `checkpoint_best_total.pt` and `selection.mode: adaptive_topk`, `min_keep_tokens: 20`.
4. Run `benchmark_ga_distill_multi.py` for the cross-dataset table, and `random_benchmark.py` for the random/uniform baselines.

Trained checkpoints and datasets are git-ignored and not distributed with the repo. **TODO: add a download link for the best checkpoint.**

## Limitations and future work

- **Accuracy gap.** About 4.5 points below full CLIP on ImageNet-1k at 50% keep, and larger on low-resolution datasets.
- **Latency gain is modest and setup-dependent.** The selector adds its own cost, and the end-to-end speed-up depends on how masked tokens are gathered. A proper FLOPs and latency study across batch sizes is still missing.
- **Pruning happens at the input, not inside the ViT.** Methods like ToMe and EViT reduce tokens layer by layer and reach much higher accuracy with their own (stronger) backbones. These comparisons are not like-for-like.
- **Expensive annotation.** The GA needs many CLIP passes per image. Data collection is the bottleneck.
- **Selector agreement with the GA is partial** (IoU ≈ 0.35). A learned selector trained directly end-to-end against CLIP's loss could do better.
- Some scripts still contain hard-coded cluster paths, and there is no automated test suite.

## Citation and license

```bibtex
@mastersthesis{gpp2026,
  title  = {Improving ViT Efficiency using Genetic Patch Pruning},
  author = {Bhansali, Akash},
  school = {Friedrich-Alexander-Universit{\"a}t Erlangen-N{\"u}rnberg},
  year   = {2026},
  note   = {TODO: confirm author name, year and supervisor}
}
```

No license file is included yet. **TODO: add a LICENSE.** Built on [OpenAI CLIP](https://github.com/openai/CLIP).
