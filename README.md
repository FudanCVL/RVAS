<div align="center">

# RVAS: Referring Video Active Exploration and Segmentation

**Hengrui Hu<sup>1</sup> · Weiwei Gao<sup>2</sup> · Zipei Zhang<sup>1</sup> · [Henghui Ding](https://henghuiding.com/)<sup>1,†</sup>**

<sup>1</sup> Fudan University &nbsp; <sup>2</sup> Shanghai University of Engineering Science

**ICML 2026**

[Paper](https://openreview.net/forum?id=95wIQ6actx) · <a href="">Project Page</a> · [Dataset](#dataset-preparation) · [Model](#pretrained-model) · [Installation](#installation) · [Training](#training) · [Citation](#citation)

<sup>†</sup> Corresponding author

</div>

**TL;DR:** RVAS brings exploration into referring video segmentation: plan where to look and what to interact with, then segment the target described by the user.

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="RVAS combines exploration planning and target segmentation, including targets initially outside the field of view.">
</p>

Given a referring expression and a stream of egocentric observations, **Referring Video Active Exploration and Segmentation (RVAS)** requires a model to plan search actions and segment the target as it becomes observable. Targets may be outside the current view, hidden in containers, or identifiable only after further interaction. Expressions can name an object, convey an intent, or describe an instruction.

This repository provides the **RVAS dataset**, **LESA (Language Environment-aware Segmentation Assistant)**, and code for training, inference, and evaluation.

## Installation

Use Linux with an NVIDIA CUDA GPU. Run all commands from the repository root unless stated otherwise. Each inference worker loads the complete model onto one GPU; multi-GPU inference distributes videos and expressions rather than splitting model weights.

The model and evaluators use three environments:

| Environment | Purpose |
| --- | --- |
| `lesa` | Model training and inference |
| `lesa-eval` | Action accuracy, segmentation metrics, and the evaluation entry point |
| `lesa-similarity` | Action similarity with Qwen3-Embedding |

Clone the repository and install the model environment:

```bash
git clone https://github.com/FudanCVL/RVAS.git
cd RVAS

conda create -n lesa python=3.11 -y
conda env config vars set -n lesa PYTHONNOUSERSITE=1
conda activate lesa
python -m pip install --upgrade pip
python -m pip install packaging ninja wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e .
FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=2 \
  python -m pip install flash-attn==2.3.6 --no-build-isolation
```

The PyTorch command above uses CUDA 12.4 wheels; see the [official installation options](https://pytorch.org/get-started/previous-versions/) for other supported CUDA builds. Building FlashAttention requires a compatible CUDA toolkit and compiler.

LESA dependencies are declared in [pyproject.toml](pyproject.toml). Install the two evaluation environments under [Evaluation models and environments](#evaluation-models-and-environments).

For training, also install the dependencies in [Environment and initialization](#environment-and-initialization).

## Pretrained Model

| Model | Download |
| --- | --- |
| LESA | [Hugging Face](https://huggingface.co/FudanCVL/LESA) |

Place the complete checkpoint in `weights/`, or pass another relative directory with `--weights checkpoints/LESA` to either inference command. The package contains merged model parameters, including SAM2, in Hugging Face safetensors format:

```text
weights/
├── config.json
├── generation_config.json
├── model-00001-of-00004.safetensors
├── model-00002-of-00004.safetensors
├── model-00003-of-00004.safetensors
├── model-00004-of-00004.safetensors
├── model.safetensors.index.json
├── tokenizer.model
├── tokenizer_config.json
├── added_tokens.json
└── special_tokens_map.json
```

Both inference entry points include the model's default inference settings. Use `--help` to see the available command-line options.

Keep all shards and tokenizer files together. No separate SAM2 checkpoint or LoRA adapter is needed. Model and tokenizer classes are imported from this repository; `from_pretrained` loads the parameters from the checkpoint directory.

## Dataset Preparation

**[Download RVAS](https://huggingface.co/datasets/FudanCVL/RVAS).** RVAS contains 911 egocentric videos across five scene types, 4,633 referring expressions covering object, intent, and instruction forms, and 18.6K annotated exploration actions with step-wise human reasoning traces. The split contains 611 training and 300 validation videos; the validation split has 1,266 expressions.

Extract the frame archives into the same data directory, preserving the published frame IDs, ordering, and train/validation lists. The public annotation layout is:

```text
data/RVAS/
├── JPEGImages/
│   └── <video_id>/
│       ├── 00000.jpg
│       └── ...
├── annotations.json
├── masks.json
├── train.txt
└── val.txt
```

Inference reads only the frames and referring expressions. Ground-truth actions and masks are used by the separate evaluation process.

## Training

For InternVL-based models, we recommend initializing from Sa2VA-8B when fine-tuning on RVAS. The training code updates the controller, language-model LoRA adapters, projection layers, special-token embeddings, and SAM2 mask decoder. The vision backbone and the remaining SAM2 parameters stay frozen.

Use the RVAS training split for fine-tuning.

### Environment and initialization

After the installation above, add the training dependencies:

```bash
python -m pip install -e '.[train]'
python -m pip install xtuner==0.2.0 --no-deps
```

XTuner is installed without dependency resolution to retain the Transformers 4.49.0 and PEFT 0.11.1 versions used by this training implementation. The `train` extra supplies its supporting packages.

Download [Sa2VA-8B](https://huggingface.co/ByteDance/Sa2VA-8B):

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    'ByteDance/Sa2VA-8B',
    local_dir='pretrained/Sa2VA-8B',
    allow_patterns=['*.json', '*.safetensors', 'tokenizer.model'],
)
PY

python -m lesa.training.convert_pretrained pretrained/Sa2VA-8B \
  --output pretrained/Sa2VA-8B.pth
```

The conversion maps Sa2VA parameter names to the training modules and saves BF16 initialization weights. Training uses the model classes in this repository and the configuration and tokenizer from Sa2VA. The Sa2VA checkpoint initializes the InternVL backbone, projection layers, and SAM2; separate InternVL and SAM2 checkpoints are not needed.

```text
pretrained/
├── Sa2VA-8B/
└── Sa2VA-8B.pth
```

Training reads `annotations.json` and `masks.json` directly from the data directory, including expression-level `analysis` and per-action `cot`.

### Launch and resume

Launch training with [lesa/training/config.py](lesa/training/config.py):

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  -m lesa.training.train lesa/training/config.py --launcher pytorch \
  --work-dir work_dirs/lesa
```

The default paths are `data/RVAS` and `pretrained`. Set `LESA_DATA_ROOT` and `LESA_PRETRAINED_ROOT` before launching to use other locations.

Set `CHECKPOINT` to a saved checkpoint directory, then resume training:

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  -m lesa.training.train lesa/training/config.py --launcher pytorch \
  --work-dir work_dirs/lesa --resume "$CHECKPOINT"
```

### Export inference weights

DeepSpeed saves training checkpoints as directories named `iter_<iteration>.pth`. Set `CHECKPOINT` to the checkpoint directory and export it into the safetensors format used by the inference entry points:

```bash
CUDA_VISIBLE_DEVICES=0 python -m lesa.training.export \
  lesa/training/config.py "$CHECKPOINT" \
  --output weights/lesa --device cuda:0
```

The exporter merges LoRA and special-token parameters and writes model shards, configuration, and tokenizer files. Run inference with `--weights weights/lesa`.

## Inference

### Single video

Provide an ordered directory of RGB frames and a referring expression:

```bash
CUDA_VISIBLE_DEVICES=0 python -m lesa.infer \
  --weights weights \
  --frames data/example/frames \
  --expression 'The person wearing a blue shirt.' \
  --video-id example --exp-id 1 \
  --output outputs/example
```

Frames are sorted by filename. Use zero-padded frame names to preserve temporal order. Use a new output directory for each run.

### RVAS benchmark

Run all videos and expressions in the validation split:

```bash
CUDA_VISIBLE_DEVICES=0 python -m lesa.benchmark \
  --weights weights \
  --data-root data/RVAS --split val \
  --output outputs/lesa-val
```

For multiple GPUs, use the same entry point with `torchrun`:

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  -m lesa.benchmark \
  --weights weights \
  --data-root data/RVAS --split val \
  --output outputs/lesa-val
```

Choose either the single-GPU or multi-GPU command for a run. `--split` accepts `train` or `val` (default), reading `train.txt` or `val.txt` respectively. Every expression in the selected split is processed.

## Evaluation

Run evaluation after benchmark inference has completed. Segmentation evaluation uses the saved masks. Planning evaluation additionally requires these models:

| Metric | Model |
| --- | --- |
| Action accuracy | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |
| Action similarity | [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B) |

### Evaluation models and environments

Create the environment for action accuracy and segmentation evaluation:

```bash
conda create -n lesa-eval python=3.11 -y
conda env config vars set -n lesa-eval PYTHONNOUSERSITE=1
conda activate lesa-eval
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install transformers==4.49.0 accelerate==1.12.0 \
  'numpy<2' opencv-python==4.11.0.86 pycocotools==2.0.8 Pillow tqdm

python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-7B-Instruct', local_dir='weights/Qwen2.5-7B-Instruct')
PY
```

Qwen3-Embedding uses its own environment with a newer Transformers version:

```bash
conda create -n lesa-similarity python=3.11 -y
conda env config vars set -n lesa-similarity PYTHONNOUSERSITE=1
conda activate lesa-similarity
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.57.3 accelerate==1.12.0 tqdm

python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-Embedding-8B', local_dir='weights/Qwen3-Embedding-8B')
PY

conda activate lesa-eval
```

### Run evaluation

Run from the `lesa-eval` environment. The entry point launches the similarity evaluator in `lesa-similarity` through `conda run`:

```bash
CUDA_VISIBLE_DEVICES=0 python -m evaluation.run \
  --data-root data/RVAS \
  --output outputs/lesa-val \
  --stage all
```

Use `--judge-weights` and `--embedding-weights` to select model directories, and `--similarity-env` to select the similarity environment. Run `python -m evaluation.run --help` for all options.

Use `--stage planning` or `--stage segmentation` to evaluate one component. Segmentation-only evaluation does not require the Qwen models or the similarity environment.

## Repository Structure

```text
RVAS/
├── lesa/
│   ├── runtime/            # Model, controller, tokenizer, and SAM2 source
│   ├── training/           # Training configuration, modules, datasets, and checkpoint export
│   ├── engine.py           # Weight loading and output handling
│   ├── infer.py            # Single-video inference
│   └── benchmark.py        # Dataset inference, including distributed execution
├── evaluation/             # Planning and segmentation metrics
├── weights/                # Checkpoints, downloaded separately
├── pyproject.toml
├── README.md
└── LICENSE
```

## Citation

If you use RVAS or LESA in your research, please cite:

```bibtex
@inproceedings{hu2026rvas,
  title     = {RVAS: Referring Video Active Exploration and Segmentation},
  author    = {Hu, Hengrui and Gao, Weiwei and Zhang, Zipei and Ding, Henghui},
  booktitle = {Proceedings of the International Conference on Machine Learning},
  year      = {2026}
}
```

## Acknowledgements and License

LESA builds on [Sa2VA](https://github.com/bytedance/Sa2VA), [InternVL](https://github.com/OpenGVLab/InternVL), [InternLM](https://github.com/InternLM/InternLM), and [SAM2](https://github.com/facebookresearch/sam2). The training code uses [XTuner](https://github.com/InternLM/xtuner) and retains [MMDetection](https://github.com/open-mmlab/mmdetection) loss and point-sampling utilities. The runtime also retains upstream [Phi-3](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct) components. We thank their authors for releasing their code and models. Planning evaluation uses the Qwen models linked above.

This repository uses the Apache-2.0 license in [LICENSE](LICENSE). Third-party source files retain their original copyright and license notices. Upstream components, pretrained weights, and the RVAS dataset remain subject to their respective licenses and terms.

Modifications to the upstream code include the LESA memory controller, event-triggered planning and segmentation, shared-SAM2 tracking and mask revision, and the inference and evaluation entry points in this repository.
