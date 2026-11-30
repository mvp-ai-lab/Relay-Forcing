# Relay Forcing

Official implementation of *Relay Forcing: Real-Time Streaming Video Generation at 1.58 NFE*.

Released checkpoints and pre-encoded 15-second training datasets are hosted on Hugging Face at [`mvp-lab/Relay-Forcing`](https://huggingface.co/mvp-lab/Relay-Forcing).

## Released Models & Data

| Asset | Hugging Face path (`mvp-lab/Relay-Forcing`) | Description |
| --- | --- | --- |
| Wan2.2-TI2V-5B | `wan2.2-ti2v-5b/relay-forcing` | Camera-controlled streaming model, 1.58 NFE |
| LTX-2.3-22B | `ltx-2.3-22b/relay-forcing` | Camera-controlled streaming model, 1.58 NFE |
| LTX Causal VAE Decoder | `ltx-2.3-22b/causal-vae-decoder` | Latent-causal grouped video decoder for LTX streaming |
| Wan Ablations (25) | `wan2.2-ti2v-5b/ablations/*` | Paper ablation checkpoints (`dmd-4step`, `gan-steps`, `head-components`, `head-scaling`, `unrolling`) |
| Wan Training Data | `data/wan2.2-ti2v-5b-229f` | 10,080 pre-encoded 229-frame clips |
| LTX Training Data | `data/ltx-2.3-22b-231f` | 10,080 pre-encoded 231-frame clips |

## 1. Setup

Create one Python 3.11 environment for both Wan2.2-TI2V-5B and LTX-2.3-22B:

```bash
conda create -n relay-forcing python=3.11 -y
conda activate relay-forcing
pip install -r requirements.txt
```

Run all commands from the repository root (or set `PYTHONPATH=/path/to/Relay-Forcing`). Installing FlashAttention-3 (`flash_attn_interface`) or FlashAttention-2 (`flash-attn`) is recommended on Hopper/Ampere GPUs; otherwise attention falls back to PyTorch SDPA.

## 2. Inference

### Wan2.2-TI2V-5B

Download the Relay Forcing checkpoint and Wan2.2 VAE / T5 text encoder:

```bash
hf download mvp-lab/Relay-Forcing --include "wan2.2-ti2v-5b/relay-forcing/*" --local-dir checkpoints/Relay-Forcing
hf download Wan-AI/Wan2.2-TI2V-5B --include "Wan2.2_VAE.pth" "models_t5_umt5-xxl-enc-bf16.pth" "google/umt5-xxl/*" --local-dir checkpoints/Wan2.2-TI2V-5B
```

Generate a streaming video:

```bash
python -m projects.relay_forcing.infer \
  --checkpoint checkpoints/Relay-Forcing/wan2.2-ti2v-5b/relay-forcing \
  --models-dir checkpoints \
  --image first_frame.png \
  --prompt "A sunlit mountain road curving along a rocky cliff beside the ocean." \
  --camera orbit_left \
  --num-frames 229 \
  --seed 17 \
  --out wan_output.mp4
```

### LTX-2.3-22B

Download the Relay Forcing checkpoint, causal VAE decoder, and LTX / Gemma 3 base assets (run `hf auth login` first if Gemma 3 is gated):

```bash
hf download mvp-lab/Relay-Forcing --include "ltx-2.3-22b/*" --local-dir checkpoints/Relay-Forcing
hf download Lightricks/LTX-2.3 --include "ltx-2.3-22b-dev.safetensors" --local-dir checkpoints/LTX-2.3
hf download Lightricks/LTX-2.5 --include "vae/ltx-2.5-video-vae-bf16.safetensors" --local-dir checkpoints/LTX-2.5
hf download google/gemma-3-12b-it-qat-q4_0-unquantized --local-dir checkpoints/gemma-3-12b-it-qat-q4_0-unquantized
```

Generate a streaming video:

```bash
python -m projects.relay_forcing.infer \
  --checkpoint checkpoints/Relay-Forcing/ltx-2.3-22b/relay-forcing \
  --models-dir checkpoints \
  --image first_frame.png \
  --prompt "A sunlit mountain road curving along a rocky cliff beside the ocean." \
  --camera orbit_left \
  --num-frames 231 \
  --seed 17 \
  --out ltx_output.mp4
```

### Camera & Checkpoint Options

- `--camera`: accepts a preset (`static`, `dolly_forward`, `dolly_back`, `pan_left`, `pan_right`, `orbit_left`, `orbit_right`) or a `.npz`/`.pt`/`.json` camera track.
- `--checkpoint`: works identically with any main, ablation, or locally trained export directory.
- `--models-dir`: root directory holding downloaded upstream codecs and text encoders (default: `checkpoints`).

## 3. Benchmark Evaluation

### Step 1: Download SANA-WM-Bench (160 scenes)

```bash
hf download Efficient-Large-Model/SANA-WM-Bench --repo-type dataset --local-dir data/SANA-WM-Bench
```

### Step 2: Render Benchmark Videos (1 or N GPUs)

Ready-to-run 160-scene configs live under `projects/relay_forcing/configs/eval/`:

- 15s: `projects/relay_forcing/configs/eval/wan_15s.yaml`, `projects/relay_forcing/configs/eval/ltx_15s.yaml`
- 60s: `projects/relay_forcing/configs/eval/wan_60s.yaml`, `projects/relay_forcing/configs/eval/ltx_60s.yaml`

Run `projects.relay_forcing.infer` with `--cases` (use `python -m` on 1 GPU or `torchrun` across N GPUs):

```bash
torchrun --nproc_per_node=8 -m projects.relay_forcing.infer \
  --checkpoint checkpoints/Relay-Forcing/wan2.2-ti2v-5b/relay-forcing \
  --models-dir checkpoints \
  --cases projects/relay_forcing/configs/eval/wan_15s.yaml \
  --out-dir eval_outputs/wan_15s
```

### Step 3: Score Camera Accuracy & VBench

Set up the separate Python 3.10 evaluation environment (`requirements-eval.txt`) and Pi3 weights:

```bash
conda create -n relay-forcing-eval python=3.10 -y
conda activate relay-forcing-eval
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-eval.txt

git clone https://github.com/yyfz/Pi3.git third_party/Pi3
hf download yyfz233/Pi3 --local-dir checkpoints/Pi3
```

Run `projects.relay_forcing.eval` on the rendered directory (1 GPU with `python -m` or N GPUs with `torchrun`):

```bash
torchrun --nproc_per_node=8 -m projects.relay_forcing.eval \
  --input-dir eval_outputs/wan_15s/step-00000000/checkpoint \
  --out eval_outputs/wan_15s/eval_summary.json \
  --pi3-repo third_party/Pi3 \
  --pi3-ckpt checkpoints/Pi3
```

On first run, VBench downloads its pretrained weights automatically into `~/.cache/vbench` (override with `--vbench-cache` or `VBENCH_CACHE_DIR`).

## 4. Training

Every training recipe launches via `train.py --config <yaml>`. Useful options:

- `--set key=value`: override any config key from the CLI (e.g., `--set training_steps=100 val_interval=0`).
- Resume: re-running the same config resumes automatically from the latest `runs/<run_name>/state/step-<8d>/`.
- Exports: sharded safetensors weights are written to `runs/<run_name>/exports/step-<8d>/`.
- Logging: set `WANDB_MODE=online` or `offline` to enable Weights & Biases.

### Wan2.2-TI2V-5B

Download the offline base model and unpack the pre-encoded training dataset:

```bash
hf download junchaoh-cs/SolarWM-Wan2.2-5B --include "SolarWM-5B-bid-stage0p5-153f/model.pt" --local-dir checkpoints/SolarWM-Wan2.2-5B
hf download mvp-lab/Relay-Forcing --include "data/wan2.2-ti2v-5b-229f/*" --local-dir data_tars
python -m projects.relay_forcing.prepare_data data_tars/data/wan2.2-ti2v-5b-229f --out data/wan2.2-ti2v-5b-229f
```

Run the 4 stages sequentially (8 GPUs):

```bash
# Stage 1: Bidirectional relay continuation (3,300 steps)
torchrun --nproc_per_node=8 train.py --config projects/relay_forcing/configs/wan/stage1_continuation.yaml

# Stage 2: Self history rehearsal (1,200 steps)
torchrun --nproc_per_node=8 train.py --config projects/relay_forcing/configs/wan/stage2_rehearsal.yaml

# Stage 3: Homogeneous 4-step DMD (50 steps)
torchrun --nproc_per_node=8 train.py --config projects/relay_forcing/configs/wan/stage3_dmd.yaml

# Stage 4: Unrolled trajectory distribution matching + APT GAN (650 steps)
torchrun --nproc_per_node=8 train.py --config projects/relay_forcing/configs/wan/stage4_trajectory_dmd.yaml
```

All 25 Wan ablation configs under `projects/relay_forcing/configs/ablations/` (`dmd_4step/`, `gan_steps/`, `head_components/`, `head_scaling/`, `unrolling/`) launch the same way through `train.py --config <yaml>`.

### LTX-2.3-22B

Download the distilled LoRA and unpack the pre-encoded training dataset (in addition to the LTX inference assets above):

```bash
hf download Lightricks/LTX-2.3 --include "ltx-2.3-22b-distilled-lora-384-1.1.safetensors" --local-dir checkpoints/LTX-2.3
hf download mvp-lab/Relay-Forcing --include "data/ltx-2.3-22b-231f/*" --local-dir data_tars
python -m projects.relay_forcing.prepare_data data_tars/data/ltx-2.3-22b-231f --out data/ltx-2.3-22b-231f
```

Run the pipeline across 2 nodes (16 GPUs; replace `$MASTER_ADDR:$MASTER_PORT` with your rendezvous endpoint):

```bash
# Optional: train the offline camera branch from scratch on LTX-2.3
torchrun --nnodes=2 --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  train.py --config projects/relay_forcing/configs/ltx/offline_camera.yaml

# Stage 1: Bidirectional relay continuation (1,000 steps)
torchrun --nnodes=2 --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  train.py --config projects/relay_forcing/configs/ltx/stage1_continuation.yaml

# Stage 2: Self history rehearsal (1,000 steps)
torchrun --nnodes=2 --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  train.py --config projects/relay_forcing/configs/ltx/stage2_rehearsal.yaml

# Stage 3: Homogeneous 4-step DMD (100 steps)
torchrun --nnodes=2 --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  train.py --config projects/relay_forcing/configs/ltx/stage3_dmd.yaml

# Stage 4: Unrolled trajectory distribution matching + APT GAN (1,750 steps)
torchrun --nnodes=2 --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  train.py --config projects/relay_forcing/configs/ltx/stage4_trajectory_dmd.yaml
```

Train the LTX latent-causal grouped VAE decoder separately (8 GPUs):

```bash
torchrun --nproc_per_node=8 train.py --config projects/relay_forcing/configs/ltx/causal_vae.yaml
```

## 5. Repository Layout

```text
train.py                       Unified training launcher (dispatches via config `script`)
common/                        Shared distributed, checkpoint, logging, and video utilities
models/                        Wan2.2 and LTX-2.3 DiT, VAE, and text encoder implementations
projects/relay_forcing/
  infer.py                     Streaming inference (single-clip and `--cases` batch, 1 or N GPUs)
  eval.py                      Camera accuracy (Pi3) and VBench evaluator (1 or N GPUs)
  prepare_data.py              Training dataset shard unpacker and reader
  train_wan_*.py               Wan2.2 training stages
  train_ltx_*.py               LTX-2.3 training stages and causal VAE decoder
  configs/                     Flat training and evaluation YAMLs (`wan/`, `ltx/`, `ablations/`, `eval/`)
```

## License

Code authored in this repository is licensed under Apache-2.0 (see `LICENSE`). Upstream base models and datasets remain subject to their respective licenses.
