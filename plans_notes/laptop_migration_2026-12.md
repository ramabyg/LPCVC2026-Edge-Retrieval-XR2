# Moving the project to the new laptop (`rama-forge`)

**Written:** 2026-12-02 (revised after inspecting the laptop)
**From:** old host. Layout `/mnt/rama_ml/{projects,data,conda_envs}`, GTX 1650 4 GB, 7.5 GB RAM
**To:** `ssh rama@rama-forge`. Key-based SSH works from the old host.
**Branch to work from:** `quantization_wt_aimet` (`main` is behind)

---

## 0. The laptop as found (2026-12-02)

| | |
|---|---|
| OS | Ubuntu 26.04.1 LTS, kernel 7.0, x86_64, headless (`multi-user.target`), Tailscale |
| CPU / RAM | Intel Core Ultra 7 265H, 16 threads / **30 GB** |
| GPU | **NVIDIA RTX PRO 1000 Blackwell Laptop, 8 GB**, compute capability 12.0 (sm_120), driver 595.91 (CUDA 13.2) |
| Disks | OS NVMe 950 GB at `/`; **2 TB NVMe at `/data`** (1.8 TB free) |
| Python | no conda. `uv` in `~/.local/bin`; system Python 3.14; uv-managed 3.12 |
| Existing env | `/data/envs/ml`: Python 3.12, torch 2.14.1+cu130, **TensorRT 10 (11.5)**, onnxruntime-gpu 1.32 with the TensorRT/CUDA providers |
| Accounts | `gh` logged in as ramabyg; no `~/.qai_hub` yet; Claude Code installed |
| sudo | needs a password. Nothing below requires sudo |

What this means:
- **Paths differ from the old host.** Follow the laptop's own convention from
  `~/forge-setup/02-data-disk.sh`: `/data/{projects,datasets,envs,checkpoints,cache}`.
  `src/common/config.py` now checks `/data/datasets/...` first, so nothing needs an env var.
- **Use uv, not conda.** The project gets its own venv, `/data/envs/lpcvc`. Leave `/data/envs/ml`
  alone: it is the TensorRT environment and is the right base for the Jetson work later.
- **8 GB VRAM is the training limit.** Inference, ONNX export, AIMET and evaluation are fine.
  LoRA on ViT-B/16 needs a smaller batch than the server's 128 per GPU (try 32–48 with
  AMP and gradient checkpointing). Contrastive loss gets weaker with smaller batches, so
  keep full COCO+Flickr training runs on the H100 server if you still have access.
  RAM is no longer a problem: 30 GB vs 7.5 GB, so both AIMET encoders can build in one process.

---

## 1. Clone the repo (on the laptop)

```bash
cd /data/projects
git clone git@github.com:ramabyg/LPCVC2026-Edge-Retrieval-XR2.git
cd LPCVC2026-Edge-Retrieval-XR2
git checkout quantization_wt_aimet
```

`clip_model/` and the LoRA v2 adapter (`lora_checkpoints_v2/best/`, 12 MB) are tracked
in git, so the clone includes them.

---

## 2. Create the environment (on the laptop)

```bash
export UV_CACHE_DIR=/data/cache/uv          # already set in ~/.bashrc by forge-setup
uv python install 3.10
uv venv --python 3.10 /data/envs/lpcvc
source /data/envs/lpcvc/bin/activate
cd /data/projects/LPCVC2026-Edge-Retrieval-XR2
uv pip install -r requirements.lock.txt
uv pip install --no-deps -e ./clip_model -e .
# onnxruntime (CPU, required by AIMET) and onnxruntime-gpu write the same package folder.
# Reinstall the GPU build last so it wins, as it did in the old env:
uv pip install --reinstall-package onnxruntime-gpu onnxruntime-gpu==1.23.2
echo "alias lpcvc='source /data/envs/lpcvc/bin/activate'" >> ~/.bashrc
```

Why Python 3.10: the lock pins packages from that era, such as numpy 1.23.1, which has no
3.12 wheels. AIMET itself doesn't force it: its wheel is `cp310-abi3`, so it runs on 3.10+.
Moving the project to 3.12 later means re-resolving the lock. That's possible but is its
own task.

Blackwell (sm_120) check: the pinned torch 2.12.1 is a CUDA 13.0 build, so it supports sm_120.
**Unverified:** whether `onnxruntime-gpu 1.23.2` (CUDA 12) has sm_120 kernels. If the CUDA
provider fails, ORT and AIMET calibration fall back to CPU, which is fine with 16 threads and 30 GB.

---

## 3. Copy only what can't be downloaded (run on the OLD host)

```bash
SRC=/mnt/rama_ml/projects/LPCVC2026-Edge-Retrieval-XR2
DST=rama@rama-forge:/data/projects/LPCVC2026-Edge-Retrieval-XR2

# competition sample set (112 MB): not on a public download page
rsync -av /mnt/rama_ml/data/lpcvc_track1_sample_data rama@rama-forge:/data/datasets/

# AI Hub token — or run `qai-hub configure --api_token ...` on the laptop instead
ssh rama@rama-forge 'mkdir -p ~/.qai_hub && chmod 700 ~/.qai_hub'
scp ~/.qai_hub/client.ini rama@rama-forge:~/.qai_hub/
ssh rama@rama-forge 'chmod 600 ~/.qai_hub/client.ini'

# agent-local files (git-ignored on purpose)
rsync -av $SRC/CLAUDE.md $SRC/.claude $DST/

# Claude Code memory: it is stored by project path, so it moves to the NEW path's folder name
rsync -av ~/.claude/projects/-mnt-rama-ml-projects-LPCVC2026-Edge-Retrieval-XR2/memory/ \
  rama@rama-forge:~/.claude/projects/-data-projects-LPCVC2026-Edge-Retrieval-XR2/memory/
```

# CLIP weights (351 MB): the openaipublic download stalled on the laptop, so copy it
rsync -a ~/.cache/clip/ViT-B-16.pt rama@rama-forge:/home/rama/.cache/clip/

Not copied:
- `exported_onnx/` (5.6 GB): regenerate with `export_onnx.py`, plus `quantize_aimet.py` for the AIMET builds.
- `__pycache__/`, `*.egg-info/`.

---

## 4. Download the training data fresh (on the laptop)

```bash
mkdir -p /data/datasets/{coco,flickr30k} && cd /data/datasets

# Karpathy caption splits (36 MB) — COCO + Flickr30k JSONs
wget https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip
unzip -j caption_datasets.zip dataset_coco.json      -d coco/
unzip -j caption_datasets.zip dataset_flickr30k.json -d flickr30k/

# COCO 2014 images (13.5 GB + 6.6 GB) — the 2014 release matches the Karpathy JSON exactly
cd coco
wget -c http://images.cocodataset.org/zips/train2014.zip
wget -c http://images.cocodataset.org/zips/val2014.zip
unzip -q train2014.zip && unzip -q val2014.zip && rm train2014.zip val2014.zip
```

All three URLs returned HTTP 200 from the laptop on 2026-12-02. Result:
`/data/datasets/coco/{dataset_coco.json,train2014/,val2014/}`, which is exactly what
`finetune_lora.py` and `evaluate_coco1k.py` expect.

Download **2014**, not 2017. The old host's `train2017/val2017` zips use different
filenames (`000000391895.jpg` vs `COCO_val2014_000000391895.jpg`) and would not match
the JSON.

**Flickr30k:** the official download needs a request form, so there's no direct link to
script. Either copy the old host's tarball (4.1 GB) once:

```bash
# on the OLD host
rsync -av --progress /mnt/rama_ml/data/flickr30k-images.tar.gz rama@rama-forge:/data/datasets/
# on the laptop
cd /data/datasets && tar xzf flickr30k-images.tar.gz -C flickr30k/ \
  && mv flickr30k/flickr30k-images flickr30k/images && rm flickr30k-images.tar.gz
```

or skip it until it's needed. COCO alone covers evaluation and most training runs.

---

## 5. Verify (on the laptop, `lpcvc` venv active) — each check has a known answer

| # | Command | Expected |
|---|---|---|
| 1 | `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"` | `True`, RTX PRO 1000 |
| 2 | `python -c "import aimet_onnx, qai_hub, clip, peft"` | no error |
| 3 | `python src/local/inference_pytorch.py` | **Recall@10 0.8805** |
| 4 | `python src/platform/export_onnx.py --encoder image && python src/platform/export_onnx.py --encoder text` | writes `exported_onnx/*.onnx` + `.onnx.data` |
| 5 | `python src/local/inference_onnx.py --mode fp32` | **0.8728** |
| 6 | `python src/debug/evaluate_coco1k.py` | runs end to end (confirms COCO layout) |
| 7 | `python src/platform/run_on_device.py --precision fp32 --dry-run` | dry run prints placeholder table; datasets `d7mgrjpl7`/`d9ke4jdd9` (uploaded 2026-12-03) |
| 8 | `python src/platform/run_on_device.py --precision fp32` | **0.8805, ~25.1 ms** on Galaxy S22 |

If 3 and 8 both match, the move is done.

---

## 6. First fixes after the move

1. **`CLAUDE.md`:** untracked and stale (XR2, 31 ms, GTX 1650, Windows paths,
   duplicated sections). Rewrite it for the laptop and the new roadmap.
2. **`README.md`:** update the Setup section (uv venv, `/data` layout) and the hardware table.
3. **Branches:** merge `quantization_wt_aimet` into `main`. Delete the stale `claude/*` and
   `worktree-phase2-vitl14` branches once you've checked they contain nothing you need.
4. **Training defaults for 8 GB:** add gradient checkpointing and gradient accumulation to
   `finetune_lora.py` if a laptop-sized batch doesn't fit.

---

## 7. After the move — roadmap

| Phase | Goal | First concrete step |
|---|---|---|
| **A. Close out Qualcomm** | reach a clean, documented state | measure FP16 on device (`--precision fp16`, never run); switch the `int8-aimet` default runtime to `precompiled_qnn_onnx` (`qnn_context_binary` was removed from Hub); one try at W8A16 with attention MatMuls at A8 on v69; write the summary |
| **B. Better proxy eval** | trustworthy accuracy numbers | COCO 1k + Flickr 1k Recall@1/5/10 as the main metric. The 57-image sample is too small (±0.018 per image) and did not predict the competition score |
| **C. Jetson Orin Nano port** | second target, new toolchain | start on the laptop with `/data/envs/ml` (TensorRT 10 is already installed) to build engines from the existing ONNX, FP16 then INT8 via ModelOpt QDQ. Then repeat on the Orin Nano with JetPack 6.x. Add `src/targets/jetson/` |
| **D. Accuracy and speed** | the training studies | LoRA vs. other partial fine-tuning (last-N blocks, BitFit, projection-only), quantization-aware training, distillation; compare each on both targets |
| **E. CLIP variants** | understand the architecture | OpenAI CLIP → OpenCLIP/EVA-CLIP → SigLIP-2 → MobileCLIP2; same eval and same targets |
| **F. Application** | showcase | CLIP + segmentation (e.g. text-prompted segmentation) on Jetson |

Write each phase up as you go: results tables plus the "why" behind each failure. The
INT8 investigation (0.05 → 0.876 R@10, then why it was still slower than FP32) is
already article material.

---

## MIGRATION RUN 2026-12-03 — done; all 8 checks pass on rama-forge

| # | Check | Result |
|---|---|---|
| 1 | torch + GPU | torch 2.12.1+cu130 sees the RTX PRO 1000 (sm_120) |
| 2 | imports | `aimet_onnx`, `qai_hub`, `clip`, `peft` OK; `uv pip check` clean |
| 3 | PyTorch FP32 local | **0.8805** (same as old host) |
| 4 | ONNX export | both encoders exported |
| 5 | ONNX FP32 local | **0.8728** (same as old host) |
| 6 | COCO Karpathy 1K (base ViT-B/16, PyTorch FP32) | **R@1 73.10 / R@5 92.30 / R@10 96.70**: first baseline on the new proxy eval |
| 7 | AI Hub dry run | OK (but see expired datasets below) |
| 8 | FP32 on Galaxy S22 | **0.8805, 16.70 + 4.39 = 21.09 ms** (`profile_logs/on_device_fp32_20261203_052120.txt`) |

Data on the laptop: `/data/datasets/lpcvc_track1_sample_data` (copied) and
`/data/datasets/coco/{dataset_coco.json,train2014 (82,783),val2014 (40,504)}` (downloaded).
Flickr30k skipped for now.

### What broke on the way, and the fixes (all committed)

1. **The lock was not installable by uv.** `qai-hub-models 0.3.2` pins torch 1.13.1 /
   torchvision ≤0.14.1. pip had installed it anyway; uv refuses. The package is unused,
   so it was removed from the lock.
2. **torch failed to import (`undefined symbol: ncclCommResume`).** The lock carried both cu12
   and cu13 builds of cudnn, cusparselt, nccl and nvshmem. Each pair writes the same `.so` files.
   In the old env cu13 won every clash; on the fresh install cu12 won for NCCL. The four cu12
   wheels are required by nothing, so they were removed from the lock.
3. **ONNX Runtime showed CPU only.** `onnxruntime` (CPU, needed by AIMET) and `onnxruntime-gpu`
   share a package folder. Reinstalling the GPU build last restores the old env's provider list.
   This is now in step 2.
4. **CLIP weight download stalled** at 129 / 351 MB, so the weights were copied from the old host (step 3).
5. **`evaluate_coco1k.py` only handled the 2017 layout.** It rebuilt filenames as
   `val2014/000000XXXXXX.jpg`, which matches neither release. It now tries the Karpathy
   path as-is first (2014 layout), then the 2017 layouts.
6. **AI Hub datasets `d9em5ngv2` / `d7znj16y7` had expired.** `upload_dataset.py` still hardcoded
   `/mnt/rama_ml/...`, so it now reads the paths from `config.py`. Re-uploaded as
   **`d7mgrjpl7` (images) / `d9ke4jdd9` (text)**, now the defaults in `config.py`.

### Open follow-ups

- **ONNX Runtime's CUDA provider doesn't load in this env, on either machine.**
  `libcublasLt.so.12` is not found and ORT falls back to CPU (54 ms/img on the laptop). It was
  the same on the old host, so local ORT numbers have always been CPU. Not a migration regression.
  Fixing it needs the CUDA 12 cuDNN alongside torch's CUDA 13 one, so leave it for the TensorRT
  work in `/data/envs/ml`, where ORT 1.32 already lists the TensorRT/CUDA providers.
- **FP32 device latency moved from 25.14 ms (2026-08-12) to 21.09 ms**, with the same ONNX recipe,
  device family and compile options. Most likely an AI Hub compiler/runtime update or a different
  device in the S22 pool. Re-baseline every precision mode against the new number; don't compare
  across the two dates.
- The sample set has **56** images, not 57 as CLAUDE.md says. The CSV agrees with 56.
