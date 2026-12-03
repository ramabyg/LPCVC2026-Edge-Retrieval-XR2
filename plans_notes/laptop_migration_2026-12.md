# Moving the project to the new laptop (`rama-forge`)

**Written:** 2026-12-02
**From:** current host (`/mnt/rama_ml`, GTX 1650 4 GB, 7.5 GB RAM)
**To:** `ssh rama@rama-forge` (same LAN)
**Branch to work from:** `quantization_wt_aimet` (commit `9a2cbfc` or later; `main` is behind)

The repo itself is on GitHub, so `git clone` brings most of it. This doc covers what
git does **not** carry: the conda env, datasets, secrets, git-ignored files and
Claude Code state.

---

## 0. Decision: keep the same paths

Use the same `/mnt/rama_ml/{projects,data,conda_envs}` layout on the laptop. If the big
disk is mounted elsewhere, symlink it. Keeping the paths identical means:

- `src/common/config.py` finds the sample dataset with no env var. It already
  checks `/mnt/rama_ml/data/lpcvc_track1_sample_data` first.
- Claude Code memory is stored by project path
  (`~/.claude/projects/-mnt-rama-ml-projects-LPCVC2026-Edge-Retrieval-XR2/`). The same
  path means the copied memory is picked up without renaming the folder.
- Every command in `plans_notes/` keeps working as written.

```bash
# on rama-forge
sudo mkdir -p /mnt/rama_ml && sudo chown rama:rama /mnt/rama_ml
# or, if the data disk lives elsewhere:
#   sudo ln -s /path/to/big/disk /mnt/rama_ml
mkdir -p /mnt/rama_ml/{projects,data,conda_envs}
```

Disk needed: about 30 GB for data, 10 GB for the env, and 6 GB if you copy
`exported_onnx/`. Plan for at least 60 GB free.

---

## 1. Laptop prerequisites

| Item | Requirement | Why |
|---|---|---|
| OS | Ubuntu 22.04/24.04, **x86_64** | AIMET 2.34 ships Linux x86_64 wheels only |
| NVIDIA driver | **≥ 580** | the pinned torch 2.12.1 is the CUDA 13.0 build |
| Conda | Miniforge or Anaconda | env is created from `environment.yml` |
| Tools | `git`, `rsync`, `unzip`, `gh` (optional) | |

Check:
```bash
nvidia-smi                      # driver version, GPU, VRAM
free -g; nproc; df -h /mnt/rama_ml
```

---

## 2. SSH from the old host to the laptop

From the old host, `ssh rama@rama-forge` currently fails with
**"Host key verification failed"**: the laptop's host key is not yet in `~/.ssh/known_hosts`.

```bash
# on the OLD host, interactively — check the fingerprint against the laptop's own
#   ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
ssh rama@rama-forge             # answer "yes" after comparing fingerprints
ssh-copy-id rama@rama-forge     # key-based login, so rsync runs unattended
```

---

## 3. Clone the repo

```bash
# on rama-forge
cd /mnt/rama_ml/projects
git clone https://github.com/ramabyg/LPCVC2026-Edge-Retrieval-XR2.git
cd LPCVC2026-Edge-Retrieval-XR2
git checkout quantization_wt_aimet
```

`clip_model/` is an ordinary folder in the repo, not a git submodule, so the clone includes it.
The LoRA v2 adapter (`lora_checkpoints_v2/best/`, 12 MB) is tracked and comes with the clone.

---

## 4. Copy what git does not carry (run on the OLD host)

```bash
SRC=/mnt/rama_ml/projects/LPCVC2026-Edge-Retrieval-XR2
DST=rama@rama-forge:/mnt/rama_ml/projects/LPCVC2026-Edge-Retrieval-XR2

# agent-local files (git-ignored on purpose)
rsync -av $SRC/CLAUDE.md $SRC/.claude $DST/

# diagnostics output (git-ignored) — optional, 28 MB
rsync -av $SRC/diagnostics/ $DST/diagnostics/

# ONNX artifacts — optional, 5.6 GB. Everything here can be regenerated, but the
# AIMET builds take a while to recreate. Copy them only to rerun the device sweeps as-is.
rsync -av --progress $SRC/exported_onnx/ $DST/exported_onnx/
```

Skip `__pycache__/`, `*.egg-info/` and `~/.cache/clip`. They are rebuilt or
downloaded again automatically (the CLIP weights download on first `clip.load`).

### Datasets (~25 GB)

```bash
rsync -av --progress \
  /mnt/rama_ml/data/lpcvc_track1_sample_data \
  /mnt/rama_ml/data/caption_datasets.zip \
  /mnt/rama_ml/data/flickr30k-images.tar.gz \
  /mnt/rama_ml/data/train2017.zip \
  /mnt/rama_ml/data/val2017.zip \
  rama@rama-forge:/mnt/rama_ml/data/
```

### Secrets

```bash
# AI Hub token — or just run `qai-hub configure --api_token ...` on the laptop
ssh rama@rama-forge 'mkdir -p ~/.qai_hub && chmod 700 ~/.qai_hub'
scp ~/.qai_hub/client.ini rama@rama-forge:~/.qai_hub/ && \
  ssh rama@rama-forge 'chmod 600 ~/.qai_hub/client.ini'
```

GitHub push access: run `gh auth login` on the laptop. Don't copy tokens over.

### Claude Code memory

```bash
rsync -av ~/.claude/projects/-mnt-rama-ml-projects-LPCVC2026-Edge-Retrieval-XR2/memory/ \
  rama@rama-forge:~/.claude/projects/-mnt-rama-ml-projects-LPCVC2026-Edge-Retrieval-XR2/memory/
```

---

## 5. Lay out the datasets (on the laptop)

```bash
cd /mnt/rama_ml/data

# Karpathy caption JSONs
mkdir -p coco flickr30k
unzip -j caption_datasets.zip dataset_coco.json      -d coco/
unzip -j caption_datasets.zip dataset_flickr30k.json -d flickr30k/

# Flickr30k: config expects <FLICKR30K_DIR>/images/<filename>
tar xzf flickr30k-images.tar.gz -C flickr30k/ && mv flickr30k/flickr30k-images flickr30k/images

# COCO 2017 images
unzip -q train2017.zip -d coco/ && unzip -q val2017.zip -d coco/
```

### ⚠️ COCO gotcha — the local images do not match the Karpathy JSON

`dataset_coco.json` points to **2014** names:
`filepath=val2014, filename=COCO_val2014_000000391895.jpg`.
The zips on this host are **2017**: `train2017/000000391895.jpg`. The GPU server had the
2014 layout, which is why training worked there. On a fresh machine, LoRA training and
`evaluate_coco1k.py` will fail with missing files.

The image IDs are the same across 2014 and 2017. Only the filenames and the train/val
split differ. So a symlink layout fixes it without downloading anything:

```bash
cd /mnt/rama_ml/data/coco
/mnt/rama_ml/conda_envs/lpcvc/bin/python - <<'PY'
import json, os
d = json.load(open("dataset_coco.json"))
missing = 0
for e in d["images"]:
    img_id = int(e["filename"].rsplit("_", 1)[1].split(".")[0])
    name = f"{img_id:012d}.jpg"
    src = next((os.path.abspath(f"{s}/{name}") for s in ("train2017", "val2017")
                if os.path.exists(f"{s}/{name}")), None)
    if src is None:
        missing += 1; continue
    os.makedirs(e["filepath"], exist_ok=True)
    dst = os.path.join(e["filepath"], e["filename"])
    if not os.path.lexists(dst):
        os.symlink(src, dst)
print("missing:", missing)   # expect 0
PY
```

Then point config at the data. Until `config.py` is fixed (step 8), set it in your shell:
```bash
export LPCVC_COCO_DIR=/mnt/rama_ml/data/coco
export LPCVC_FLICKR30K_DIR=/mnt/rama_ml/data/flickr30k
```

---

## 6. Create the environment (on the laptop)

```bash
cd /mnt/rama_ml/projects/LPCVC2026-Edge-Retrieval-XR2
conda env create -p /mnt/rama_ml/conda_envs/lpcvc -f environment.yml
conda activate /mnt/rama_ml/conda_envs/lpcvc
pip install -e ./clip_model -e .
```

`environment.yml` installs from `requirements.lock.txt`. That file is an exact pip snapshot of
the working env from the old host: Python 3.10.20, torch 2.12.1 (CUDA 13.0), aimet-onnx/torch 2.34,
onnxruntime(-gpu) 1.23.2, qai-hub 0.46, peft 0.18.1, transformers 5.3.0.

If the lock fails to resolve on the new machine (for example, a wheel was yanked), install
these top-level pins first and let pip resolve the rest:
`torch==2.12.1 torchvision==0.27.1 aimet-onnx==2.34.0 aimet-torch==2.34.0 onnx==1.19.1
onnxruntime-gpu==1.23.2 onnxscript==0.6.2 qai-hub==0.46.0 qai-hub-models==0.3.2
peft==0.18.1 transformers==5.3.0 accelerate ftfy regex pandas`.

---

## 7. Verify (on the laptop) — each check has a known answer

| # | Command | Expected |
|---|---|---|
| 1 | `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"` | `True`, laptop GPU |
| 2 | `python -c "import aimet_onnx, qai_hub, clip, peft"` | no error |
| 3 | `python src/local/inference_pytorch.py` | **Recall@10 0.8805** |
| 4 | `python src/platform/export_onnx.py --encoder image && python src/platform/export_onnx.py --encoder text` | writes `exported_onnx/*.onnx` + `.onnx.data` |
| 5 | `python src/local/inference_onnx.py --mode fp32` | **0.8728** |
| 6 | `python src/debug/evaluate_coco1k.py` | runs end to end (confirms COCO layout) |
| 7 | `python src/platform/run_on_device.py --precision fp32 --dry-run` | AI Hub auth + datasets `d9em5ngv2`/`d7znj16y7` resolve |
| 8 | `python src/platform/run_on_device.py --precision fp32` | **0.8805, ~25.1 ms** on Galaxy S22 |

If 3 and 8 both match, the move is done.

---

## 8. First fixes on the new machine

1. **`src/common/config.py`:** the COCO and Flickr30k defaults are still Windows paths.
   Give them the same list-of-known-locations lookup used for `SAMPLE_DATA_DIR`, with
   `/mnt/rama_ml/data/coco` and `/mnt/rama_ml/data/flickr30k` first.
2. **`CLAUDE.md`:** it is untracked and stale (XR2 target, 31 ms, GTX 1650, Windows
   paths, duplicated sections). Rewrite it for the laptop and the new roadmap.
3. **`README.md`:** fix the Setup section, which still says config defaults to a Windows path.
   Add the laptop hardware to the hardware table.
4. **Branches:** merge `quantization_wt_aimet` into `main`. Delete the stale
   `claude/*` and `worktree-phase2-vitl14` branches once you've checked they contain nothing you need.
5. **Training-data paths:** `lora_checkpoints_v2/train.log` records GPU-server paths
   (`/mnt/sandbox/ryara/...`). That's fine as history. Don't add them back as defaults.

---

## 9. After the move — roadmap

| Phase | Goal | First concrete step |
|---|---|---|
| **A. Close out Qualcomm** | reach a clean, documented state | measure FP16 on device (`--precision fp16`, never run); switch the `int8-aimet` default runtime to `precompiled_qnn_onnx` (`qnn_context_binary` was removed from Hub); one try at W8A16 with attention MatMuls at A8 on v69; write the summary |
| **B. Better proxy eval** | trustworthy accuracy numbers | COCO 1k + Flickr 1k Recall@1/5/10 as the main metric. The 57-image sample is too small (±0.018 per image) and did not predict the competition score |
| **C. Jetson Orin Nano port** | second target, new toolchain | JetPack 6.x + TensorRT; reuse the ONNX export; add `src/targets/jetson/` (engine build, benchmark, eval); FP16 first, then INT8 via ModelOpt QDQ |
| **D. Accuracy and speed** | the training studies | LoRA vs. other partial fine-tuning (last-N blocks, BitFit, projection-only), quantization-aware training, distillation; compare each on both targets |
| **E. CLIP variants** | understand the architecture | OpenAI CLIP → OpenCLIP/EVA-CLIP → SigLIP-2 → MobileCLIP2; same eval and same targets |
| **F. Application** | showcase | CLIP + segmentation (e.g. text-prompted segmentation) on Jetson |

Write each phase up as you go: results tables plus the "why" behind each failure. The
INT8 investigation (0.05 → 0.876 R@10, then why it was still slower than FP32) is
already article material.
