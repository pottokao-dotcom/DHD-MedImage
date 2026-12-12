# INSTALL_FOR_AI.md — Setup Guide for AI Coding Agents

> **Purpose**: Give this file to an AI coding agent (Claude Code, Antigravity, Cursor, Codex, etc.) with the instruction: *"Follow `INSTALL_FOR_AI.md` to install and verify DHD-MedImage (Dual-Head Dragon MedImage) v0.91 in ComfyUI on this machine."*
>
> **Important policy**: This repository does **NOT** redistribute MedGemma 2. The agent must confirm that the user has accepted Google's Health AI Developer Foundations (HAI-DEF) Terms of Use before the user obtains the MedGemma 2 GGUF.
>
> **Rule for the agent**: every line marked `TODO(owner)` is information the release owner has not published yet. Do not guess it; stop and tell the user what is missing.

Everything below was measured on one machine only (Linux, single RTX 5070 Ti 16 GB, ComfyUI 0.41.0, `768×768`, batch 1). Other GPUs, resolutions, operating systems and batch sizes are untested.

---

## Step 1: Hardware and environment check

Run these checks first and report any blocker before installing:
```bash
nvidia-smi --query-gpu=name,memory.total --format=csv
free -h
python3 --version
```
**Tested configuration (the only one measured)**:
- **GPU**: one NVIDIA RTX 5070 Ti 16 GB (RTX 50-series, sm_120). Peak use was 15.3 of 16.3 GB at `768×768`. Cards with less than 16 GB are untested.
- **System RAM**: the 2,910 MoE experts that are not on the GPU are held in system RAM. Measured on the test machine: the text-model server used about 11.5 GB of RAM (most of it pinned) and ComfyUI about 9 GB, about 20 GB together. Recommendation from that one machine: 32 GB minimum (not tested on such a machine), 64 GB recommended so the model files stay in the file cache. Keep the model files on a fast local disk: from a slow network or USB disk the FIRST image took about 5.5 minutes in our test (it looks hung but is loading); later images are unaffected.
- **Disk**: about 24 GB for the two largest files (MedGemma 2 Q4 GGUF 17.0 GB + mxfp8 DiT 6.48 GB), plus the VAE and the entry-layer file.
- **OS**: tested on Linux only. Windows / WSL2 untested.
- **ComfyUI**: a version with `comfy_kitchen` mxfp8 support (tested: ComfyUI 0.41.0). Older GPU architectures without mxfp8 support are untested.

---

## Step 2: Install the node and its text-model backend

1. **Locate or install ComfyUI** (`COMFY_DIR`, e.g. `~/ComfyUI`).
2. **Install `ComfyUI-DualHead-Dragon`, branch `med-v091`** into `$COMFY_DIR/custom_nodes/`. The branch is not yet merged into the repository's main branch.
   ```bash
   cd "$COMFY_DIR/custom_nodes"
   git clone -b med-v091 https://github.com/pottokao-dotcom/ComfyUI-DualHead-Dragon ComfyUI-DualHeadDragon
   ```
   The branch is public: `git clone -b med-v091 https://github.com/pottokao-dotcom/ComfyUI-DualHead-Dragon`. Then run `bash tools/poly_serve/install_polystrata.sh` inside the node folder (see `docs/MEDGEMMA2.md` there).
   The branch has no requirements file; it uses the Python packages ComfyUI already installs (torch, numpy, safetensors). (Not yet confirmed on a brand-new ComfyUI install.)
3. **PolyStrata**: the encode node needs a built PolyStrata `dh-hidden-dump` tree and its `poly_tok` tokenizer tool.
   PolyStrata: https://github.com/VecSzn/PolyStrata (MIT licence). The hidden-state dump tool used here is ONE extra commit on top of upstream `main`; it is shipped in this release as `patches/0001-dh-hidden-dump.patch`. The node's one-command installer (`bash tools/poly_serve/install_polystrata.sh`) does the following for you. Manually: apply it to PolyStrata at upstream commit `0d73bb294` (the combination tested for this release): `git clone https://github.com/VecSzn/PolyStrata && cd PolyStrata && git checkout 0d73bb294 && git am <path>/0001-dh-hidden-dump.patch`, then build as described in `tools/dh_hidden_dump/README.md` inside the patched tree.
4. **Build the resident encoder once** (from the node repo, linking against the built PolyStrata tree; it does not modify the PolyStrata source):
   ```bash
   bash tools/poly_serve/build_poly_serve.sh tools/poly_serve/hidden_dump_serve.cpp tools/poly_serve/poly_hidden_dump_serve <polystrata-dir>
   ```
5. **Tool paths**: the node's default paths for `poly_tok` and its CUDA libraries are home-directory paths from the author's machine; they can be changed with environment variables.
   Environment variables read by the node: `POLY_GGUF` (path to the MedGemma 2 Q4 GGUF), `POLY_TOK` (path to the `poly_tok` tokenizer tool), `POLY_TOK_LIB` (library search path for `poly_tok`: the llama.cpp `build/bin` folder and the CUDA runtime `lib64` folder, separated by `:`), `POLY_HD_SERVE` (path to the built `poly_hidden_dump_serve` binary; defaults to `tools/poly_serve/` inside the node), `STRATA_GPU_EXPERTS` (set by the node from its `gpu_experts` input; 930 was the measured fit on 16 GB).

---

## Step 3: Place the model files

Ask the user to confirm acceptance of the upstream terms, then place the files into these ComfyUI model directories (paths and names as used by the tested workflow):

| Component | Target directory | File name | Source | Shipped by this release? |
| :--- | :--- | :--- | :--- | :---: |
| **MedGemma 2 26B-A4B, Q4 GGUF (text model)** | `$COMFY_DIR/models/text_encoders/` | `medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf` (17.0 GB) | User obtains it under Google's HAI-DEF Terms. A community GGUF conversion with this exact file name (17,010,980,672 bytes) is listed at https://huggingface.co/unsloth/medgemma-2-26B-A4B-it-GGUF (licence tag: health-ai-developer-foundations). Read and accept Google's terms before use. | ❌ No |
| **Entry / projection layer (`W_out`, `W_in`)** | `$COMFY_DIR/models/text_encoders/` | `medgemma2_proccoral_fullmed_v2.pt` | This release. Download: https://huggingface.co/pottokao/DHD-MedImage/resolve/main/medgemma2_proccoral_fullmed_v2.pt | ✅ Yes |
| **Merged 8-step medical DiT, mxfp8** | `$COMFY_DIR/models/diffusion_models/` | `dhd_med_v091_8step_mxfp8.safetensors` (6.48 GB, 6,481,723,294 bytes) | This release. Download: https://huggingface.co/pottokao/DHD-MedImage/resolve/main/dhd_med_v091_8step_mxfp8.safetensors | ✅ Yes |
| **VAE** | `$COMFY_DIR/models/vae/` | `ae.safetensors` (FLUX / Z-Image 16-channel VAE) | https://huggingface.co/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/vae/ae.safetensors (335 MB, Apache-2.0) | ❌ No |

Verify the DiT file:
```bash
sha256sum "$COMFY_DIR/models/diffusion_models/dhd_med_v091_8step_mxfp8.safetensors"
# expected: 974894b97f963306b72b61f26ffbf69fe2dfd9d2b5356ed24753bb84a3a1ba2f
```
sha256 of `medgemma2_proccoral_fullmed_v2.pt`: `b9ad4af586ce1e5541a4110b2ae589824cf7d139102eee59dae794bac73fc9f9`

Only the mxfp8 DiT file is released. A plain per-tensor fp8 version was tested and visibly blurs the image; do not substitute one.

---

## Step 4: Load the workflow and run a smoke test

1. Load `workflows/dhd_med_v091_8step_16gb.json` in the ComfyUI front end, or post `workflows/dhd_med_v091_8step_16gb_api.json` to ComfyUI's `/prompt` endpoint. The API version was run as-is during testing; the UI version was checked for structure only and has not yet been opened in the browser front end.
2. Check that the workflow matches the tested settings:
   - `UNETLoader` → **DHD Med Model Patch** (`DHDMedModelPatch`, required: skips the DiT's `cap_embedder`) → `ModelSamplingAuraFlow` shift `3` → `KSampler`.
   - `KSampler`: steps `8`, cfg `1.0`, sampler `res_multistep`, scheduler `simple`, denoise `1.0`. Do not raise cfg above `1.0` on this 8-step model.
   - **Dual-Head Strata / PolyStrata Encode** (`DualHeadStrataEncode`): engine `polystrata_gemma4`, layers `2,23`, `gpu_experts` `930`, `mode` `resident`, `vram_reserve_mib` `0`, `max_context` `1024`, model `medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf`, projection `medgemma2_proccoral_fullmed_v2.pt`.
   - Negative: `ConditioningZeroOut`. Latent: `EmptySD3LatentImage` `768×768`, batch 1. VAE: `ae.safetensors`.
   - Seed: KSampler seed = bench seed × 1000 + 7 (male) / + 11 (female) reproduces the project's noise (the shipped API workflow uses `1007`).
3. **Prompt**: v0.91 does not expand short requests inside the workflow. Enter a full structured English description (55–80 words, no quotation marks). To produce one from a short request, use the System Prompt in `README.md` Section 3 with MedGemma 2 or any assistant, outside ComfyUI. Smoke-test prompt:
   > `A standard upright posterior-anterior chest radiograph of a 55-year-old male patient with an average normosthenic body habitus showing clear lungs, sharp bilateral costophrenic angles, and a normal cardiac silhouette. No pleural effusion, pneumothorax, tubes, or lines.`
4. Run two images in a row (the second shows the steady-state speed).

**Pass criteria**:
- No out-of-memory error on the 16 GB card.
- Output is a greyscale PA chest radiograph.
- Report timings and the output path to the user. Measured reference (RTX 5070 Ti 16 GB, `768×768`): first image 8.4–12.0 s in total (text encode 4.9–6.5 s including 3.5–4.0 s engine start, DiT 8 steps 2.7–4.3 s including first load, VAE 0.4–0.7 s); each later image 2.75–2.99 s (text encode 1.11–1.34 s, DiT 1.42 s, VAE 0.16 s). Whole-card VRAM peak 15.3 GB.

---

## Troubleshooting
- **Out of memory on 16 GB**: the shipped `gpu_experts=930` was the measured fit at `768×768` (text model ~7.2 GB + DiT/VAE peak 8.1 GB). Lower `gpu_experts` for larger resolutions or when other models are loaded; the number of experts changes speed only, not the output. As a fallback, set `mode=oneshot`: the text model is restarted for every prompt and the DiT is unloaded (measured 9–15 s per image). Keep `vram_reserve_mib=0`; a large value (e.g. 8600) makes PolyStrata refuse to start when the DiT is already on the card.
- **The resident text model is a separate process that ComfyUI's memory manager does not see**: ComfyUI will not ask it to free VRAM, so adding other large models can run out of memory. Use the two options above.
- **DHD Med Model Patch node missing**: the entry layer outputs 3840-dim conditioning that must bypass the DiT's `cap_embedder`; without the patch the conditioning size does not match the DiT and sampling is expected to fail (this failure mode was not run in testing).
- **Blurry image**: wrong settings (steps other than 8, cfg above 1.0) or a per-tensor fp8 DiT file was used instead of the released mxfp8 file.
- **Poor or off-target images**: the prompt was a short keyword list, Chinese text, or contained quotation marks. Use a full structured English description (see `README.md` Section 3).
- **mxfp8 support**: the DiT file needs a ComfyUI with `comfy_kitchen` mxfp8 support (tested: ComfyUI 0.41.0 on sm_120). Behaviour without it was not tested.
