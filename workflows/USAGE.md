# DHD-Med v0.91 — ComfyUI workflow (one 16 GB GPU)

1. Install ComfyUI-DualHeadDragon (branch `med-v091`) into `custom_nodes/`; build the resident encoder once: `bash tools/poly_serve/build_poly_serve.sh tools/poly_serve/hidden_dump_serve.cpp tools/poly_serve/poly_hidden_dump_serve <polystrata-dir>` (needs a built PolyStrata `dh-hidden-dump` tree and its `poly_tok`).
2. Put files: `models/diffusion_models/dhd_med_v091_8step_mxfp8.safetensors`, `models/vae/ae.safetensors` (FLUX/Z-Image VAE), `models/text_encoders/medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf` and `models/text_encoders/medgemma2_proccoral_fullmed_v2.pt`.
3. Load `dhd_med_v091_8step_16gb.json` (UI) or post `dhd_med_v091_8step_16gb_api.json` to `/prompt`.
4. Graph: UNETLoader → **DHD Med Model Patch** (skips the DiT's cap_embedder; required) → ModelSamplingAuraFlow shift 3 → KSampler (8 steps, cfg 1.0, res_multistep, simple) ← **Dual-Head Strata / PolyStrata Encode** (engine polystrata_gemma4, layers 2,23); negative = ConditioningZeroOut; EmptySD3LatentImage 768×768; VAEDecode.
5. Write the prompt as a full English radiology-style description (the v0.91 captions; no quotation marks). The PE (prompt expansion) step is not part of this workflow.
6. `mode=resident` keeps MedGemma 2 loaded next to the DiT: first image ~8–12 s (engine start ~4 s), then ~2.8 s per image (RTX 50-series 16 GB).
7. `gpu_experts=930` is the measured fit (peak 15.3 GB of 16 GB). Lower it if you use a larger resolution; the features do not change with the count, only speed.
8. `mode=oneshot` restarts the 26B for every prompt and unloads the DiT (≈ +5–7 s encode and +3–6 s DiT reload per image); use only when VRAM is short.
9. The mxfp8 file needs a ComfyUI with `comfy_kitchen` mxfp8 support (tested: ComfyUI 0.41.0 on sm_120). The per-tensor fp8 variant visibly degrades images — do not ship it.
10. Same seed rule as the project bench: KSampler seed = bench seed × 1000 + 7 (male) / + 11 (female) reproduces the project's noise.
