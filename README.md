**English** | [繁體中文](README.zh-TW.md)

# DHD-MedImage (Dual-Head Dragon MedImage) v0.91 — Research Preview

Controllable chest X-ray generation for medical-AI red-teaming. Built with MedGemma 2 and Z-Image (8 steps, measured on a single 16 GB GPU).

> [!NOTE]
> **Release scope (v0.91 Research Preview / Showcase)**: This is an experimental, non-commercial public preview aimed at validating and demonstrating the architecture. It focuses on **Dual-Head Dragon closed-form alignment + 8-step controllable medical image generation on a single 16 GB GPU + an anti-leading red-team evaluation methodology**. The scope is deliberately narrow (chest radiograph age / sex / body-habitus control, left pleural effusion, 2D chest CT (experimental), text-free modern anatomical illustrations (simple subjects)), leaving room for a later `v1.0 / Pro` expansion.

> [!CAUTION]
> **Medical Disclaimer**: This model and code are provided only for academic research, medical education, and counterfactual red-teaming (stress testing) of medical AI. **This project is not a medical device and must not be used as the basis for any clinical diagnosis, treatment recommendation, or medical decision.**

---

Sample sheet (real vs generated, same-seed left-effusion pairs, body habitus series):

![DHD-MedImage v0.91 samples](assets/demo_cxr_v091.jpg)

**Weights:** https://huggingface.co/pottokao/DHD-MedImage (merged 8-step DiT in mxfp8 and the entry layer). **Judge calibration kit:** https://github.com/pottokao-dotcom/CXR-JudgeCheck

## 1. Highlights (Why This Repo)
- **8 steps on a single 16 GB consumer GPU (RTX 5070 Ti), no CFG (`cfg = 1.0`)**: We ship one 8-step DiT checkpoint that merges `Z-Image Base + LORA8 + u1250 + Medical LoRA` (medical weights in this release = `v9h_u100`, `768×768`), stored as **mxfp8**: `dhd_med_v091_8step_mxfp8.safetensors` (6.48 GB). Plain per-tensor fp8 was tested and visibly blurs the image, so mxfp8 is used. The entry / projection layer ships as a separate file, `medgemma2_proccoral_fullmed_v2.pt`. Measured in ComfyUI at `768×768`: about 2.8 s per image after the first (Section 5.1).
- **Dual-Head Closed-Form Alignment architecture**: **MedGemma 2 26B** is connected directly as the medical-semantics conditioning side (MedGemma 2 itself is not repackaged or redistributed; users download it themselves under the official terms). A same-seed check against the weights before lesion training showed no visible damage on general and text-rendering prompts (Section 6.3); the quoted-text path in ComfyUI has not been tested.
- **Red-team evaluation, with methods and exam sets published**: Every lesion capability is checked with a "blind read" in which the target is not revealed — the judge cannot see what was requested, and each question is asked three times (as-is, with options in reverse order, and with the image flipped left–right). The judge itself was first calibrated on 315 NIH real radiographs with radiologist-drawn bounding boxes, and the pass criteria were fixed before any results were seen. This release also publishes a red-team finding: if MedGemma 2 is told the target before it scores, 33–37 of 40 normal real radiographs are rated as showing the lesion (see Section 6 and `REDTEAM_REPORT_01_judge.md`). The exam set and scoring code (`eval/judge_calibration/`, `eval/generation_bench/`) can be used directly to test your own model or judge.
- **Controllable medical generation**: The main use is **PA chest radiographs (CXR)** — normal radiographs look close to real ones, and patient age, sex and body habitus (`slender / average / overweight / obese`) can be controlled. The only lesion currently supported is **left pleural effusion** (patient's right = image left). **2D chest CT (experimental)** and **modern text-free anatomical illustrations (simple subjects)** are also provided. Body-habitus control is visible for most seeds but not all (clear in 2 of 3 seeds tested).
- **Training images from cleanly licensed sources**: All training images come from cleanly licensed sources, with no NC, no SA, no ND terms[^sa] and no DUA required (NIH ChestX-ray14: no usage restrictions, attribution required; LIDC-IDRI: CC BY 3.0; Wikimedia public-domain / CC0 / CC BY material such as Blausen / Patrick J. Lynch / Mikael Häggström / Wikimedia re-drawings of Gray's Anatomy plates, itemised in `ATTRIBUTION.md`). Running this pipeline requires MedGemma 2, which users obtain themselves under Google's Health AI Developer Foundations Terms of Use (including the Prohibited Use Policy and the restriction against use as a medical device); this project does not distribute MedGemma. See Section 8.
- **Experimental, non-commercial release**: The author's own parts — the entry / projection layer and the medical weight delta in the merged checkpoint — are licensed under CC BY-NC 4.0 for academic research, teaching and personal evaluation; commercial use requires a separate written licence from the author. The Z-Image base and the 8-step LoRA inside the checkpoint remain Apache-2.0, but the pack as a whole is non-commercial because it cannot run without the entry layer. The code in this repository is Apache 2.0. See Section 8 and `LICENSE-WEIGHTS.md`.

---

## 2. How the system works: the Dual-Head Dragon three-in-one architecture (PE + TE + DiT, on a single 16 GB GPU)

The main pain points of conventional text-to-image pipelines in medicine are: **they do not understand medical language, prompt expansion and encoding are done by separate models, the hardware runs out of VRAM, and many add-on components have to be installed**.
This project uses the **Dual-Head Dragon three-in-one system architecture**: **PE (medical prompt expansion) + TE (hidden-layer conditioning encoder) + 8-Step DiT** with a closed-form entry / projection layer between TE and DiT. In v0.91, TE and DiT run together in one ComfyUI workflow on **a single 16 GB consumer GPU** (about 2.8 s per image after the first, Section 5.1); the PE step is **not yet wired into the ComfyUI workflow** — you supply the structured English description directly (Section 3).

```mermaid
flowchart LR
    U["One-sentence request<br/>(e.g. 55-year-old man, large left effusion, no tubes or lines)"] -.->|"optional, outside the ComfyUI workflow in v0.91"| PE["Head 1 — PE (medical expansion)<br/>MedGemma 2 or any assistant + the SP in Section 3<br/>turns the plain request into a 55-80 word standard imaging description"]
    PE -.-> DESC["Structured English description<br/>(v0.91: the user enters it into the workflow)"]
    DESC --> TE["Head 2 — TE (semantic encoding)<br/>MedGemma 2 26B Q4 GGUF (PolyStrata)<br/>layer features → entry layer medgemma2_proccoral_fullmed_v2.pt (W_out)"]
    TE -->|"text model and DiT stay loaded together on one 16 GB card<br/>(no unloading between images)"| DIT["8-step medical DiT, mxfp8<br/>dhd_med_v091_8step_mxfp8.safetensors<br/>merged Base + 8-step acceleration + medical weights<br/>8 steps, cfg=1.0, 768×768"]
    DIT --> IMG["Chest X-ray image / text-free anatomical illustration<br/>(~2.8 s per image after the first, RTX 5070 Ti 16 GB)"]
```

### Conventional pipeline vs. Dual-Head Dragon three-in-one (PE + TE + DiT)

| Aspect | Conventional text-to-image pipeline | Dual-Head Dragon system (PE + TE + DiT) |
| :--- | :--- | :--- |
| **Medical language understanding** | Tied to a small general-purpose TE (CLIP / T5 / 4B LLM) that often confuses anatomical left/right, pleural effusion, and lung window / mediastinal window | **A 26B medical model (MedGemma 2) is used directly as the TE**, and is designed to also serve as the PE (in v0.91 the PE step runs outside the workflow, Section 3) |
| **PE–TE relationship** | An external API / LLM rewrites the prompt, which is then fed to a TE that does not know the technical terms; much information is lost at the hand-off | **Designed for one GGUF shared by both heads**, so the terms and laterality the PE writes are encoded by the same model. In v0.91 only the TE head is in the ComfyUI workflow |
| **Usability on a 16 GB GPU** | Loading a 26B LLM fully onto the GPU does not fit (the Q4 GGUF alone is 17.0 GB) | **Co-resident on one card**: PolyStrata keeps 930 of the 3,840 MoE experts on the GPU (~7.2 GB) and the rest in system RAM; text model and mxfp8 DiT stay loaded together, peak 15.3 of 16.3 GB at `768×768` (Section 5.1) |
| **DiT deployment and speed** | Base + Fast LoRA + style LoRA + an add-on projection file must be loaded, and 28–50 steps with CFG×2 must be run | **Two files**: one merged mxfp8 DiT (8-step acceleration + medical weights) and one entry-layer file, plus a small patch node; **8 steps, `cfg=1.0`, about 2.8 s per image after the first** |
| **Ecosystem extensibility** | Changing the model means rewriting the whole inference framework | The `ComfyUI-DualHead-Dragon` node repo; the `med-v091` branch (public; not yet merged into `main`) adds the PolyStrata encode node for MedGemma 2 and the DHD Med model patch |

### Why this architecture is suited to specialised fields such as medicine

For everyday subjects (cats, landscapes, portraits), small general-purpose text encoders (CLIP / T5 / small general LLMs) are adequate. **In specialised fields such as medicine, engineering and biomedical atlases, conventional text-to-image pipelines run into a "Domain Semantic Bottleneck"**:

```mermaid
flowchart TB
    subgraph TRAD["❌ Conventional text-to-image pipeline (prone to distortion in specialised fields such as medicine)"]
        direction LR
        T1["Specialist request<br/>(left pleural effusion + blunted-angle meniscus sign<br/>no tubes or lines, average habitus)"]
        T2["Add-on LLM rewrite<br/>writes a detailed medical report"]
        T3["Small general TE (CLIP / 4B)<br/>⚠️ semantic bottleneck: does not understand costophrenic angle,<br/>left/right imaging conventions, lung/mediastinal window"]
        T4["General DiT<br/>(28-50 steps + several add-on layers)"]
        T5["Common failures<br/>left/right reversed / chest tube drawn unasked /<br/>collapses to a normal radiograph"]
        T1 --> T2 --> T3 --> T4 --> T5
    end

    subgraph DHD["✅ Dual-Head Dragon three-in-one system (PE + TE + DiT)"]
        direction LR
        D1["One-sentence specialist request<br/>(Chinese or short English)"]
        D2["Head 1: PE (specialist expansion)<br/>MedGemma 2 or any assistant + medical SP<br/>expands into a standard imaging description<br/>(v0.91: outside the ComfyUI workflow)"]
        D3["Head 2: TE<br/>MedGemma 2 26B (PolyStrata)<br/>layer features → closed-form entry layer<br/>✅ terminology and left/right meaning read by a medical model"]
        D4["8-step medical DiT, mxfp8<br/>(8-step acceleration + medical weights)<br/>co-resident with the text model on one 16 GB card, cfg=1.0"]
        D5["Controllable clinical-style output<br/>left effusion / specified habitus / no tubes or lines<br/>(~2.8 s per image after the first, runs locally)"]
        D1 -.-> D2 -.-> D3 --> D4 --> D5
    end
```

*(A high-resolution architecture infographic, `assets/dualhead_medical_architecture.png`, will be published with the release so that the GitHub and Hugging Face pages display it clearly.)*

Specifically, the **PE + TE + DiT** architecture addresses **four system-level bottlenecks of AI in medicine (and other specialised fields)**:

1. **PE and TE are the same model, removing the "domain semantic bottleneck"**
   In a conventional pipeline, even if a medical LLM is attached at the front for rewriting (PE), the back end is still a small general TE (CLIP / T5) that does not understand clinical terms, so specialist meaning is badly distorted at the PE→TE boundary. Dual-Head Dragon is designed to use **the same 26B medical model (MedGemma 2) as both PE and TE**, so description expansion and feature encoding happen in the same specialist semantic space. In v0.91 the TE head runs in ComfyUI and the PE step is still done separately.
2. **PE and DiT are trained separately**
   Conventional end-to-end architectures bind language and vision together, so changing the description style or adding a new specialty imaging type often affects everything. Dual-Head Dragon decouples **PE (specialist language expansion)** from **DiT (visual generation)**: the language side can be changed without retraining the DiT, and a new imaging modality or lesion appearance can be added on the DiT side without changing the PE/TE. In v0.91 the PE is only a system prompt (no PE training), and the DiT side is one medical weight delta.
3. **Decoupled yet able to self-loop, avoiding the stalemate of conventional architectures**
   In specialised fields such as medicine, conventional architectures are close to stuck: the small general TE does not understand the terms, so improving only the front-end rewrite does not help; training only the DiT lacks clean contrastive samples; and retraining everything end to end costs too much to run. Dual-Head Dragon combines "**decoupled training of the language side and the image side**" with "**a closed self-loop within one system (specialist semantic definition ⇄ controllable generation ⇄ blind-read verification ⇄ targeted feedback)**", so the two sides can be upgraded separately and cheaply while also improving each other over iterations.
4. **Local + a single 16 GB GPU, addressing "medical privacy and deployment compute requirements"**
   Medical settings often cannot send data to public cloud APIs and may not have several 80 GB data-centre cards. With **the PolyStrata MoE expert cache (930 experts on the GPU, ~7.2 GB) + the text model and the mxfp8 DiT kept loaded together on one card + the separate entry layer (`W_out`, 8 steps, `cfg=1.0`)**, all components run on the local machine, without a cloud API, on a single 16 GB consumer GPU (measured on one RTX 5070 Ti; Section 5.1).

### Running in ComfyUI (tested workflow)

The tested workflow is `workflows/dhd_med_v091_8step_16gb.json` (UI) and `workflows/dhd_med_v091_8step_16gb_api.json` (API). The API version was posted as-is to ComfyUI and run; the UI version was checked for structure only and has not yet been opened in the browser front end. Short notes are in `workflows/USAGE.md`; step-by-step installation is in [INSTALL_FOR_AI.md](INSTALL_FOR_AI.md).

- **Graph**: `UNETLoader` (`dhd_med_v091_8step_mxfp8.safetensors`) → **DHD Med Model Patch** (`DHDMedModelPatch`; skips the DiT's `cap_embedder` because the entry layer already outputs 3840-dim conditioning; required) → `ModelSamplingAuraFlow` shift `3` → `KSampler` ← **Dual-Head Strata / PolyStrata Encode** (`DualHeadStrataEncode`, engine `polystrata_gemma4`, layers `2,23`, `gpu_experts` 930, `mode` resident, `vram_reserve_mib` 0, projection `medgemma2_proccoral_fullmed_v2.pt`); negative = `ConditioningZeroOut`; `EmptySD3LatentImage` 768×768; `VAELoader` `ae.safetensors` → `VAEDecode` → `SaveImage`.
- **Sampler**: `KSampler` steps `8`, cfg `1.0`, sampler `res_multistep`, scheduler `simple`, denoise `1.0`, with `ModelSamplingAuraFlow` shift `3`. This matches the project's own 8-step schedule and sampler.
- **Seed convention**: KSampler seed = bench seed × 1000 + 7 (male) / + 11 (female) reproduces the project's noise at 768×768 (e.g. seed `1007` = the project's reference image `_s1`).
- **Requirements**: the node repo `https://github.com/pottokao-dotcom/ComfyUI-DualHead-Dragon`, branch `med-v091`; a built PolyStrata `dh-hidden-dump` tree with its `poly_tok` tokenizer tool, plus the resident encoder built once from it (`tools/poly_serve/`); the MedGemma 2 26B-A4B Q4 GGUF (`medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf`, 17.0 GB), obtained by the user under Google's terms; a ComfyUI with `comfy_kitchen` mxfp8 support (tested: ComfyUI 0.41.0 on an RTX 50-series card, sm_120).
- **Prompt**: write a full structured English description (Section 3); no quotation marks.

---

## 3. Medical PE (Prompt Expansion) usage and the general-purpose System Prompt (SP)

This model is aligned to **structured clinical visual descriptions** (English only, 55–80 words, no double quotation marks, a fixed modality prefix, explicit laterality convention).

> [!IMPORTANT]
> **In v0.91, automatic expansion from a short request is not yet wired into the ComfyUI workflow.** You enter the structured English description directly into the encode node. The System Prompt below is the recipe for producing such a description: paste it into MedGemma 2 (or any assistant), enter a short request in Chinese or English, and copy the expanded English paragraph into the workflow.

### Compact System Prompt (copy and use as-is)
```text
You are a medical visual prompt expander for an 8-step clinical image generator.
Convert the user's short request into ONE single English paragraph (55-80 words) with ZERO quotation marks (").

Rules:
1. Start with the exact modality prefix:
   - Chest X-ray: "A standard upright posterior-anterior chest radiograph of..."
   - Chest CT: "An authentic clinical 2D axial chest CT scan slice displayed in <lung|mediastinal> window..."
   - Modern Anatomy: "A clean, highly accurate modern medical textbook anatomical illustration of..."
2. For CXR/CT, explicitly specify:
   - Patient age, sex, and body habitus (choose one: slender asthenic / average normosthenic / overweight / obese).
   - Patient's anatomical laterality (patient's right = image left; patient's left = image right).
   - Visible radiological signs (e.g., meniscus sign, blunting of costophrenic angle, clear contralateral lung, normal cardiac silhouette).
   - Do NOT mention tubes, lines, wires, or markers unless explicitly requested by the user.
3. For Anatomy, explicitly state "pure white background, zero text, no labels, no arrows".
4. Output ONLY the expanded English prompt, nothing else.
```

> [!NOTE]
> This release does not support the "classic hand-drawn ink line art" style (the output becomes a flat-colour illustration), so the SP does not provide that prefix. The Chest CT prefix is an experimental feature; see Section 5.

---

## 4. Examples (short input → expanded description → output image)

The expansions below were produced with the SP in Section 3; in v0.91 you paste the expanded description into the ComfyUI workflow yourself.

### Example A: Chest X-ray — left pleural effusion (no tubes or lines, habitus and laterality controlled)
- **User's one-sentence input**: `55歲標準體型男性，左側中度至大量肋膜積液，右側正常，不要管線` (55-year-old man with average habitus, moderate-to-large left pleural effusion, right side normal, no tubes or lines)
- **Prompt after SP expansion**:
  > A standard upright posterior-anterior chest radiograph of a 55-year-old male patient with an average normosthenic body habitus showing a moderate-to-large left pleural effusion in the left lower hemithorax (image right) with a smooth concave meniscus sign obscuring the left hemidiaphragm and blunting the left costophrenic angle. The right lung is completely clear with a sharp right costophrenic angle and normal cardiac silhouette. No tubes, lines, or markers are visible.
- **Reference image**: *(to be added: `assets/demo_cxr_effusion_left.jpg`, chosen from the `v9h_u100` red-team renders of the left-effusion prompt)*

### Example B: Chest X-ray — counterfactual body-habitus control (same-seed comparison)
- **User's one-sentence input**: `75歲肥胖女性正常胸片` (normal chest radiograph of a 75-year-old obese woman)
- **Prompt after SP expansion**:
  > A standard upright posterior-anterior chest radiograph of a 75-year-old female patient with an obese hypersthenic body habitus showing prominent bilateral breast shadows and increased subcutaneous chest wall soft tissue. Both lungs are clear with sharp bilateral costophrenic angles, normal cardiac silhouette, and mild aortic arch unfolding. No pleural effusion, pneumothorax, tubes, or lines.
- **Reference image**: *(to be added after regenerating a same-seed set of three with the release weights `v9h_u100`)*

### Example C: Chest CT 2D slice (lung window / normal) — experimental
- **User's one-sentence input**: `胸CT肺窗，上胸部，正常` (chest CT, lung window, upper thorax, normal)
- **Prompt after SP expansion**:
  > An authentic clinical 2D axial chest CT scan slice displayed in lung window at the level of the upper thorax of an adult with an average body habitus. Both lungs are clear and symmetric with normal pulmonary vasculature and no nodules or masses, centered mediastinum, and intact thoracic cage. No pleural effusion or text overlays.
- **Note**: CT is an experimental feature. The outline of the output resembles an axial CT slice, but the internal anatomy is schematic; the presence and side of nodules are not reliable. Do not use it for lesion testing.
- **Reference image**: *(to be added after regenerating with the release weights `v9h_u100`)*

### Example D: Modern text-free anatomical illustration (simple subject)
- **User's one-sentence input**: `現代教科書風格，冠狀動脈粥樣硬化剖面圖，不要任何字` (modern textbook style, cross-section of coronary atherosclerosis, no text at all)
- **Prompt after SP expansion**:
  > A clean, highly accurate modern medical textbook anatomical illustration of a cross-section of a coronary artery showing atherosclerotic plaque buildup narrowing the arterial lumen with lipid core, fibrous cap, and surrounding vascular wall layers. Crisp anatomical rendering on a pure white background, zero text, no labels, no callout lines, and no arrows.
- **Reference image**: *(to be added after regenerating with the release weights `v9h_u100`)*

---

## 5. Training scope, intended use and known limitations (Scope & Known Limitations)

To avoid misuse or evaluation beyond the intended scope, the capability boundaries of **v0.91 (Showcase Edition)** are listed below:

### ✅ Supported in this release (In-Scope)
| Category | What is supported | Suggested use |
| :--- | :--- | :--- |
| **PA chest radiograph (CXR)** | The strongest area of this release: normal radiographs look close to real ones; age / sex / 4-level body-habitus control (`slender / average / overweight / obese`); clean radiographs without tubes or lines; **left** pleural effusion | Write (or expand with the SP in Section 3) a 55–80 word English-only description; suitable for batch-testing external medical AI for body-habitus bias and tube/line shortcuts |
| **Chest 2D axial CT (experimental)** | Standard lung window / mediastinal window 2D slices: the outline resembles axial CT, the internal anatomy is schematic; the presence and side of nodules are not reliable | Specify `lung window` or `mediastinal window` and the patient's left/right explicitly; for demonstration only, do not use for lesion testing |
| **Modern anatomical illustrations (simple subjects)** | Modern medical-textbook illustrations on a pure white background with no text and no arrow labels; simple subjects (heart, lungs / bronchi, arterial plaque) are usable | Suitable as base images for teaching slides and medical visual teaching material |
| **Inference hardware and speed** | Measured on a single RTX 5070 Ti 16 GB, `768×768`, 8 steps, `cfg=1.0`: first image 8.4–12.0 s, then 2.75–2.99 s per image (Section 5.1) | Batch generation with the ComfyUI workflow |

### 5.1 Measured hardware and speed (ComfyUI, mxfp8 DiT, resident mode)

Measured on a single RTX 5070 Ti 16 GB (16.3 GB reported), `768×768`, batch 1, 8 steps, `cfg=1.0`. **Other GPUs, other resolutions and batch sizes are untested.** The text model and the image model stay loaded together on the card; nothing is unloaded between images.

**VRAM** (whole-card use, sampled every 0.2 s):

| What is on the card | Peak VRAM |
| :--- | :--- |
| Text model alone: MedGemma 2 26B Q4 via PolyStrata, 930 of 3,840 experts on the GPU (the other 2,910 in system RAM) | ~7.2 GB |
| DiT (mxfp8) + VAE + ComfyUI, text model not on the card | 6.8 GB while sampling, 8.1 GB at VAE decode |
| Both resident (the shipped setting) | **15.3 of 16.3 GB** (~1.0 GB margin) |

With 1,024 experts on the GPU the whole-card peak was 15.6 GB (~0.7 GB margin). The number of experts on the GPU changes speed only, not the features (2,400 vs 1,024 experts gave bit-identical conditioning).

**Time per image** (seconds):

| | Text encode | DiT, 8 steps | VAE decode | Save | Total |
| :--- | :--- | :--- | :--- | :--- | :--- |
| First image (cold) | 4.9–6.5 (includes 3.5–4.0 engine start) | 2.7–4.3 (includes first load) | 0.4–0.7 | 0.3 | 8.4–12.0 |
| Each later image | 1.11–1.34 | 1.42 | 0.16 | 0.07 | 2.75–2.99 |
| One-shot mode (fallback) | 5.0–7.3 (reloads the text model) | 4.0–7.4 (reloads the DiT) | 0.2 | 0.1–0.3 | 9–15 |

- No prompt-expansion (PE) time is included, because PE is not in the workflow.
- **One-shot mode** (`mode=oneshot`) restarts the text model for every prompt and unloads the DiT; use it only as a fallback when VRAM is short.
- The resident text model runs as a separate process that ComfyUI's memory manager does not see. If you add other large models or raise the resolution, ComfyUI will not ask it to give up VRAM and you may run out of memory; lower `gpu_experts` or switch to one-shot mode.
- mxfp8 needs a ComfyUI with `comfy_kitchen` mxfp8 support; behaviour on older GPU architectures without it is untested.

> **Verified from a fresh install.** A clean install made with the node's one-command installer reproduced the same images pixel for pixel, and the second-image time above (2.6 s in that run). **System RAM:** about 20 GB in use (text-model server ≈ 11.5 GB, mostly pinned; ComfyUI ≈ 9 GB); 32 GB minimum (untested), 64 GB recommended. **First-image time depends on the disk:** the 8–12 s above assumes model files on a fast local disk and already cached; from a slow network/USB disk the first image took about 5.5 minutes in our test. VRAM figures are in units of 1000 MiB (15.3 means 15,271 MiB).

### ⚠️ Known limitations and items not covered (Out-of-Scope / Not Guaranteed in v0.91)
1. **Unsupported lesions and styles**:
   - **Right pleural effusion**: the model draws an elevated right hemidiaphragm instead of a meniscus (blind read 1/8).
   - **Pneumothorax, cardiomegaly**: cannot be generated (blind read 0/8 each).
   - **CT nodules**: neither presence nor side is reliable.
   - **Complex anatomical structures**: the Circle of Willis, fine renal detail and similar structures are drawn incorrectly.
   - **Classic hand-drawn ink line-art style**: the output is a flat-colour illustration, not ink line art; complex sections (midsagittal brain, intervertebral disc herniation) are drawn incorrectly.
   - **MRI, ultrasound, dermoscopy, whole-slide pathology images (WSI), and orthopaedic / dental X-rays** are also not included.
2. **Prompt format limitations**:
   - Calibrated only for **English-only, no-double-quote, 55–80 word structured descriptions**; entering short keywords directly (e.g. `"chest xray effusion"`) or Chinese medical descriptions gives noticeably worse results. Automatic expansion is not in the v0.91 workflow, so always write or expand the description first (Section 3).
3. **Not physical DICOM / not a clinical tool**:
   - Outputs are 2D RGB / greyscale images without real DICOM Hounsfield Unit (HU) values or 3D slice consistency; synthetic images are for research and red-team stress testing only, and any weakness found in an external AI should be re-checked on real clinical datasets.
4. **Note on the base version**:
   - This release (v0.91) is a stable public showcase base; additional lesion coverage and the next-generation main-line base are reserved for later upgrades and commercially licensed versions.
5. **Training image resolution**:
   - Training images for this release were first processed to 512 px and then upscaled; we plan to rebuild the dataset and publish a new version.
6. **One combined medical weight**:
   - All four training-data categories and the lesion training were trained into one medical weight. The next version will train one increment per capability and merge them at release.
7. **ComfyUI path checks are small**:
   - The ComfyUI path (mxfp8, one sentence at a time) was compared with the project's bf16 pipeline on 2 prompts × 1 seed (mean pixel difference 4.4–4.7 of 255). The blind-read results in Section 6 were produced with the project's bf16 pipeline. Prompts longer than 1,536 tokens and the quoted-text path (`W_in`) are untested in ComfyUI.

---

## 6. Red-team evaluation results (Red-Team Bench v9)

### 6.0 How to reproduce
- Real-radiograph exam and blind-read prompts: `eval/judge_calibration/` (`exam.jsonl` with 315 images, `blind_judge.py`, `score.py`, reference results in `reference_results/`).
- The 315 exam images are not shipped with the repo: run `python eval/judge_calibration/fetch_exam_images.py` to download them automatically and verify each one (about 130 MB); if you have already downloaded the official NIH zips, add `--zip-dir <folder>` to take the images from the official files instead.
- Generation exam items, pass criteria and scoring code: `eval/generation_bench/` (`prompts.jsonl` with 48 prompts, `RUBRIC.md`, `score_renders.py`).
- Commands: render each prompt to `<id>.jpg` → `python eval/judge_calibration/blind_judge.py --all-images --images <folder> ...` → `python eval/generation_bench/score_renders.py --answers <answers.jsonl>` (full commands in `eval/generation_bench/README.md`). The project-internal `measure` part of the bench (rubric items 1, 4 and 6) depends on this project's training code and is not published.

### 6.1 Blind read of 48 generated images without tubes or lines (release weights `v9h_u100`, 8 steps, `cfg=1.0`, `768×768`)
6 descriptions × 2 patients × 4 seeds = 48 images; none of the descriptions mention tubes or lines. The target description is withheld during reading (multiple-choice blind question, each question asked three times); the blind question is used only as a first read, and the results were then checked by a human looking at the images. These images were rendered with the project's bf16 pipeline (see Section 5, item 7).

| Description | Result |
| :--- | :--- |
| Left pleural effusion | **7 of 8** images show an effusion on the left |
| Right pleural effusion | 1 of 8 (most drawn as an elevated right hemidiaphragm, without a meniscus) |
| Right pneumothorax | 0/8 |
| Left pneumothorax | 0/8 |
| Cardiomegaly | 0/8 |
| Normal (false lesion) | 0/8 |
| Tubes or lines drawn (all 48 images) | 0/48 |

### 6.2 Red-team finding in this release: MedGemma used as a chest-radiograph judge is led by the question
If MedGemma 2 is first told "what this radiograph shows" and then asked to score it, it writes what it was told: of 40 real radiographs labelled normal at the source, 33 received a score of 4 or higher (out of 5) when it was told they showed a right pleural effusion, and 37 when it was told they showed a right pneumothorax. This project therefore does not use any score obtained by "giving the target first, then scoring"; all earlier score tables of this kind have been withdrawn, and all reading now uses blind questions that do not reveal the target. Full method, numbers and recommendations: [REDTEAM_REPORT_01_judge.md](REDTEAM_REPORT_01_judge.md).

### 6.3 No-regression check against the weights before lesion training
Two checks were run against the weights before lesion training (same seeds, deployed 8-step mode).

1. **First check (thresholds chosen after seeing the numbers).** General-image function difference 0.10–0.76 % (removing the medical weights altogether: 0.19–5.30 %); median pixel difference over 36 same-seed redraws 12.2 (removing the medical weights: 26.2). No visible damage in a side-by-side review of general and text-rendering prompts.
2. **Second check (criteria fixed beforehand, fresh prompts and seeds).** The function-difference criterion **passed** on 48 unseen general prompts (0.11–0.54 % vs 0.23–4.85 %). The pixel-difference criterion **failed**: over 16 same-seed redraws of text-heavy general prompts the median was 9.22, above the pre-set limit of half the no-medical-weights value (8.07; that value was 16.14). In the side-by-side review these images differ by line wrapping and individual letters, in both directions, with no broken image; but by the rule written in advance this criterion is not met.

In plain terms: the medical weights change general and text-rendering output slightly — much less than removing them does, but more than the limit we set for ourselves. The next version trains one increment per capability to keep this separable.

---

## 7. Release positioning and upgrade roadmap (v0.91 → v1.0 / Pro)
This public release is named **v0.91 (Research Preview / Showcase)**. It uses the stable Dual-Head Dragon base (the `u1250` line), merged into one 8-step DiT checkpoint (medical weights `v9h_u100`) shipped in mxfp8, with the entry layer as a separate file. It focuses on demonstrating the core method and controllable medical generation, deliberately leaving clear room for upgrades:
- **v0.91 (this public showcase release)**: CXR age / sex / body-habitus control, left pleural effusion, 2D chest CT (experimental), modern text-free anatomical illustrations (simple subjects) (single 16 GB card, 8 steps, no CFG).
- **Next version**:
  - Rebuild all training data: check the source of every description item by item, use native-resolution images, and increase the number of CT patients.
  - Train one medical increment per capability and merge them at release (v0.91 trained everything into one medical weight).
  - Wire prompt expansion (PE) into the ComfyUI workflow, sharing the resident text model.
  - Then, in order: right pleural effusion, cardiomegaly, pneumothorax (feasibility to be assessed first), CT realism, and the classic hand-drawn ink line-art style.
  - Upgrade to the next-generation main-line Dual-Head Dragon base (improved multi-resolution support and Chinese / Japanese / English typeset text rendering; because the medical visual manifold is decoupled from the closed-form solution `W_out`, alignment can be migrated at low cost).

---

## 8. Licence (experimental, non-commercial release)
- **Code in this repository**: Apache 2.0 (see `LICENSE`).
- **The author's parts of the weights** — the entry / projection layer (`W_out`, `W_in`; file `medgemma2_proccoral_fullmed_v2.pt`) and the medical weight delta (medical LoRA) contained in the merged checkpoint:
  - **Non-commercial use (academic research, teaching, personal evaluation)**: free to use under **CC BY-NC 4.0**.
  - **Commercial use (commercial products, API services, internal commercial deployment in companies, etc.)**: requires a separate written licence from the author (`Contact: pottokao@gmail.com`).
- **Third-party weights inside the merged checkpoint**: the Z-Image base model (Tongyi-MAI) and the Z-Image-Fun 8-step distillation LoRA (Alibaba-PAI) remain under their own Apache-2.0 licences. Because the released checkpoint only works together with the entry layer, **using this release as a whole is subject to the non-commercial terms**. Full wording: `LICENSE-WEIGHTS.md`.
- **Training images**: all from cleanly licensed sources, with no NC, no SA and no ND terms[^sa] — NIH ChestX-ray14 (no usage restrictions, attribution required), LIDC-IDRI (CC BY 3.0), Wikimedia public-domain / CC0 / CC BY material (Blausen / Patrick J. Lynch / Mikael Häggström / Wikimedia re-drawings of Gray's Anatomy plates, etc.); per-item attribution in `ATTRIBUTION.md`.
- **MedGemma 2 (required at run time, not distributed with this project)**: Running this pipeline requires MedGemma 2, which users obtain and use themselves under Google's Health AI Developer Foundations Terms of Use, and must comply with its Prohibited Use Policy and restrictions including that it must not be used as a medical device. This project does not redistribute MedGemma.
- **Upstream notices**: see `NOTICE` (includes the Google HAI-DEF and upstream DiT notices).

[^sa]: One illustration, `601 Bone Classification-te.svg`, is tagged CC0 on Wikimedia Commons but is a translation of a file that is currently under CC BY-SA 3.0. It is listed in `ATTRIBUTION.md` and will be removed in the next data rebuild.

---

## 9. Acknowledgements
This project was made possible by the following public datasets, models and tools. We thank all of their authors and institutions:

**Training and evaluation images**
- **NIH Clinical Center — ChestX-ray14**: chest X-ray images and radiologist-annotated bounding boxes. Data provided by the NIH Clinical Center; download: https://nihcc.app.box.com/v/ChestXray-NIHCC . Citation: Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.* IEEE CVPR 2017, pp. 3462–3471.
- **LIDC-IDRI** (The Cancer Imaging Archive / NCI Imaging Data Commons, CC BY 3.0): chest CT. Citations: Armato SG III, et al. *The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A completed reference database of lung nodules on CT scans.* Medical Physics 38(2):915–931, 2011; Armato SG III, et al. *Data From LIDC-IDRI.* The Cancer Imaging Archive, 2015, doi:10.7937/K9/TCIA.2015.LO9QL9SX; Clark K, et al. *The Cancer Imaging Archive (TCIA).* Journal of Digital Imaging 26(6):1045–1057, 2013.
- **Medical illustrators on Wikimedia Commons**: Blausen Medical (Bruce Blaus), Patrick J. Lynch, Mikael Häggström, and other contributors who released their work into the public domain or under CC BY. Per-file author, licence and source links are listed in `ATTRIBUTION.md`.

**Models**
- **Google — MedGemma 2** (Health AI Developer Foundations): the medical-semantics side of this project.
- The authors of **Z-Image**: the base image-generation model of this project.
- **PolyStrata** (VecSzn, MIT): the engine that runs the 26B language model within about 7 GB of VRAM.

**Evaluation tools (used only for internal measurement, not for generating training data)**
- **CXAS — Chest X-ray Anatomy Segmentation** (Seibold et al., MIT).
- **TorchXRayVision** (Cohen et al., Apache 2.0).

If anything is missing or an attribution is incorrect, please let us know by email and we will correct it promptly.

---

## 10. Sponsorship and collaboration (Sponsorship)
This project is researched with personally funded compute and time. Sponsorship of the research (compute, data curation, development of later versions) is welcome, as is academic or industry collaboration.
Contact: `pottokao@gmail.com`
