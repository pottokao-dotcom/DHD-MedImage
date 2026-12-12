# Weights licence — DHD-MedImage (Dual-Head Dragon MedImage) v0.91, experimental release

This is an **experimental, non-commercial** release.

## What is licensed by this project

The following parts are the author's own work and are licensed under
**CC BY-NC 4.0** (https://creativecommons.org/licenses/by-nc/4.0/):

1. **The entry / projection layer** (`W_out`, `W_in`) that connects the language model's
   hidden states to the image model. The pipeline cannot run without it.
2. **The medical weight delta** (the medical LoRA) contained in the merged checkpoint.

You may use them for academic research, teaching and personal evaluation.
**Commercial use** (products, API services, internal commercial deployment, etc.)
requires a separate written licence from the author: `pottokao@gmail.com`.

## What is not changed by this project

The merged checkpoint also contains third-party weights, which remain under their own licences:

- Z-Image base model (Tongyi-MAI) — Apache-2.0
- Z-Image-Fun 8-step distillation LoRA (Alibaba-PAI) — Apache-2.0

See `NOTICE` and `LICENSE` (Apache-2.0 text). Because the released checkpoint only works
together with the entry layer above, using this release as a whole is subject to the
non-commercial terms.

MedGemma 2 is not included; users obtain it themselves under Google's
Health AI Developer Foundations Terms of Use.

---

## 繁體中文（輔助翻譯，以英文為準）

本版為**試驗性、非商用**發布。

- **本專案授權的部分（作者自己的成果，CC BY-NC 4.0）：**
  1. **入口／投影層**（`W_out`、`W_in`），負責把語言模型的隱藏層接到畫圖模型；沒有它整套跑不起來。
  2. 融合權重檔裡的**醫療權重增量**（醫療 LoRA）。
  可用於學術研究、教學與個人評估；**商業使用**須另行取得作者書面授權：`pottokao@gmail.com`。
- **本專案沒有更動的部分：** 融合檔內含的 Z-Image 底模（Tongyi-MAI）與 8 步加速 LoRA（Alibaba-PAI）仍依各自的 Apache-2.0 授權，見 `NOTICE` 與 `LICENSE`。由於發布的權重必須搭配上述入口層才能運作，整包使用時適用非商用條款。
- MedGemma 2 不隨附，由使用者自行依 Google 的 Health AI Developer Foundations 條款取得。
