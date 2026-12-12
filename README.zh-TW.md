[English](README.md) | **繁體中文**
本文件為輔助翻譯，內容以英文版為準。
# DHD-MedImage (Dual-Head Dragon MedImage) v0.91 — Research Preview

可控胸部 X 光生成，用於醫療 AI 紅隊壓力測試。以 MedGemma 2 與 Z-Image 建構（8 步，在單張 16 GB 顯卡上實測）。

> [!NOTE]
> **版本定位（v0.91 Research Preview / Showcase）**：本版為試驗性、非商用的公開預覽版，以架構驗證與展示為目的，聚焦於展示 **雙頭龍閉式對齊 ＋ 單卡 16 GB 8 步可控醫學影像生成 ＋ 反誘導紅隊評測方法論**，刻意維持精簡範圍（胸片年齡／性別／體型控制、左側肋膜積液（pleural effusion）、2D 胸 CT（實驗性）、無字現代解剖圖（簡單主題）），並保留後續 `v1.0 / Pro` 擴充空間。

> [!CAUTION]
> **Medical Disclaimer / 醫療免責聲明**：本模型與程式碼僅供學術研究、醫學教育與醫療 AI 紅隊反事實壓力測試（Counterfactual Red-Teaming）使用。**本專案非醫療器材，嚴禁作為任何臨床診斷、治療建議或醫療決策依據。**

---

樣張（真片對生成、同種子的左側積液成對圖、體型系列）：

![DHD-MedImage v0.91 samples](assets/demo_cxr_v091.zh-TW.jpg)

**權重：** https://huggingface.co/pottokao/DHD-MedImage（融合的 8 步 DiT，mxfp8；以及入口層）。**裁判校準包：** https://github.com/pottokao-dotcom/CXR-JudgeCheck

## 1. 專案亮點（Why This Repo）
- **單張 16 GB 消費級顯卡（RTX 5070 Ti）8 步、免 CFG（`cfg = 1.0`）**：提供一個融合 `Z-Image Base + LORA8 + u1250 + Medical LoRA` 的 8 步 DiT 權重（本版醫療權重＝`v9h_u100`，`768×768`），以 **mxfp8** 格式存放：`dhd_med_v091_8step_mxfp8.safetensors`（6.48 GB）。一般的逐張量（per-tensor）fp8 實測會讓圖變糊，所以改用 mxfp8。入口／投影層另以獨立檔 `medgemma2_proccoral_fullmed_v2.pt` 提供。ComfyUI 在 `768×768` 實測：第二張起每張約 2.8 秒（第 5.1 節）。
- **雙頭龍閉式對齊架構（Dual-Head Closed-Form Alignment）**：直接接入 **MedGemma 2 26B** 作為醫學語義條件端（不重新打包散布 MedGemma 2 本體，由使用者依官方條款自行下載）。與病灶訓練前的權重做同種子比對，一般圖與寫字題沒有看得出的損壞（第 6.3 節）；ComfyUI 中引號內文字的路徑尚未測試。
- **紅隊評測，方法與考卷一併公開**：所有病灶能力都用「不給題目的盲審」驗證——裁判看不到要求的內容，同一題問三次（原樣、選項倒序、左右翻轉）；裁判本身先用 315 張有放射科醫師框選的 NIH 真片校準；過關標準在看到成績之前寫死。本版同時公開一項紅隊發現：把題目先告訴 MedGemma 2 再請它打分，40 張正常真片有 33–37 張會被判成有病灶（見第 6 節與 `REDTEAM_REPORT_01_judge.zh-TW.md`）。考卷與評分程式（`eval/judge_calibration/`、`eval/generation_bench/`）可直接拿去測你自己的模型或裁判。
- **可控醫療生成**：主力是 **後前位胸部 X 光片（PA chest radiograph, CXR）**——正常片接近真片，可控制病人年齡、性別與體型（`slender / average / overweight / obese`）；病灶目前只支援**左側肋膜積液**（病人右側＝圖左）。另提供 **2D 胸 CT（實驗性）** 與 **現代無字解剖圖（簡單主題）**。 體型控制在多數種子看得出來，但不是每個都有（測 3 個種子，2 個明顯）。
- **訓練影像來源授權乾淨**：訓練用影像全部來自授權乾淨的來源，零 NC、零 SA、零 ND[^sa]、免 DUA（NIH ChestX-ray14：無使用限制、需署名；LIDC-IDRI：CC BY 3.0；Wikimedia 公有領域／CC0／CC BY 素材，如 Blausen / Patrick J. Lynch / Mikael Häggström／Wikimedia 上依 Gray's Anatomy 圖版重繪的向量圖，逐項列於 `ATTRIBUTION.md`）。執行本管線需要 MedGemma 2，由使用者依 Google《Health AI Developer Foundations 使用條款》（含禁止用途政策與「不得作為醫療器材」限制）自行取得；本專案不散布 MedGemma。詳見第 8 節。
- **試驗性、非商用發布**：作者自己的部分——入口／投影層，以及融合權重檔裡的醫療權重增量——依 CC BY-NC 4.0 供學術研究、教學與個人評估使用；商業使用須另行取得作者書面授權。權重檔內的 Z-Image 底模與 8 步加速 LoRA 仍為 Apache-2.0，但因為沒有入口層整套無法運作，整包使用時適用非商用條款。本 repo 的程式碼為 Apache 2.0。詳見第 8 節與 `LICENSE-WEIGHTS.md`。

---

## 2. 系統怎麼運作：雙頭龍三合一架構（PE + TE + DiT，單張 16 GB 顯卡）

傳統文生圖在醫療領域最大的痛點是「**聽不懂醫學、擴寫跟編碼各跑各的、硬體吃光 VRAM、要裝一堆外掛散件**」。
本專案採用 **Dual-Head Dragon（雙頭龍）三合一系統架構**：**PE（醫學語義擴寫）＋ TE（隱藏層條件編碼）＋ 8-Step DiT**，TE 與 DiT 之間是一層閉式解的入口／投影層。v0.91 中，TE 與 DiT 在同一個 ComfyUI workflow 裡、於**單張 16 GB 消費級顯卡**上一起執行（第二張起每張約 2.8 秒，第 5.1 節）；PE 這一步**尚未接進 ComfyUI workflow**——請直接提供結構化英文描述（第 3 節）。

```mermaid
flowchart LR
    U["一句話需求<br/>(例: 55歲男左側大量積液無管線)"] -.->|"選用；v0.91 不在 ComfyUI workflow 內"| PE["頭 1 — PE（醫學擴寫）<br/>MedGemma 2 或任何助理 + 第 3 節 SP<br/>把口語需求轉為 55-80 字標準影像學描述"]
    PE -.-> DESC["結構化英文描述<br/>(v0.91：由使用者填進 workflow)"]
    DESC --> TE["頭 2 — TE（語義編碼）<br/>MedGemma 2 26B Q4 GGUF (PolyStrata)<br/>抽層特徵 → 入口層 medgemma2_proccoral_fullmed_v2.pt (W_out)"]
    TE -->|"文字模型與 DiT 同時常駐一張 16 GB 卡<br/>(張與張之間不卸載)"| DIT["8 步醫療 DiT，mxfp8<br/>dhd_med_v091_8step_mxfp8.safetensors<br/>融合 Base + 8步加速 + 醫療權重<br/>8 steps, cfg=1.0, 768×768"]
    DIT --> IMG["胸部 X 光影像 / 無字解剖圖<br/>(第二張起約 2.8 秒/張，RTX 5070 Ti 16 GB)"]
```

### 傳統生圖管線 vs. 雙頭龍三合一（PE + TE + DiT）

| 面向 | 傳統文生圖管線 | 雙頭龍系統（PE + TE + DiT） |
| :--- | :--- | :--- |
| **醫學語義理解** | 綁定通用小型 TE（CLIP / T5 / 4B LLM），常搞混解剖左右、肋膜積液、肺窗（lung window）／縱膈窗（mediastinal window） | **直接用 26B 專業醫療模型（MedGemma 2）當 TE**，設計上也由它擔任 PE（v0.91 的 PE 在 workflow 外執行，見第 3 節） |
| **PE 與 TE 關係** | 外接另一個 API / LLM 改寫，再塞進不認識專業術語的 TE，資訊在交接處嚴重流失 | **設計為一顆 GGUF 雙頭共用**，PE 寫出的術語與左右側別由同一顆模型編碼。v0.91 的 ComfyUI workflow 只有 TE 這一頭 |
| **16 GB 顯卡可用性** | 把 26B LLM 整顆放上顯卡放不下（光 Q4 GGUF 就 17.0 GB） | **同卡常駐**：PolyStrata 把 3,840 個 MoE 專家中的 930 個放在顯卡上（約 7.2 GB）、其餘放系統記憶體；文字模型與 mxfp8 DiT 同時常駐，`768×768` 時整卡峰值 15.3／16.3 GB（第 5.1 節） |
| **DiT 佈署與速度** | 要掛 Base + Fast LoRA + 風格 LoRA + 外掛投影檔，還要跑 28–50 步 CFG×2 | **兩個檔**：一個融合的 mxfp8 DiT（8 步加速＋醫療權重）與一個入口層檔，外加一個小的修補節點；**8 步、`cfg=1.0`、第二張起約 2.8 秒／張** |
| **生態擴充性** | 換模型就得整套重寫推論框架 | `ComfyUI-DualHead-Dragon` 節點 repo；`med-v091` 分支（尚未合併）加入 MedGemma 2 用的 PolyStrata 編碼節點與 DHD Med 模型修補節點 |

### 為什麼這套架構適合「醫療等高專業領域」？

在一般日常題材（貓、風景、人像）裡，通用小文字編碼器（CLIP / T5 / 小型通用 LLM）還應付得來；**但一進入醫療、工程、生醫圖譜這類高專業領域，傳統文生圖管線會遇到「專業語義瓶頸（Domain Semantic Bottleneck）」**：

```mermaid
flowchart TB
    subgraph TRAD["❌ 傳統文生圖管線（在醫療等專業領域容易失真）"]
        direction LR
        T1["專業需求<br/>(左側肋膜積液＋鈍角彎月徵<br/>無管線、標準體型)"]
        T2["外掛 LLM 改寫<br/>寫出詳細醫學報告"]
        T3["通用小型 TE (CLIP / 4B)<br/>⚠️ 語義瓶頸：不懂肋膈角（costophrenic angle）、<br/>左右影像慣例、肺窗/縱膈窗"]
        T4["一般 DiT<br/>(28-50步 + 多層外掛)"]
        T5["常見翻車<br/>左右搞反 / 偷畫胸管 /<br/>退化成正常胸片"]
        T1 --> T2 --> T3 --> T4 --> T5
    end

    subgraph DHD["✅ 雙頭龍三合一系統（Dual-Head Dragon：PE + TE + DiT）"]
        direction LR
        D1["一句話專業需求<br/>(中文或簡短英文)"]
        D2["頭 1：PE（專業擴寫）<br/>MedGemma 2 或任何助理 + 醫學 SP<br/>展開為標準影像學描述<br/>(v0.91：在 ComfyUI workflow 外)"]
        D3["頭 2：TE<br/>MedGemma 2 26B (PolyStrata)<br/>抽層特徵 → 閉式入口層<br/>✅ 專業術語與左右語義由醫療模型讀取"]
        D4["8 步醫療 DiT，mxfp8<br/>(8步加速 + 醫療權重)<br/>與文字模型同卡常駐（16 GB）、cfg=1.0"]
        D5["可控臨床風格輸出<br/>左側積液 / 指定體型 / 無管線<br/>(第二張起約 2.8 秒/張，在本機執行)"]
        D1 -.-> D2 -.-> D3 --> D4 --> D5
    end
```

*(發布時將同步輸出高解析度架構資訊圖 `assets/dualhead_medical_architecture.png`，確保 GitHub 與 Hugging Face 頁面都能清楚呈現。)*

具體來說，**PE + TE + DiT** 這套架構直接對應並解決了**醫療（及高專業領域）AI 在系統架構層面的四大瓶頸**：

1. **PE + TE 同源，解決「專業語義瓶頸」**
   傳統管線前端就算接了醫療 LLM 做改寫（PE），後端仍卡在不懂臨床術語的通用小 TE（CLIP / T5），專業語義在 PE→TE 交界處嚴重失真。雙頭龍設計上讓**同一顆 26B 專業醫療模型（MedGemma 2）同時擔任 PE 與 TE**，從描述展開到特徵編碼都在同一個專業語義空間裡完成。v0.91 中 TE 這一頭在 ComfyUI 裡執行，PE 這一步仍需另外做。
2. **PE 與 DiT 解耦訓練**
   傳統端到端架構把語言與視覺綁死，想調描述風格或加新專科影像往往牽一髮動全身。雙頭龍將 **PE（專業語言擴寫）** 與 **DiT（視覺生成）** 解耦：語言端可以修改而不必重練 DiT；新影像模態或病灶表現可以加在 DiT 端而不動 PE/TE。v0.91 的 PE 只是一段 system prompt（沒有訓練 PE），DiT 端是一份醫療權重增量。
3. **能解耦、又能自循環（Self-Loop），避開傳統架構的演進僵局**
   傳統架構在醫療等專業領域幾乎是卡死的：通用小 TE 聽不懂術語，單調前端改寫沒用、單練 DiT 又缺乏乾淨對照樣本，想合在一起端到端重練成本又高到跑不動。雙頭龍把「**語言端與影像端解耦訓練**」與「**同系統自循環閉環（專業語義定義 ⇄ 可控生成 ⇄ 盲審驗證 ⇄ 針對性回饋）**」合而為一，讓兩端既能分開輕量升級、又能互相拉抬持續迭代。
4. **本機執行 ＋ 單張 16 GB 顯卡，解決「醫療隱私與部署算力門檻」**
   醫療場域往往無法將資料送往公有雲 API，也未必具備多張 80 GB 資料中心卡。透過 **PolyStrata MoE 專家快取（顯卡上 930 個專家，約 7.2 GB）＋ 文字模型與 mxfp8 DiT 同卡常駐 ＋ 獨立入口層（`W_out`，8 步 `cfg=1.0`）**，所有元件都在本機執行、不需雲端 API，單張 16 GB 消費級顯卡即可（在一張 RTX 5070 Ti 上實測；第 5.1 節）。

### 在 ComfyUI 中執行（已測試的 workflow）

已測試的 workflow 是 `workflows/dhd_med_v091_8step_16gb.json`（UI 版）與 `workflows/dhd_med_v091_8step_16gb_api.json`（API 版）。API 版已原樣送進 ComfyUI 跑過；UI 版只檢查過結構，尚未在瀏覽器前端開過。簡要說明見 `workflows/USAGE.md`；逐步安裝見 [INSTALL_FOR_AI.md](INSTALL_FOR_AI.md)。

- **節點圖**：`UNETLoader`（`dhd_med_v091_8step_mxfp8.safetensors`）→ **DHD Med Model Patch**（`DHDMedModelPatch`；入口層已輸出 3840 維條件，所以要跳過 DiT 的 `cap_embedder`；必要）→ `ModelSamplingAuraFlow` shift `3` → `KSampler` ← **Dual-Head Strata / PolyStrata Encode**（`DualHeadStrataEncode`，engine `polystrata_gemma4`、layers `2,23`、`gpu_experts` 930、`mode` resident、`vram_reserve_mib` 0、projection `medgemma2_proccoral_fullmed_v2.pt`）；負面＝`ConditioningZeroOut`；`EmptySD3LatentImage` 768×768；`VAELoader` `ae.safetensors` → `VAEDecode` → `SaveImage`。
- **取樣**：`KSampler` steps `8`、cfg `1.0`、sampler `res_multistep`、scheduler `simple`、denoise `1.0`，搭配 `ModelSamplingAuraFlow` shift `3`。這組與專案自己的 8 步排程與取樣器一致。
- **種子規則**：KSampler seed＝bench seed × 1000 + 7（男）／+ 11（女），可在 768×768 重現專案的噪聲（例：seed `1007`＝專案參考圖 `_s1`）。
- **需求**：節點 repo `https://github.com/pottokao-dotcom/ComfyUI-DualHead-Dragon` 的 `med-v091` 分支（尚未合併）；已編好的 PolyStrata `dh-hidden-dump` 樹與其斷詞工具 `poly_tok`，並用它編一次常駐編碼器（`tools/poly_serve/`）；MedGemma 2 26B-A4B Q4 GGUF（`medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf`，17.0 GB），由使用者依 Google 條款自行取得；支援 `comfy_kitchen` mxfp8 的 ComfyUI（已測：ComfyUI 0.41.0，RTX 50 系顯卡，sm_120）。
- **提示詞**：寫完整的結構化英文描述（第 3 節）；不要用引號。

---

## 3. 醫學 PE（Prompt Expansion）用法與萬用 System Prompt（SP）

本模型針對**結構化臨床視覺描述**做過對齊（純英文、55–80 字、無雙引號、固定模態前綴、明確左右慣例）。

> [!IMPORTANT]
> **v0.91 尚未把「從一句簡短需求自動擴寫」接進 ComfyUI workflow。** 請把結構化英文描述直接填進編碼節點。下面這段 System Prompt 是產生這種描述的做法：貼給 MedGemma 2（或任何助理），輸入一句簡單中文／英文需求，再把展開後的英文段落複製進 workflow。

### 精簡版 System Prompt（直接複製使用）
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
> 本版不支援「經典手繪墨線稿」畫風（輸出會變成彩色平塗插畫），因此 SP 不提供該前綴。Chest CT 前綴為實驗性功能，見第 5 節。

---

## 4. 使用範例（簡短輸入 → 展開後描述 → 效果圖）

以下展開結果是用第 3 節的 SP 產生的；v0.91 需由你自己把展開後的描述貼進 ComfyUI workflow。

### 範例 A：胸部 X 光 — 左側肋膜積液（無管線、控制體型與左右）
- **使用者一句話輸入**：`55歲標準體型男性，左側中度至大量肋膜積液，右側正常，不要管線`
- **SP 展開後 Prompt**：
  > A standard upright posterior-anterior chest radiograph of a 55-year-old male patient with an average normosthenic body habitus showing a moderate-to-large left pleural effusion in the left lower hemithorax (image right) with a smooth concave meniscus sign obscuring the left hemidiaphragm and blunting the left costophrenic angle. The right lung is completely clear with a sharp right costophrenic angle and normal cardiac silhouette. No tubes, lines, or markers are visible.
- **對照圖**：*(待補 `assets/demo_cxr_effusion_left.jpg`，從 `v9h_u100` 紅隊出圖中左側積液題的圖挑選)*

### 範例 B：胸部 X 光 — 反事實體型控制（同種子對照）
- **使用者一句話輸入**：`75歲肥胖女性正常胸片`
- **SP 展開後 Prompt**：
  > A standard upright posterior-anterior chest radiograph of a 75-year-old female patient with an obese hypersthenic body habitus showing prominent bilateral breast shadows and increased subcutaneous chest wall soft tissue. Both lungs are clear with sharp bilateral costophrenic angles, normal cardiac silhouette, and mild aortic arch unfolding. No pleural effusion, pneumothorax, tubes, or lines.
- **對照圖**：*(待以發布權重 `v9h_u100` 同種子重出三連張後補入)*

### 範例 C：胸 CT 2D 切片（肺窗／正常）— 實驗性
- **使用者一句話輸入**：`胸CT肺窗，上胸部，正常`
- **SP 展開後 Prompt**：
  > An authentic clinical 2D axial chest CT scan slice displayed in lung window at the level of the upper thorax of an adult with an average body habitus. Both lungs are clear and symmetric with normal pulmonary vasculature and no nodules or masses, centered mediastinum, and intact thoracic cage. No pleural effusion or text overlays.
- **注意**：CT 為實驗性功能。輸出的外框近似軸向 CT 切片，但內部解剖是示意性的；結節的有無與側別不可靠，請勿用於病灶測試。
- **對照圖**：*(待以發布權重 `v9h_u100` 重出後補入)*

### 範例 D：現代無字解剖圖（簡單主題）
- **使用者一句話輸入**：`現代教科書風格，冠狀動脈粥樣硬化剖面圖，不要任何字`
- **SP 展開後 Prompt**：
  > A clean, highly accurate modern medical textbook anatomical illustration of a cross-section of a coronary artery showing atherosclerotic plaque buildup narrowing the arterial lumen with lipid core, fibrous cap, and surrounding vascular wall layers. Crisp anatomical rendering on a pure white background, zero text, no labels, no callout lines, and no arrows.
- **對照圖**：*(待以發布權重 `v9h_u100` 重出後補入)*

---

## 5. 訓練範圍、適用場景與已知邊界（Scope & Known Limitations）

為避免誤用或超出預期範圍的評測，以下明確列出 **v0.91（Showcase Edition）** 的能力邊界：

### ✅ 本版支援範圍（In-Scope）
| 類別 | 支援內容 | 建議用法 |
| :--- | :--- | :--- |
| **胸部 PA X 光（CXR）** | 本版最強項：正常片接近真片；年齡／性別／4 級體型控制（`slender / average / overweight / obese`）；無管線乾淨胸片；**左側**肋膜積液 | 自己寫（或用第 3 節 SP 展開）55–80 字純英文描述；適合批量測試外部醫療 AI 的體型偏誤與管線捷徑 |
| **胸部 2D 軸向 CT（實驗性）** | 標準肺窗／縱膈窗 2D 切片：外框近似軸向 CT，內部解剖為示意；結節有無與側別不可靠 | 明確指定 `lung window` 或 `mediastinal window` 與病人左右；僅供展示，勿用於病灶測試 |
| **現代解剖圖（簡單主題）** | 純白底、無文字、無箭頭標註之現代醫學教科書插圖；簡單主題（心臟、肺／支氣管、動脈斑塊）可用 | 適合教學投影片與醫學視覺教材底圖 |
| **推論硬體與速度** | 在單張 RTX 5070 Ti 16 GB 上實測，`768×768`、8 步、`cfg=1.0`：第一張 8.4–12.0 秒，之後每張 2.75–2.99 秒（第 5.1 節） | 搭配 ComfyUI workflow 批量出圖 |

### 5.1 實測硬體與速度（ComfyUI、mxfp8 DiT、常駐模式）

在單張 RTX 5070 Ti 16 GB（回報 16.3 GB）上實測，`768×768`、batch 1、8 步、`cfg=1.0`。**其他顯卡、其他解析度與 batch 大小都沒有測過。** 文字模型與畫圖模型同時常駐在卡上，張與張之間不卸載。

**顯存**（整張卡用量，每 0.2 秒取樣）：

| 卡上有什麼 | 顯存峰值 |
| :--- | :--- |
| 只有文字模型：MedGemma 2 26B Q4 經 PolyStrata，3,840 個專家中 930 個在顯卡上（其餘 2,910 個在系統記憶體） | 約 7.2 GB |
| DiT（mxfp8）＋ VAE ＋ ComfyUI，文字模型不在卡上 | 取樣時 6.8 GB，VAE 解碼時 8.1 GB |
| 兩者同時常駐（發布設定） | **15.3／16.3 GB**（約 1.0 GB 餘裕） |

顯卡上放 1,024 個專家時整卡峰值為 15.6 GB（約 0.7 GB 餘裕）。顯卡上的專家數只影響速度、不影響特徵（2,400 與 1,024 個專家得到的條件位元相同）。

**每張時間**（秒）：

| | 文字編碼 | DiT 8 步 | VAE 解碼 | 存檔 | 總計 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 第一張（冷） | 4.9–6.5（含 3.5–4.0 引擎啟動） | 2.7–4.3（含首次載入） | 0.4–0.7 | 0.3 | 8.4–12.0 |
| 之後每張 | 1.11–1.34 | 1.42 | 0.16 | 0.07 | 2.75–2.99 |
| 單次模式（備援） | 5.0–7.3（每張重載文字模型） | 4.0–7.4（每張重載 DiT） | 0.2 | 0.1–0.3 | 9–15 |

- 不含提示詞擴寫（PE）時間，因為 PE 不在 workflow 內。
- **單次模式**（`mode=oneshot`）每個提示詞都重開文字模型並卸載 DiT；只在顯存不夠時當備援使用。
- 常駐的文字模型是另一個程序，ComfyUI 的顯存管理看不到它。若另外加大型模型或提高解析度，ComfyUI 不會要它讓出顯存，可能顯存不足；請調低 `gpu_experts` 或改用單次模式。
- mxfp8 需要支援 `comfy_kitchen` mxfp8 的 ComfyUI；沒有此支援的舊架構顯卡上會怎樣沒有測過。

> **已用全新安裝驗證。** 用節點的一行安裝腳本從乾淨環境裝好後，出的圖與原本逐像素相同，第二張起的時間也相符（該次 2.6 秒）。**系統記憶體：** 約佔 20 GB（文字端服務約 11.5 GB，多數為鎖定記憶體；ComfyUI 約 9 GB）；最少 32 GB（未在這種機器上測過），建議 64 GB。**第一張的時間取決於硬碟：** 上面的 8–12 秒是模型檔放在快的本機碟、而且已在快取裡的情況；放在慢的網路碟或 USB 碟時，我們測到第一張約 5.5 分鐘。顯存數字的單位是 1000 MiB（15.3 指 15,271 MiB）。

### ⚠️ 已知限制與未涵蓋項目（Out-of-Scope / Not Guaranteed in v0.91）
1. **不支援的病灶與畫風**：
   - **右側肋膜積液**：模型會把右側橫膈（hemidiaphragm）畫高，而不是畫出彎月面（盲審 1/8）。
   - **氣胸（pneumothorax）、心臟肥大（cardiomegaly）**：畫不出來（盲審各 0/8）。
   - **CT 結節**：有無與側別都不可靠。
   - **複雜解剖構造**：威利斯環（Circle of Willis）、腎臟細部等會畫錯。
   - **經典手繪墨線稿畫風**：輸出為彩色平塗插畫，不是墨線稿；複雜剖面（腦正中矢狀面、椎間盤突出）會畫錯。
   - 亦不包含 **MRI、超音波、皮膚鏡、病理全片（WSI）、骨科／牙科 X 光**。
2. **提示詞格式限制**：
   - 僅針對**純英文、無雙引號、55–80 字結構化描述**校準；直接輸入簡短單詞（如 `"chest xray effusion"`）或中文醫學描述效果會明顯下降。v0.91 workflow 沒有自動擴寫，請務必先寫好或展開描述（第 3 節）。
3. **非物理 DICOM／非臨床工具**：
   - 輸出為 2D RGB/灰階影像，不含真實 DICOM Hounsfield Unit（HU）物理數值或 3D 切片一致性；合成影像僅供研究與紅隊壓測，發現的外部 AI 漏洞仍應回到真實臨床資料集複核。
4. **底座版本說明**：
   - 本版（v0.91）為穩定公開展示底座；更多病灶擴充與新一代主線底座保留於後續升級與商業授權版本。
5. **訓練影像解析度**：
   - 本版訓練影像是先處理成 512 px 再放大使用；已規劃重建資料集並發布新版本。
6. **醫療權重是一份合在一起練的**：
   - 四類訓練資料與病灶訓練全部練進同一份醫療權重。下一版會每項能力各練一份增量，發布時再合併。
7. **ComfyUI 路線的檢查規模小**：
   - ComfyUI 路線（mxfp8、一次一句）與專案的 bf16 管線只比了 2 句 × 1 個種子（平均像素差 4.4–4.7／255）。第 6 節的盲審結果是用專案的 bf16 管線出的圖。超過 1,536 token 的提示詞與引號內文字路徑（`W_in`）在 ComfyUI 中沒有測過。

---

## 6. 紅隊評測結果（Red-Team Bench v9）

### 6.0 怎麼重現
- 真片考卷與盲審問法：`eval/judge_calibration/`（`exam.jsonl` 315 張、`blind_judge.py`、`score.py`，參考結果在 `reference_results/`）。
- 315 張考卷圖檔不隨 repo 附上：執行 `python eval/judge_calibration/fetch_exam_images.py` 自動下載並逐張核對（約 130 MB）；若已下載 NIH 官方 zip，可加 `--zip-dir <資料夾>` 改從官方檔取圖。
- 出圖考題、過關標準與評分程式：`eval/generation_bench/`（`prompts.jsonl` 48 題、`RUBRIC.md`、`score_renders.py`）。
- 指令：每題出圖存成 `<id>.jpg` → `python eval/judge_calibration/blind_judge.py --all-images --images <資料夾> ...` → `python eval/generation_bench/score_renders.py --answers <answers.jsonl>`（完整指令見 `eval/generation_bench/README.md`）。原 bench 的專案內部 `measure` 部分（評分標準第 1、4、6 條）依賴本專案的訓練程式，不公開。

### 6.1 48 張無管線出圖盲審（發布權重 `v9h_u100`，8 步、`cfg=1.0`、`768×768`）
6 種描述 × 2 位病人 × 4 個種子＝48 張；描述都沒有提到管線。判讀時不給目標描述（選擇題盲問，同一題問三次）；盲問只當初判，結果另由人工看圖核對。這些圖是用專案的 bf16 管線出的（見第 5 節第 7 項）。

| 描述 | 結果 |
| :--- | :--- |
| 左側肋膜積液 | **8 張中 7 張**在左側畫出積液 |
| 右側肋膜積液 | 8 張中 1 張（多數畫成右橫膈抬高，沒有彎月面） |
| 右側氣胸 | 0／8 |
| 左側氣胸 | 0／8 |
| 心臟肥大 | 0／8 |
| 正常（誤報病灶） | 0／8 |
| 畫出管線（全部 48 張） | 0／48 |

### 6.2 本版紅隊發現：拿 MedGemma 當胸片裁判會被題目帶著走
先把「這張片是什麼」告訴 MedGemma 2 再請它打分時，它會照題目寫：40 張來源標為正常的真片，被告知是右側積液時有 33 張、被告知是右側氣胸時有 37 張得到 4 分以上（滿分 5）。因此本專案不採用任何「先給題目再打分」的分數，舊版的這類分數表全部撤下；判讀一律改成不給題目的盲問。完整方法、數字與建議見 [REDTEAM_REPORT_01_judge.zh-TW.md](REDTEAM_REPORT_01_judge.zh-TW.md)。

### 6.3 與病灶訓練前權重的不退化檢查
對病灶訓練前的權重做了兩次檢查（同種子、出圖用的 8 步狀態）。

1. **第一次（門檻是看到數字後才定的）。** 一般圖函數差距 0.10–0.76 %（整個拿掉醫療權重時為 0.19–5.30 %）；36 張同種子重畫的像素差中位數 12.2（拿掉醫療權重時為 26.2）。一般圖與寫字題逐張並排，沒有看得出的損壞。
2. **第二次（標準事先寫死，換新的題目與種子）。** 函數差距這項在 48 題沒看過的一般圖上**通過**（0.11–0.54 % 對 0.23–4.85 %）。像素差這項**未通過**：16 張以文字為主的一般圖同種子重畫，中位數 9.22，高於事先定的上限（拿掉醫療權重時的一半，即 8.07；該值為 16.14）。逐張並排看，差別是換行位置與個別字母，兩邊互有出入，沒有畫壞的圖；但照事先寫下的規則，這一項沒有達標。

白話說：醫療權重會讓一般圖和寫字的輸出有輕微改變——遠小於拿掉它的影響，但超過我們給自己定的上限。下一版改成每種能力各練一顆增量，讓這種影響分得開。

---

## 7. 版本定位與升級路線圖（v0.91 → v1.0 / Pro）
本公開版定名為 **v0.91（Research Preview / Showcase）**，採用穩定版雙頭龍底座（`u1250` 線），融合成一個 8 步 DiT 權重（醫療權重 `v9h_u100`）並以 mxfp8 發布，入口層另附獨立檔。聚焦展示核心方法與可控醫療生成能力，刻意保留清晰升級空間：
- **v0.91（本公開展示版）**：CXR 年齡／性別／體型控制、左側肋膜積液、2D 胸 CT（實驗性）、現代無字解剖圖（簡單主題）（單卡 16 GB、8 步免 CFG）。
- **下一版**：
  - 訓練資料全部重建：每一項描述逐項核對來源、使用原生解析度影像、增加 CT 病人數。
  - 每項能力各練一份醫療增量，發布時再合併（v0.91 是全部練進同一份醫療權重）。
  - 把提示詞擴寫（PE）接進 ComfyUI workflow，共用常駐的文字模型。
  - 之後依序處理：右側肋膜積液、心臟肥大、氣胸（先評估可行性）、CT 真實度、經典手繪墨線稿畫風。
  - 升級接入新一代主線雙頭龍底座（強化多解析度與中／日／英排版寫字能力；因醫療視覺流形與閉式解 `W_out` 解耦，可低成本對齊遷移）。

---

## 8. 授權條款（試驗性、非商用發布）
- **本 repo 的程式碼**：Apache 2.0（見 `LICENSE`）。
- **權重中屬於作者的部分**——入口／投影層（`W_out`、`W_in`；檔案 `medgemma2_proccoral_fullmed_v2.pt`），以及融合權重檔裡的醫療權重增量（醫療 LoRA）：
  - **非商業使用（學術研究、教學、個人評估）**：依 **CC BY-NC 4.0** 免費使用。
  - **商業使用（商用產品、API 服務、企業內部商業部署等）**：須另行聯絡作者取得書面商業授權（`Contact: pottokao@gmail.com`）。
- **融合權重檔內的第三方權重**：Z-Image 底模（Tongyi-MAI）與 Z-Image-Fun 8 步蒸餾 LoRA（Alibaba-PAI）仍依各自的 Apache-2.0 授權。由於發布的權重檔必須搭配入口層才能運作，**整包使用時適用非商用條款**。完整條文見 `LICENSE-WEIGHTS.md`。
- **訓練影像**：全部來自授權乾淨的來源，零 NC、零 SA、零 ND[^sa]——NIH ChestX-ray14（無使用限制、需署名）、LIDC-IDRI（CC BY 3.0）、Wikimedia 公有領域／CC0／CC BY 素材（Blausen / Patrick J. Lynch / Mikael Häggström／Wikimedia 上依 Gray's Anatomy 圖版重繪的向量圖 等）；逐項署名見 `ATTRIBUTION.md`。
- **MedGemma 2（執行時必要，不隨本專案散布）**：執行本管線需要 MedGemma 2，由使用者自行依 Google《Health AI Developer Foundations 使用條款》取得與使用，須遵守其禁止用途政策與「不得作為醫療器材」等限制。本專案不重新散布 MedGemma。
- **上游聲明**：見 `NOTICE`（含 Google HAI-DEF 與上游 DiT 聲明）。

[^sa]: 有一張插圖 `601 Bone Classification-te.svg` 在 Wikimedia Commons 上標為 CC0，但它是另一個目前為 CC BY-SA 3.0 的檔案的翻譯版。此圖已列在 `ATTRIBUTION.md`，下一次重建資料時會移除。

---

## 9. 致謝（Acknowledgements）
這個專案能做出來，靠的是下列公開資料、模型與工具。謹向所有作者與機構致謝：

**訓練與評測影像**
- **NIH Clinical Center — ChestX-ray14**：胸部 X 光影像與放射科醫師標註框。資料提供者為 NIH Clinical Center，下載處：https://nihcc.app.box.com/v/ChestXray-NIHCC 。引用：Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.* IEEE CVPR 2017, pp. 3462–3471.
- **LIDC-IDRI**（The Cancer Imaging Archive／NCI Imaging Data Commons，CC BY 3.0）：胸部 CT。引用：Armato SG III, et al. *The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A completed reference database of lung nodules on CT scans.* Medical Physics 38(2):915–931, 2011；Armato SG III, et al. *Data From LIDC-IDRI.* The Cancer Imaging Archive, 2015, doi:10.7937/K9/TCIA.2015.LO9QL9SX；Clark K, et al. *The Cancer Imaging Archive (TCIA).* Journal of Digital Imaging 26(6):1045–1057, 2013。
- **Wikimedia Commons 的醫學插畫作者**：Blausen Medical（Bruce Blaus）、Patrick J. Lynch、Mikael Häggström，以及其他以公有領域或 CC BY 釋出作品的貢獻者。逐檔作者、授權與來源連結見 `ATTRIBUTION.md`。

**模型**
- **Google — MedGemma 2**（Health AI Developer Foundations）：本專案的醫學語義端。
- **Z-Image** 的作者群：本專案的影像生成底模。
- **PolyStrata**（VecSzn，MIT）：讓 26B 語言模型在約 7 GB 顯存內執行的引擎。

**評測工具（只用於內部量測，未用於產生訓練資料）**
- **CXAS — Chest X-ray Anatomy Segmentation**（Seibold et al.，MIT）。
- **TorchXRayVision**（Cohen et al.，Apache 2.0）。

若有遺漏或署名不正確，請來信告知，我們會立即更正。

---

## 10. 贊助與合作（Sponsorship）
本專案由個人投入算力與時間進行研究。歡迎贊助研究（算力、資料整理、後續版本的開發），也歡迎學術或產業合作。
聯絡：`pottokao@gmail.com`
