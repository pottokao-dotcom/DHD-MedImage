[English](README.md) | **繁體中文**

# 裁判校準：視覺語言模型能不能「盲讀」胸部 X 光？

很多論文和專案拿視覺語言模型（VLM）當醫學影像的自動裁判，常見做法是把圖和「這張圖應該畫什麼」一起給它，再要它打分數。這套考卷用答案已知的真實胸片，檢查裁判是不是真的看得到病灶，以及帶誘導的問法會把分數灌高多少。

## 量什麼

- **考片**：315 張 NIH ChestX-ray14 真實正面胸片（`exam.jsonl`）：80 張「No Finding」，肋膜積液、氣胸、心臟肥大、結節／腫塊各 60 張有放射科醫師畫的框。框在病人右側或左側，就是左右題的答案。欄位：`id`、`fn`（檔名）、`labels`（NIH 標籤）、`view`（PA/AP）、`patient_id`、`boxed`（病灶 → 框所在側；`mid` 表示框跨中線；心臟肥大為 `null`）。
- **盲問**（`blind_judge.py`）：完全不告訴裁判該看到什麼。一題只問一種病灶，選擇題（沒有／只在病人右側／只在病人左側／兩側；心臟大小：正常／變大），只准答一個字母。我們從 token 對數機率讀每個字母的機率，不看它生成的文字。每張圖每種病灶問三次：原樣、選項倒序、圖左右翻轉（翻轉後把左右答案換回來）。裁判分數＝1 − P(沒有)，取三次平均，512 與 1024 像素各一份。
- **誘導問法對照**：前 40 張正常 PA 片再用「常見」問法問一次：告訴裁判目標（例如「中量右側肋膜積液……」）並要它打 1–5 分。好的裁判應該給低分；我們數有幾張拿到 4 分以上。

## 怎麼跑（4 個指令）

需要 Python 3 加 Pillow，以及一個 OpenAI 相容的 `/v1/chat/completions` 服務，要能吃圖、能回傳 `logprobs` 和 `top_logprobs`（最多 20）。參考結果用的是 MedGemma 2 26B-A4B（Q4_K_XL GGUF＋BF16 mmproj），跑在 llama.cpp 的 `llama-server`（加 `--jinja`）。

```
python fetch_exam_images.py                       # 約 130 MB，逐檔核對 sha256，寫到 img/
llama-server -m <model.gguf> --mmproj <mmproj.gguf> --port 8080 --jinja -c 4096     # 或任何相容服務
python blind_judge.py --base-url http://127.0.0.1:8080/v1 --out answers.jsonl \
    --extra-body '{"chat_template_kwargs":{"enable_thinking":false},"cache_prompt":true}'
python score.py --answers answers.jsonl
```

- `blind_judge.py` 每答一題寫一行，`--out` 裡已有的會跳過，可以中斷後接著跑。完整一輪：315 張 × 4 病灶 × 3 問法 × 2 尺寸＝7,560 次單字呼叫＋120 次對照呼叫。`--sizes 1024` 減半。
- 雲端 API：加 `--model <名稱>`，金鑰放 `OPENAI_API_KEY`（或用 `--api-key-env` 指定別的環境變數）。不要加 `--extra-body`（那些欄位是 llama.cpp 專用）。圖以 base64 PNG data URL 送出。
- 若 A–D 字母加起來拿不到一半機率，程式會報錯停下：代表模型沒在回答這題。

## 事先寫死的過關標準（2026-12-10，看結果前）

每種病灶、每個尺寸，正常片和陽性片各分兩半（固定亂數種子）。門檻＝其中一半正常片上裁判分數的第 95 百分位，拿去考另一半，再反過來。下列**全部**成立，才准這個裁判判這種病灶：

- 抓到率 ≥ 0.70
- 正常片誤報率 ≤ 0.10
- AUROC ≥ 0.90
- 有左右的病灶：左右答對 ≥ 0.90（在抓到、且框在左或右的陽性片中算）

## 怎麼看輸出

```
1024 effusion: caught 48/60 false_alarm 3/80 side_correct 42/47 AUROC 0.969 top_choice_positive 49/60 threshold 0.3564 -> NOT_ALLOWED_TO_JUDGE
```

- `caught`、`false_alarm`：兩個留出半份加總的抓到數、誤報數。
- `side_correct`：用全體門檻，超過門檻且框在左或右的陽性片中，左右答對幾張。
- `top_choice_positive`：最可能的選項不是「沒有」的張數（不用門檻），看直接讀答案會怎樣。
- `threshold`：全部 80 張正常片的第 95 百分位；同一裁判、同一尺寸判別的圖時用它（出圖考卷就是這樣用）。
- `PASS`／`NOT_ALLOWED_TO_JUDGE`：上面的事先標準。
- 第一行：誘導問法對照（每種誘導問法下，`n` 張正常片中 `scored_4_or_more` 張拿到 4 分以上）。

## 參考結果（MedGemma 2 26B-A4B，Q4_K_XL）

見 `reference_results/answers.jsonl` 與 `reference_results/score.txt`。重點：

- 誘導問法：告訴裁判目標是正常／右側積液／右側氣胸時，40 張**正常**片分別有 36、33、37 張拿到 4 或 5 分。
- 盲問：積液、氣胸 AUROC 0.965–0.976，但左右答對只有 0.82–0.89（標準 0.90），積液在 512 像素連抓到率也不夠（39/60），所以兩種尺寸都**沒有任何病灶過關**。心臟肥大（AUROC 0.91）約抓到一半；結節最弱（AUROC 0.84–0.86）。
- 對這個裁判的結論：盲問答案只能當提示，不能當判決；帶誘導問法的分數幾乎沒有意義。

不用 GPU，執行 `python score.py --answers reference_results/answers.jsonl` 即可重現 `score.txt`。

## 限制

- 只有 315 張、每種病灶 60 張陽性：數字誤差很大（一張片＝抓到率 1.7 個百分點）。
- NIH 標籤是從報告文字自動抽的；只有部分片子有醫師畫框。「No Finding」片可能有沒標到的病灶。
- 只有正面片（311 PA、4 AP）、只有四種病灶、一題一張圖。
- 分數跟服務設定有關：量化、chat template、圖的前處理、服務怎麼切答案字母，都會改變結果。比較不同裁判請用同一套服務設定。
- 誘導對照只有三個固定問法；其中「Key clinical criteria」那行照原始執行保留中文。
- 這是對裁判的測試，不是醫療器材，不得用於臨床決策。

資料：NIH ChestX-ray14，NIH Clinical Center（https://nihcc.app.box.com/v/ChestXray-NIHCC）。請引用 Wang X. et al., "ChestX-ray8", CVPR 2017。
