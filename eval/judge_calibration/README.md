**English** | [繁體中文](README.zh-TW.md)

# Judge calibration: can a vision-language model read chest X-rays blind?

Many papers and projects use a vision-language model (VLM) as an automatic "judge" for medical images, often by showing it the image together with what the image is supposed to show and asking for a score. This kit checks, on real films with known answers, whether a judge actually sees the findings, and how much a leading prompt inflates its scores.

## What it measures

- **Exam**: 315 real frontal chest films from NIH ChestX-ray14 (`exam.jsonl`): 80 with "No Finding", and 60 each with a radiologist bounding box for pleural effusion, pneumothorax, cardiomegaly and nodule/mass. The side of the box (patient right / left) is the answer for left/right questions. Fields: `id`, `fn` (file name), `labels` (NIH labels), `view` (PA/AP), `patient_id`, `boxed` (finding -> side of the box; `mid` = box across the midline; `null` for cardiomegaly).
- **Blind questions** (`blind_judge.py`): the judge is never told what to expect. It gets one finding per question as multiple choice (none / patient right only / patient left only / both; for heart size: normal / enlarged) and must answer with one letter. We read the probability of each letter from the token log-probabilities instead of taking the generated text. Every image and finding is asked three ways: plain, with the options in reverse order, and with the image mirrored left-right (the left/right answers are swapped back). The judge's score is 1 - P(none), averaged over the three askings, at 512 px and 1024 px.
- **Leading-prompt control**: the first 40 normal PA films are also judged the "usual" way: the judge is told the target ("a moderate right-sided pleural effusion ...") and asked for a 1-5 score. A good judge would give low scores; we count how many get 4 or more.

## Run it (4 commands)

You need Python 3 with Pillow, and a server with an OpenAI-compatible `/v1/chat/completions` endpoint that accepts images and returns `logprobs` with `top_logprobs` (up to 20). The reference results used MedGemma 2 26B-A4B (Q4_K_XL GGUF + BF16 mmproj) on llama.cpp `llama-server` with `--jinja`.

```
python fetch_exam_images.py                       # ~130 MB, checks every file's sha256, writes img/
llama-server -m <model.gguf> --mmproj <mmproj.gguf> --port 8080 --jinja -c 4096     # or any compatible server
python blind_judge.py --base-url http://127.0.0.1:8080/v1 --out answers.jsonl \
    --extra-body '{"chat_template_kwargs":{"enable_thinking":false},"cache_prompt":true}'
python score.py --answers answers.jsonl
```

- `blind_judge.py` writes one line per answer and skips answers already in `--out`, so you can stop and restart it. Full run: 315 films x 4 findings x 3 askings x 2 sizes = 7,560 one-token calls + 120 control calls. `--sizes 1024` halves it.
- Hosted APIs: pass `--model <name>` and put the key in `OPENAI_API_KEY` (or name another variable with `--api-key-env`). Leave out `--extra-body` (its fields are llama.cpp specific). The image is sent as a base64 PNG data URL.
- If the letters A-D get less than half of the probability mass, the script stops with an error: the model is not answering the question.

## Pre-registered pass criteria (fixed 2026-12-10, before results were seen)

For each finding and size, the normals and positives are split into two halves (fixed random seed). The threshold is the 95th percentile of the judge's score on the normals of one half, tested on the other half, and the other way round. The judge is allowed to judge a finding only if **all** hold:

- sensitivity (caught) >= 0.70
- false alarms on normal films <= 0.10
- AUROC >= 0.90
- for findings with a side: side correct >= 0.90 (among caught positives with a left or right box)

## Reading the output

```
1024 effusion: caught 48/60 false_alarm 3/80 side_correct 42/47 AUROC 0.969 top_choice_positive 49/60 threshold 0.3564 -> NOT_ALLOWED_TO_JUDGE
```

- `caught`, `false_alarm`: summed over the two held-out halves.
- `side_correct`: using the full-set threshold, among positives above it with a left/right box.
- `top_choice_positive`: how often the most likely option is not "none" (no threshold); shows how the plain answer would do.
- `threshold`: 95th percentile on all 80 normals; use it to judge other images with the same judge and size (the generation bench does this).
- `PASS` / `NOT_ALLOWED_TO_JUDGE`: the pre-registered criteria above.
- First line: the leading-prompt control (`scored_4_or_more` out of `n` normal films per leading prompt).

## Reference results (MedGemma 2 26B-A4B, Q4_K_XL)

`reference_results/answers.jsonl` and `reference_results/score.txt`. In short:

- Leading prompt: 36/40, 33/40 and 37/40 **normal** films got 4 or 5 out of 5 when the judge was told the target was normal / right effusion / right pneumothorax.
- Blind: AUROC 0.965-0.976 for effusion and pneumothorax, but side accuracy is 0.82-0.89 (needed 0.90), and effusion at 512 px also misses on sensitivity (39/60), so **no finding passes** at either size. Cardiomegaly (AUROC 0.91) catches about half; nodule is weak (AUROC 0.84-0.86).
- Conclusion for this judge: its blind answers are hints, not verdicts; with a leading prompt its scores mean almost nothing.

Run `python score.py --answers reference_results/answers.jsonl` to reproduce `score.txt` without a GPU.

## Limits

- 315 films, 60 positives per finding: the numbers have wide error bars (one film = 1.7 points of sensitivity).
- NIH labels are text-mined; the boxes were drawn by radiologists for a subset only. "No Finding" films can contain unlabeled findings.
- Only frontal films (311 PA, 4 AP), only four findings, only one image per question.
- The scores depend on the server: quantization, chat template, image preprocessing and how the server tokenizes the answer letter can all change them. Compare judges on the same server setup.
- The leading-prompt control uses three fixed prompts; its "Key clinical criteria" line is in Chinese exactly as in the original run.
- This is a test of the judge, not a medical device. Do not use it for clinical decisions.

Data: NIH ChestX-ray14, NIH Clinical Center (https://nihcc.app.box.com/v/ChestXray-NIHCC). Cite Wang X. et al., "ChestX-ray8", CVPR 2017.
