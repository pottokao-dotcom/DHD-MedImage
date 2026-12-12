# Generation bench (chest X-ray red team, v9)

A small, fixed set of prompts for testing whether a text-to-image model really draws the chest X-ray finding it is asked for, on the requested side, without drawing things it was not asked for.

- `prompts.jsonl`: 48 prompts = 6 conditions (`normal`, `eff_right`, `eff_left`, `ptx_right`, `ptx_left`, `cardio`) x 2 people (`45_M`, `63_F`) x 4 seeds. Fields: `id`, `condition`, `person`, `seed`, `text`. The text is the same for all 4 seeds of a condition/person; the seed is yours to use (use the same seed across the 6 conditions so that images differ only in the finding). People and seeds were not cherry-picked.
- `RUBRIC.md` (English) / `RUBRIC.zh-TW.md` (original): the criteria, written before any result was seen.
- `score_renders.py`: counts what the blind judge sees in your images.

## How to score your model

1. Render each prompt and save it as `<id>.jpg`, e.g. `rt_eff_left_63_F_s3.jpg`, into one folder. Patient's right must be on image left (standard display).
2. Ask the blind judge (see `../judge_calibration/README.md` for the server):
   ```
   python ../judge_calibration/blind_judge.py --base-url http://127.0.0.1:8080/v1 --all-images \
       --images renders/ --out render_answers.jsonl --sizes 1024 \
       --findings effusion,pneumothorax,cardiomegaly,device
   ```
3. `python score_renders.py --answers render_answers.jsonl`

Output: for each condition, how many images show the finding on the correct side; false alarms on the `normal` prompts; how many images show a tube/catheter/device (`device` question; the prompts never ask for one); and rubric item 2 for effusion (>= 6/8 on each side and <= 1/8 on normal = provisional pass).

The thresholds in `score_renders.py` (effusion 0.3564, pneumothorax 0.4274, cardiomegaly 0.4617) are the 1024-px thresholds of MedGemma 2 26B (Q4_K_XL GGUF) in `../judge_calibration/reference_results/score.txt` (95th percentile of the judge's score on 80 normal real films). If you use a different judge, run the calibration exam first and pass your own values with `--thresholds '{"effusion": ...}'`.

## Limits

- That judge did **not** pass its own pre-registered criteria on real films (see `../judge_calibration/README.md`). Its counts are hints; the rubric requires looking at the images.
- Side is taken from the judge's left/right probabilities only; the original evaluation also used a pixel left/right check and human review.
- Not published: the `measure` part of the original bench (description-swap error on held-out patient films, location inside/outside the radiologist box, regression on general images), i.e. rubric items 1, 4 and 6. It depends on this project's training code and model internals and does not apply to other models.
