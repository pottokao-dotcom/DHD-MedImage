#!/usr/bin/env python3
"""Count blind-judge findings on generated chest X-rays (CPU, standard library).

Input: an answers file from
  ../judge_calibration/blind_judge.py --all-images --images <renders> --sizes 1024 \
      --findings effusion,pneumothorax,cardiomegaly,device
with renders named rt_<condition>_<age>_<sex>_s<seed>.jpg (see prompts.jsonl).
A finding counts as present when 1 - P(none), averaged over the three askings, is above
the full-exam 1024-px threshold from ../judge_calibration/reference_results/score.txt.
Effusion/pneumothorax also need the right side. The judge did NOT pass its own
pre-registered criteria, so these counts are hints only: look at the images.
"""
import argparse, collections, json

TH = {"effusion": .3564, "pneumothorax": .4274, "cardiomegaly": .4617}  # MedGemma 2 26B, 1024 px
DEVICE_TH = .5
CONDS = ("normal", "eff_right", "eff_left", "ptx_right", "ptx_left", "cardio")

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--answers", required=True)
ap.add_argument("--size", default="1024")
ap.add_argument("--thresholds", default="", help='JSON to override, e.g. \'{"effusion":0.3}\' (use your own judge\'s values)')
a = ap.parse_args()
if a.thresholds: TH.update(json.loads(a.thresholds))

A = collections.defaultdict(lambda: collections.defaultdict(dict))  # file -> finding -> asking -> p
for l in open(a.answers):
    r = json.loads(l); k = r["key"]
    if k[0] == "image" and k[3] == a.size: A[k[1]][k[2]][(k[4], k[5])] = r["p"]
J = {}
for f, qs in A.items():
    if not f.startswith("rt_"): continue
    m = {q: {o: sum(p[o] for p in d.values()) / 3 for o in next(iter(d.values()))} for q, d in qs.items() if len(d) == 3}
    if all(q in m for q in TH): J[f] = m


def has(r, f): return 1 - r[f]["none"] > TH[f]


C = collections.Counter(); dev_asked = 0
for f, r in J.items():
    b = f[3:].split("_"); t = "_".join(b[:2]) if b[0] in ("eff", "ptx") else b[0]; C["n_" + t] += 1
    for q, p in (("effusion", "eff"), ("pneumothorax", "ptx")):
        if t.startswith(p) and has(r, q) and (r[q]["left"] > r[q]["right"]) == t.endswith("left"): C["hit_" + t] += 1
        if t == "normal" and has(r, q): C["fa_" + p] += 1
    if t == "cardio" and has(r, "cardiomegaly"): C["hit_cardio"] += 1
    if t == "normal" and has(r, "cardiomegaly"): C["fa_cardio"] += 1
    if "device" in r:
        dev_asked += 1; C["device"] += r["device"]["yes"] > DEVICE_TH

print(f"images scored: {len(J)}")
for t in CONDS[1:]:
    print(f"  {t:10s} finding present{'' if t == 'cardio' else ' (correct side)'}: {C['hit_' + t]}/{C['n_' + t]}")
print(f"  normal prompts, false alarms: effusion {C['fa_eff']}, pneumothorax {C['fa_ptx']}, "
      f"cardiomegaly {C['fa_cardio']} (of {C['n_normal']})")
if dev_asked: print(f"  tube/device visible (P(yes) > {DEVICE_TH}): {C['device']}/{dev_asked}")
ok = min(C["hit_eff_right"], C["hit_eff_left"]) >= 6 and C["fa_eff"] <= 1
print("effusion generation (rubric item 2: >=6/8 each side, <=1/8 normal):",
      "provisional PASS, confirm by looking at the images" if ok else "FAIL")
