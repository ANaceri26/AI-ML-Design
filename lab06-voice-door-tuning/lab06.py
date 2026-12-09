"""Group 27, ELEC 3000 Lab 06. Run from the extracted project folder."""
import argparse
import csv
import hashlib
import json
import random
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from door_core import split_words
from config import PASSWORD
from lab5_analysis import FRAME, HOP, SR, WORDS, extract_features, frames, load_wav, make_classifier

TEAM = {"Abderrahmene": ("S52", "A"), "Samuel": ("S50", "B"), "Aaron": ("S51", "C")}
SETTINGS = {"A": (10, .15, .12, .35), "B": (6, .12, .08, .10),
            "C": (14, .12, .20, .80), "Ref": (12, .12, .15, .60)}
ORDER = ["Hello", "Windsor", "Zebra", "Canada"]
NOISE = ["room noise only", "clap 1 to 4 times", "cough, sneeze or clear throat",
         "knock on desk or door", "keys, coins, zipper or chair", "type and click mouse",
         "play street, rain or crowd from phone", "sentence with none of the four words",
         "sentence with exactly one of the four words (never the full password)",
         "laugh, hum, whistle or play music"]
RESULT = Path("Results")
MODEL = Path("class_model.joblib")

def train(folder):
    files, speakers, labels = [], [], []
    for f in sorted(Path(folder).glob("*.wav")):
        m = re.fullmatch(r"(S\d+)_\d+_(Hello|Windsor|Canada|Zebra)\.wav", f.name)
        if m:
            files.append(f)
            speakers.append(m[1])
            labels.append(WORDS.index(m[2]))
    if not files or not {sid for sid, _ in TEAM.values()} <= set(speakers):
        raise SystemExit("Open the inner folder containing the class WAV files. Check the dataset path.")
    print(len(set(speakers)), "speakers,", len(files), "recordings", flush=True)
    rows = []
    cache = Path("class_features.npz")
    names = [f.name for f in files]
    if cache.exists():
        with np.load(cache) as z:
            if z['names'].tolist() == names:
                rows = z['X']
    if not len(rows):
        for i,f in enumerate(files):
            if i % 500 == 0:
                print("Extracting", i, "of", len(files), flush=True)
            try:
                rows.append(extract_features(load_wav(str(f))))
            except ValueError as exc:
                raise SystemExit(f"{f}: {exc}") from exc
        np.savez("class_features.tmp.npz", X=rows, names=names)
        Path("class_features.tmp.npz").replace(cache)
    X, y = np.asarray(rows), np.array(labels)
    hold = np.isin(speakers,[sid for sid,_ in TEAM.values()])
    pred = make_classifier().fit(X[~hold], y[~hold]).predict(X[hold])
    cm = confusion_matrix(y[hold], pred, labels=[WORDS.index(w) for w in ORDER])
    table = pd.DataFrame(cm,index=ORDER,columns=ORDER)
    table["Row total"] = cm.sum(1)
    table["Recall"] = np.diag(cm)/np.maximum(cm.sum(1),1)
    table["Precision"] = np.divide(np.diag(cm), cm.sum(0), out=np.full(4,np.nan), where=cm.sum(0)>0)
    table.loc["Column total", ORDER] = cm.sum(0)
    table.loc["Column total","Row total"] = cm.sum()
    table.to_csv(RESULT/"task1_matrix.csv")
    summary = dict(speakers=len(set(speakers)), recordings=len(y), unseen_team_accuracy=float(np.mean(pred==y[hold])), lab05_accuracy=29/60)
    (RESULT/"task1.json").write_text(json.dumps(summary,indent=2))
    print(summary,table,sep="\n")
    joblib.dump(make_classifier().fit(X,y), "class_model.tmp")
    Path("class_model.tmp").replace(MODEL)

def password():
    return list(PASSWORD)

def record():
    import sounddevice as sd
    print("Recording for 5 seconds ...", flush=True)
    return sd.rec(5*SR, samplerate=SR, channels=1, dtype="float32", blocking=True).ravel()

def decision(x, model, words, setting):
    rise,gap,minimum,tau = SETTINGS[setting]
    parts = split_words(x,rise,gap,minimum)
    guesses, probs = [], []
    for a,b in parts:
        p = model.predict_proba([extract_features(x[a:b])])[0]
        guesses.append(WORDS[model.classes_[np.argmax(p)]])
        probs.append(p)
    if len(parts)!=len(words):
        return len(parts),0.,False,"S",guesses
    score = min(p[list(model.classes_).index(WORDS.index(w))] for p,w in zip(probs,words))
    return len(parts),score,score>=tau,"O" if score>=tau else "L",guesses

def live(member,kind):
    words = password()
    model = joblib.load(MODEL)
    setting = TEAM[member][1]
    if kind=="check":
        input("Press Enter, then say the password with a short pause between words.")
        print("Segments, score, opened, code, recognized words:",decision(record(),model,words,"Ref"))
        return
    out = RESULT/f"{member}_{kind}.csv"
    existing = pd.read_csv(out) if out.exists() else pd.DataFrame()
    start = len(existing)
    schedule = RESULT/f"{member}_{kind}_plan.json"
    model_id = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if schedule.exists():
        plan = json.loads(schedule.read_text())
        if (plan['model'],plan['password'],plan['setting']) != (model_id,words,setting):
            raise SystemExit("Model, password or setting changed since this block started.")
    else:
        if start:
            raise SystemExit("Existing CSV lacks its saved prompt schedule.")
        prompts = NOISE*10 if kind=="noise" else ["say the password"]*100
        random.shuffle(prompts)
        plan = dict(model=model_id,password=words,setting=setting,prompts=prompts,
                    distances=[random.choice(["0.3 m","1 m","2 m"]) if kind=="noise" else "" for _ in prompts])
        schedule.write_text(json.dumps(plan))
    for i in range(start,100):
        prompt, distance = plan['prompts'][i], plan['distances'][i]
        while True:
            input(f"{i+1}/100  {prompt}  {distance}  | Press Enter when ready ")
            x = record()
            if np.isfinite(x).all() and np.ptp(x) >= 1e-7 and np.max(np.abs(x)) >= 1e-6:
                break
            print("Muted microphone. Repeat this attempt.")
        t = time.perf_counter()
        n,s,opened,code,_ = decision(x,model,words,setting)
        row = dict(member=member,setting=setting,genuine=int(kind=="genuine"),attempt=i+1,
                   prompt=prompt,distance=distance,n_segments=n,score=s,opened=int(opened),
                   decision_s=time.perf_counter()-t,code=code)
        with out.open("a",newline="") as f:
            w=csv.DictWriter(f,fieldnames=row)
            if i==0:
                w.writeheader()
            w.writerow(row)
        print(code, "| segments:",n,"| score:",round(s,4))
        if i==49:
            print("Halfway. Take a break.")
    print("100 recorded in",out)

def analyze():
    import matplotlib.pyplot as plt
    rows = []
    blocks = []
    for member,(_,setting) in TEAM.items():
        pair = []
        for kind in ("genuine","noise"):
            p=RESULT/f"{member}_{kind}.csv"
            if not p.exists():
                raise SystemExit(f"Copy the completed {p.name} into Results.")
            plan_file = RESULT/f"{member}_{kind}_plan.json"
            if not plan_file.exists():
                raise SystemExit(f"Also copy {plan_file.name} alongside {p.name}.")
            plan = json.loads(plan_file.read_text())
            if (plan["model"] != hashlib.sha256(MODEL.read_bytes()).hexdigest()
                    or plan["password"] != password() or plan["setting"] != setting):
                raise SystemExit(f"{member}'s saved setup differs from the shared model, password or setting.")
            d=pd.read_csv(p)
            if (list(d.attempt)!=list(range(1,101)) or not d.member.eq(member).all()
                or not d.setting.eq(setting).all() or not d.genuine.eq(int(kind=="genuine")).all()
                or not d.opened.isin([0,1]).all()):
                raise SystemExit(f"Check block in {p}.")
            pair.append(d)
        g,n=pair
        tp,fp=int(g.opened.sum()),int(n.opened.sum())
        fn,tn=100-tp,100-fp
        r,f=tp/100,fp/100
        rows.append(dict(member=member,setting=setting,TP=tp,FN=fn,FP=fp,TN=tn,recall=r,FRR=1-r,
                         FPR=f,precision=tp/(tp+fp) if tp+fp else np.nan,F1=2*tp/(2*tp+fp+fn),
                         accuracy=(tp+tn)/200,genuine_S=sum(g.code=="S"),
                         entrance_precision=300*r/(300*r+5000*f) if tp+fp else np.nan,
                         false_openings_day=5000*f,repeated_commands_day=300*(1-r)))
        blocks.extend(pair)
    t=pd.concat(blocks,ignore_index=True)
    t.to_csv(RESULT/"trials.csv",index=False)
    t[(t.genuine==0)&(t.opened==1)].groupby(["setting","prompt"]).size().rename("openings").to_csv(RESULT/"noise_openings.csv")
    tab=pd.DataFrame(rows)
    tab.to_csv(RESULT/"team_metrics.csv",index=False)
    fig,ax=plt.subplots()
    for j,row in tab.iterrows():
        ax.plot(row.FPR,row.recall,"o")
        ax.annotate(row.setting,(row.FPR,row.recall),xytext=(5,5-10*j),textcoords="offset points")
    ax.set(xlabel="False-positive rate",ylabel="Recall",xlim=(-.03,1.03),ylim=(-.03,1.03))
    ax.grid(alpha=.25)
    fig.savefig(RESULT/"Q5_operating_points.png",dpi=180,bbox_inches="tight")
    print(tab.to_string(index=False))
    a,c=tab.recall.iloc[[0,2]]
    print("Q4 |recall A - recall C| =",abs(a-c)," twice combined SE =",2*np.sqrt((a*(1-a)+c*(1-c))/100))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("train").add_argument("folder",nargs="?",default="_class_data_flat")
    trial=sub.add_parser("live")
    trial.add_argument("member",choices=TEAM)
    trial.add_argument("kind",choices=["check","genuine","noise"])
    sub.add_parser("analyze")
    sub.add_parser("freeze").add_argument("setting",choices=["A","B","C"])
    a=p.parse_args()
    RESULT.mkdir(exist_ok=True)
    if a.cmd=="train":
        train(a.folder)
    elif a.cmd=="live":
        live(a.member,a.kind)
    elif a.cmd=="analyze":
        analyze()
    else:
        if not MODEL.exists():
            raise SystemExit("Train the model first.")
        values=dict(zip(["rise_db","gap_s","min_word_s","tau"],SETTINGS[a.setting]))
        Path("frozen_setting.txt").write_text(json.dumps(dict(setting=a.setting,**values,password=password()),indent=2))
