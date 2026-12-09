"""Windows launcher actions for the Group 27 Lab 06 workbook."""
import csv
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import fitz
import pandas as pd
import lab06 as lab

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
FINISHED = Path("Finished_PDFs")
NAMES = {"Abderrahmene":"Abderrahmene Naceri","Samuel":"Samuel Mugisha","Aaron":"Aaron Mathew Mohan"}
PAT = re.compile(r"S\d+_\d+_(Hello|Windsor|Zebra|Canada)\.wav")
def locate():
    for folder in [Path("_class_data_flat"), Path("_class_data_flat/_class_data_flat")]:
        if folder.is_dir() and any(PAT.fullmatch(p.name) for p in folder.glob("*.wav")):
            return folder
    candidates = [p for p in Path(".").glob("*.zip") if "class" in p.stem.lower()]
    if len(candidates) == 1:
        archive = candidates[0]
    else:
        raw = input("Drag the class dataset ZIP into this window, then press Enter: ")
        archive = Path(raw.strip().strip('"'))
    dest = Path("_class_data_flat")
    if dest.exists():
        raise SystemExit("The existing _class_data_flat folder contains no matching audio. Move it aside and retry.")
    with ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=".") as tmp:
        staging = Path(tmp)/"audio"
        staging.mkdir()
        for info in z.infolist():
            p = Path(info.filename)
            if "__MACOSX" in p.parts or not PAT.fullmatch(p.name):
                continue
            with z.open(info) as src, (staging/p.name).open("xb") as out:
                shutil.copyfileobj(src,out)
        if not any(staging.iterdir()):
            raise SystemExit("No matching class WAV files in this ZIP.")
        staging.rename(dest)
    return dest

def choose_member():
    for i,member in enumerate(NAMES,1):
        print(i,member,lab.TEAM[member][1])
    while True:
        choice=input("Member number (1/2/3): ").strip()
        if choice in ("1","2","3"):
            return list(NAMES)[int(choice)-1]

def write_forms():
    # Always write fresh drafts; signed/edited PDFs are kept separately.
    drafts=Path("Generated_forms")
    drafts.mkdir(exist_ok=True)
    src=Path("Forms/Group27_Lab06.pdf")
    table=pd.read_csv(lab.RESULT/"task1_matrix.csv",index_col=0)
    metrics=pd.read_csv(lab.RESULT/"team_metrics.csv").set_index("member")
    summary=json.loads((lab.RESULT/"task1.json").read_text())
    def put(page,x,y,value,size=9):
        page.insert_text((x,y),str(value),fontsize=size,color=(.02,.12,.3))
    def number(v):
        return "N/A" if pd.isna(v) else f"{v:.3f}".rstrip("0").rstrip(".")
    with fitz.open(src) as doc:
        page=doc[2]
        put(page,379,423,f"{summary['unseen_team_accuracy']:.2%}",8)
        for y,(_,row) in zip([494,514,534,554,578],table.iterrows()):
            for x,val in zip([193,233,280,323,376,429,473],row):
                if pd.notna(val):
                    put(page,x,y,number(val),8)
        for i,(m,row) in enumerate(metrics.iterrows()):
            x=166.5*i
            put(doc[5],110+x,595,m,8)
            for y,keys in [(637,("TP","FN")),(658,("FP","TN"))]:
                for dx,key in zip([122,154],keys):
                    put(doc[5],dx+x,y,row[key],8)
            left=[375,428,483][i]
            put(doc[6],left,95,m,6)
            keys=["recall","FRR","FPR","precision","F1","accuracy","genuine_S","entrance_precision","false_openings_day","repeated_commands_day"]
            for y,key in zip([119,137,154,172,190,207,225,242,260,278],keys):
                put(doc[6],left,y,number(row[key]),8)
            px,py=238+185*row.FPR,187-119*row.recall
            doc[8].draw_circle((px,py),2,color=(.1,.2,.5))
            put(doc[8],px+4,py+4+i*8,row.setting,7)
        for m in NAMES:
            doc.save(drafts/f"{m}_Lab06.pdf")
    print("Measured tables and graph written to Generated_forms. Complete the written sections and transfer your signed requirements page.")

def analyze_and_freeze():
    lab.analyze()
    write_forms()
    letter=input("After comparing your agreed requirements, enter the setting to freeze (A/B/C), or Enter to decide later: ").strip().upper()
    if letter:
        if letter not in ("A","B","C"):
            raise SystemExit("Choose A, B or C.")
        data=dict(zip(("rise_db","gap_s","min_word_s","tau"),lab.SETTINGS[letter]))
        Path("frozen_setting.txt").write_text(json.dumps(dict(setting=letter,**data,password=lab.password()),indent=2))

def package():
    files=[lab.RESULT/n for n in ["task1.json","task1_matrix.csv","team_metrics.csv","trials.csv","noise_openings.csv","Q5_operating_points.png"]]
    files += [Path("class_model.joblib"),Path("frozen_setting.txt")]
    files += [FINISHED/f"{m}_{suffix}.pdf" for m in NAMES for suffix in ("Lab06","recording_sheet")]
    missing=[str(p) for p in files if not p.is_file()]
    if missing:
        raise SystemExit("Still needed:\n"+"\n".join(missing))
    files += [Path(p) for p in ("lab06.py","door_app.py","config.py","door_core.py","lab5_analysis.py","workflow.py","requirements.txt")]
    files += list(Path(".").glob("*.cmd")) + list(Path("Forms").glob("*.pdf"))
    files += [Path(p) for p in ("START_HERE.txt","CEI_door_opening.mp4","results/door_recording_counts.csv","results/training_summary.json")]
    out=Path("Group27_Lab06_Submission.zip")
    with ZipFile(out.with_suffix(".tmp"),"w",ZIP_DEFLATED) as z:
        for p in files:
            z.write(p)
    out.with_suffix(".tmp").replace(out)
    print("Created",out.resolve())

if __name__ == "__main__":
    lab.RESULT.mkdir(exist_ok=True)
    FINISHED.mkdir(exist_ok=True)
    action=sys.argv[1]
    if action=="train":
        lab.train(locate())
    elif action=="record":
        member=choose_member()
        for kind in ("genuine","noise"):
            lab.live(member,kind)
    elif action=="analyze":
        analyze_and_freeze()
    elif action=="package":
        package()
