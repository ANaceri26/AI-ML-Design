"""Reproduce Task 4 separately, then fit the door on all 1,320 recordings."""
from pathlib import Path
import json, hashlib, platform
import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.io import wavfile
from lab5_analysis import load_team, load_wav, extract_features, make_classifier, TEAM, WORDS, score, save_cm

BASE=Path(__file__).resolve().parent

def feature_matrix(df):
    return np.stack([extract_features(load_wav(p)) for p in df.path])

def train():
    out=BASE/'results';out.mkdir(exist_ok=True)
    df=load_team(BASE/'lab05_data',TEAM,splits=('train','test','train100'))
    counts=df.groupby(['speaker','word']).size().unstack().reindex(columns=WORDS)
    counts.to_csv(out/'door_recording_counts.csv')
    df.groupby(['speaker','split','word']).size().unstack().reindex(columns=WORDS).to_csv(out/'split_counts.csv')
    print('Recordings used for final door model:\n',counts)
    X=feature_matrix(df)
    hashes=[hashlib.sha256(wavfile.read(p)[1].tobytes()).hexdigest() for p in df.path]
    audit=df.copy();audit['sha256_pcm']=hashes
    audit['path']=[Path(p).relative_to(BASE).as_posix() for p in df.path]
    audit.to_csv(out/'audio_manifest.csv',index=False)
    tr=df.split=='train';te=df.split=='test'
    overlap=len(set(audit.loc[tr,'sha256_pcm']) & set(audit.loc[te,'sha256_pcm']))
    task4=make_classifier().fit(X[tr],df.loc[tr,'label'])
    pred=task4.predict(X[te]);cm,metrics,per=score(df.loc[te,'label'],pred)
    metrics['train_test_exact_audio_overlap']=overlap
    pd.DataFrame([metrics]).to_csv(out/'task4_metrics.csv',index=False)
    per.to_csv(out/'task4_per_word.csv',index=False)
    predictions=audit.loc[te,['speaker','word','path']].copy()
    predictions['predicted']=[WORDS[i] for i in pred]
    predictions['correct']=pred==df.loc[te,'label'].to_numpy()
    predictions.to_csv(out/'task4_predictions.csv',index=False)
    pd.DataFrame(cm,index=WORDS,columns=WORDS).to_csv(out/'task4_confusion_matrix.csv')
    save_cm(cm,'Task 4: train sessions -> test sessions',out/'task4_confusion_matrix.png')
    model=make_classifier().fit(X,df.label)
    joblib.dump(model,BASE/'door_model.joblib')
    metadata=dict(team=TEAM,words=WORDS,total_recordings=len(df),unique_audio=len(set(hashes)),
                  task4=metrics,door_model_has_holdout=False,
                  train100_test_overlap=len(set(audit.loc[df.split=='train100','sha256_pcm'])&set(audit.loc[te,'sha256_pcm'])),
                  versions=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__),
                  original_functions='lab5_analysis.py preserved byte-for-byte from Lab05_Group27.zip')
    (out/'training_summary.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata,indent=2))
    return metadata

if __name__=='__main__': train()
