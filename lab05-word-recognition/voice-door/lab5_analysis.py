"""ELEC 3000 Lab 05. Reproduce Tasks 1-5 from actual supplied recordings.
Run from this folder: python lab5_analysis.py
The audit is regenerated on every run; no WAV is deleted. Initial train/test
sets are distinct. Interpret Task 5 alongside its exact-audio overlap audit.
"""
from pathlib import Path
import argparse, hashlib, json, platform, warnings
import re
import numpy as np
import pandas as pd
import scipy
from scipy.io import wavfile
from scipy.fft import dct
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, cohen_kappa_score, ConfusionMatrixDisplay

WORDS = ['Hello', 'Windsor', 'Canada', 'Zebra']
TEAM = ['Abderrahmene', 'Samuel', 'Aaron']
SR, FRAME, HOP, NFFT = 16000, 400, 160, 512


def load_team(root, team=TEAM, splits=('train','test','train100')):
    rows=[]
    root=Path(root)
    for speaker in team:
        for split in splits:
            folder=root/speaker/split
            for p in sorted(folder.rglob('*.wav')):
                if p.name.startswith('.') or '__MACOSX' in p.parts:
                    continue
                m=re.fullmatch(r'.+_(hello|windsor|canada|zebra)_(\d+)',p.stem,re.I)
                if not m:
                    raise ValueError(f'Unexpected filename: {p}')
                word=m.group(1).capitalize()
                rows.append(dict(speaker=speaker,split=split,
                    session=p.parent.relative_to(folder).as_posix(),word=word,
                    rep=int(m.group(2)),label=WORDS.index(word),path=p.as_posix()))
    df=pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f'No WAV files under {root.resolve()}')
    if df.duplicated(['speaker','split','session','word','rep']).any():
        raise ValueError('Duplicate recording keys. Check session folders.')
    return df


def load_wav(path):
    sr, raw=wavfile.read(path)
    if sr!=SR or raw.dtype!=np.int16 or raw.ndim!=1:
        raise ValueError(f'{path}: expected 16 kHz mono signed 16-bit PCM')
    if len(raw)!=2*SR:
        raise ValueError(f'{path}: expected 32000 samples, got {len(raw)}')
    x=raw.astype(np.float64)/32768.0
    return x-x.mean()


def frames(x):
    if len(x)<FRAME:
        raise ValueError('Signal shorter than a 25 ms frame')
    n=1+(len(x)-FRAME)//HOP
    return x[np.arange(FRAME)[None,:]+HOP*np.arange(n)[:,None]]


def speech_bounds(x, rise_db=15.0, gap_s=0.2, pad_s=0.05):
    e=10*np.log10(np.mean(frames(x)**2,axis=1)+1e-12)
    quiet=e[e>-90]
    floor=np.percentile(quiet,20) if len(quiet) else -90.0
    thr=max(floor+min(rise_db,0.5*(e.max()-floor)),e.max()-35)
    on=np.flatnonzero(e>thr)
    if len(on)==0:
        raise ValueError('No speech segment found; inspect the recording')
    groups=np.split(on,np.flatnonzero(np.diff(on)>gap_s*SR/HOP)+1)
    best=max(groups,key=lambda g:np.sum(10**(e[g]/10)))
    pad=int(pad_s*SR)
    return max(int(best[0]*HOP-pad),0), min(int(best[-1]*HOP+FRAME+pad),len(x))


def mel_filterbank(n_mels=40, fmin=50.0, fmax=7600.0):
    mel=lambda f:2595*np.log10(1+f/700)
    hz=lambda m:700*(10**(m/2595)-1)
    edges=hz(np.linspace(mel(fmin),mel(fmax),n_mels+2))
    f=np.fft.rfftfreq(NFFT,1/SR)
    fb=np.zeros((n_mels,len(f)))
    for i in range(n_mels):
        lo,c,hi=edges[i:i+3]
        fb[i]=np.clip(np.minimum((f-lo)/(c-lo),(hi-f)/(hi-c)),0,None)
    return fb

FBANK=mel_filterbank()


def extract_features(x):
    a,b=speech_bounds(x)
    x=x[a:b]
    x=np.append(x[0],x[1:]-0.97*x[:-1])
    power=np.abs(np.fft.rfft(frames(x)*np.hamming(FRAME),NFFT))**2
    log_mel=np.log(power@FBANK.T+1e-10)
    M=dct(log_mel,type=2,axis=1,norm='ortho')[:,:13]
    return np.r_[M.mean(axis=0),M.std(axis=0)]


def make_classifier():
    # lbfgs fits multinomial softmax for these four classes.
    # Scaling statistics are fitted on each training subset only.
    return make_pipeline(StandardScaler(),LogisticRegression(solver='lbfgs',max_iter=5000,random_state=3000))


def score(truth,pred):
    labels=np.arange(4)
    cm=confusion_matrix(truth,pred,labels=labels)
    p,r,f,support=precision_recall_fscore_support(truth,pred,labels=labels,zero_division=0)
    per=pd.DataFrame(dict(Word=WORDS,Precision=p,Recall=r,F1=f,Support=support))
    m={'N':int(cm.sum()),'Accuracy':float(np.trace(cm)/cm.sum()),
       'Macro precision':float(p.mean()),'Macro recall':float(r.mean()),
       'Macro F1':float(f.mean()),'Kappa':float(cohen_kappa_score(truth,pred,labels=labels)),
       'Worst-word recall':float(r.min())}
    return cm,m,per


def run(train,test,X):
    if set(train.label)!=set(range(4)) or test.empty:
        raise ValueError('Need all four training classes and nonempty test set')
    model=make_classifier().fit(X[train.index],train.label)
    return model,model.predict(X[test.index]),model.predict_proba(X[test.index])


def audit_data(df,out):
    rows=[]
    for r in df.itertuples():
        sr,raw=wavfile.read(r.path)
        x=load_wav(r.path)
        a,b=speech_bounds(x)
        e=10*np.log10(np.mean(frames(x)**2,axis=1)+1e-12)
        quiet=e[e>-90]
        rows.append(dict(path=r.path,speaker=r.speaker,split=r.split,session=r.session,word=r.word,rep=r.rep,
            sha256=hashlib.sha256(raw.tobytes()).hexdigest(),sample_rate=sr,samples=len(raw),duration_s=len(raw)/sr,
            channels=1,dtype=str(raw.dtype),peak=float(np.max(np.abs(raw.astype(float)))/32768),
            rms=float(np.sqrt(np.mean(x*x))),noise_floor_db=float(np.percentile(quiet,20) if len(quiet) else -90),
            speech_start_s=a/SR,speech_end_s=b/SR,speech_duration_s=(b-a)/SR,
            clipped_samples=int(np.sum((raw==32767)|(raw==-32768))),
            boundary_flag=bool(a==0 or b==len(x))))
    a=pd.DataFrame(rows)
    a.to_csv(out/'data_audit.csv',index=False)
    a[a.duplicated('sha256',keep=False)].sort_values('sha256').to_csv(out/'duplicate_recordings.csv',index=False)
    counts=df.groupby(['speaker','split','word']).size().unstack(fill_value=0).reindex(columns=WORDS)
    counts.to_csv(out/'recording_counts.csv')
    expected=pd.MultiIndex.from_product([TEAM,['train','test','train100'],WORDS],names=['speaker','split','word'])
    actual=df.groupby(['speaker','split','word']).size().reindex(expected,fill_value=0)
    cc=actual.rename('Actual').reset_index()
    cc['Expected']=cc.split.map({'train':5,'test':5,'train100':100})
    cc.to_csv(out/'expected_counts.csv',index=False)
    overlaps=[];leaks=[]
    for s in TEAM:
        g=a[a.speaker==s];te=g[g.split=='test'];tr=g[g.split=='train'];big=g[g.split=='train100']
        overlaps.append({'Speaker':s,'Train files':len(tr),'Test files':len(te),'Train100 files':len(big),
            'Unique train100':big.sha256.nunique(),
            'Test copied into train':int(te.sha256.isin(tr.sha256).sum()),
            'Test copied into train100':int(te.sha256.isin(big.sha256).sum())})
        for test in te.itertuples():
            for match in a[(a.split!='test')&(a.sha256==test.sha256)].itertuples():
                leaks.append(dict(test_path=test.path,training_path=match.path,training_split=match.split,sha256=test.sha256))
    overlap=pd.DataFrame(overlaps);overlap.to_csv(out/'split_overlap.csv',index=False)
    pd.DataFrame(leaks,columns=['test_path','training_path','training_split','sha256']).to_csv(out/'leakage_pairs.csv',index=False)
    unique=a.groupby(['speaker','split','word']).sha256.nunique().unstack().reindex(columns=WORDS)
    unique.to_csv(out/'unique_counts.csv')
    status={'complete_file_counts':bool((cc.Actual==cc.Expected).all()),'train_test_leakage':bool(any(v['Test copied into train'] for v in overlaps)),
        'train100_test_leakage':bool(any(v['Test copied into train100'] for v in overlaps)),
        'duplicate_audio_rows':int(a.duplicated('sha256',keep=False).sum()),
        'human_listening_review':'Not supplied; waveform analysis is not a listening review.',
        'session_separation':'One-hour recording separation cannot be established from archive metadata.'}
    (out/'validity_status.json').write_text(json.dumps(status,indent=2))
    print('\nRecording counts\n',counts.to_string(),'\n\nSplit overlap\n',overlap.to_string(index=False))
    if status['train_test_leakage'] or status['train100_test_leakage']:
        warnings.warn('TRAIN/TEST AUDIO OVERLAP: saved metrics are diagnostics of supplied files, not valid held-out performance.')
    a.groupby('speaker')[['rms','noise_floor_db','speech_start_s','speech_end_s','speech_duration_s']].median().to_csv(out/'acoustic_summary.csv')
    return a,status


def save_cm(cm,title,filename):
    fig,ax=plt.subplots(figsize=(5.3,4.3))
    ConfusionMatrixDisplay(cm,display_labels=WORDS).plot(ax=ax,cmap='Blues',colorbar=False,values_format='d')
    ax.set_title(title,fontsize=10);fig.tight_layout();fig.savefig(filename,dpi=180);plt.close(fig)


def save_predictions(te,pred,prob,path):
    res=te[['speaker','path','word','session','rep']].copy()
    res['predicted']=[WORDS[k] for k in pred];res['top_score']=prob.max(axis=1)
    for k,w in enumerate(WORDS):res['p_'+w]=prob[:,k]
    res['correct']=te.label.to_numpy()==pred
    res.to_csv(path,index=False)
    return res


def save_eval(te,pred,prob,tag,title,out,figs):
    cm,m,per=score(te.label,pred)
    pd.DataFrame([m]).to_csv(out/f'{tag}_overall_metrics.csv',index=False)
    per.to_csv(out/f'{tag}_per_word.csv',index=False)
    pd.DataFrame(cm,index=WORDS,columns=WORDS).to_csv(out/f'{tag}_confusion_matrix.csv',index_label='True / Predicted')
    save_cm(cm,title,figs/f'{tag}_confusion_matrix.png')
    save_predictions(te,pred,prob,out/f'{tag}_predictions.csv')
    return cm,m,per


def analyze(root='lab05_data',output='results',figures='figures'):
    out,figs=Path(output),Path(figures);out.mkdir(parents=True,exist_ok=True);figs.mkdir(parents=True,exist_ok=True)
    df=load_team(root).reset_index(drop=True)
    audit,status=audit_data(df,out)
    print('Extracting 26 MFCC summary features from',len(df),'recordings...')
    X=np.stack([extract_features(load_wav(p)) for p in df.path])
    assert X.shape==(len(df),26) and np.isfinite(X).all()
    features=pd.DataFrame(X,columns=[f'mfcc_mean_{i}' for i in range(13)]+[f'mfcc_std_{i}' for i in range(13)])
    pd.concat([df,features],axis=1).to_csv(out/'features.csv',index=False)
    m1=TEAM[0]
    tr=df[(df.speaker==m1)&(df.split=='train')];te=df[(df.speaker==m1)&(df.split=='test')]
    _,pred,prob=run(tr,te,X)
    cm2,m2,_=save_eval(te,pred,prob,'task2',f'train {m1} -> test {m1}',out,figs)
    t2=pd.read_csv(out/'task2_predictions.csv');t2[~t2.correct].to_csv(out/'task2_misclassified.csv',index=False)
    N=int(cm2.sum());diag=int(np.trace(cm2));row=cm2.sum(axis=1);col=cm2.sum(axis=0);pe=float(row@col/N**2)
    hand={'N':N,'correct':diag,'Hello_TP':int(cm2[0,0]),'Hello_predicted':int(col[0]),'Hello_actual':int(row[0]),
          'row_sums':row.tolist(),'column_sums':col.tolist(),'chance_agreement':pe,'accuracy':diag/N,
          'Hello_precision':float(cm2[0,0]/col[0]) if col[0] else 0,'Hello_recall':float(cm2[0,0]/row[0]),
          'kappa':float((diag/N-pe)/(1-pe))}
    (out/'task2_hand_checks.json').write_text(json.dumps(hand,indent=2))
    rows=[];pred3=[];fig,axes=plt.subplots(len(TEAM),len(TEAM),figsize=(10.4,10.0))
    for n,(a,b) in enumerate(((a,b) for a in TEAM for b in TEAM),start=1):
        tr=df[(df.split=='train')&(df.speaker==a)];te=df[(df.split=='test')&(df.speaker==b)]
        _,p,pr=run(tr,te,X);cm,m,_=score(te.label,p)
        overlap=int(audit.loc[te.index,'sha256'].isin(audit.loc[tr.index,'sha256']).sum())
        rows.append({'No.':n,'Train':a,'Test':b,**m,'Overlapping test files':overlap})
        part=te[['speaker','path','word']].copy();part['Train']=a;part['predicted']=[WORDS[k] for k in p];part['top_score']=pr.max(axis=1);pred3.append(part)
        ax=axes.ravel()[n-1]
        ConfusionMatrixDisplay(cm,display_labels=WORDS).plot(ax=ax,cmap='Blues',colorbar=False,values_format='d')
        ax.set_title(f'{n}. {a} -> {b}',fontsize=10);ax.tick_params(labelsize=8)
    fig.suptitle('Task 3: rows = training speaker; columns = test speaker',fontsize=12)
    fig.tight_layout();fig.savefig(figs/'task3_confusion_matrices.png',dpi=180);plt.close(fig)
    t3=pd.DataFrame(rows);t3.to_csv(out/'task3_metrics.csv',index=False);pd.concat(pred3).to_csv(out/'task3_predictions.csv',index=False)
    tr=df[df.split=='train'];te=df[df.split=='test']
    _,p,pr=run(tr,te,X);_,m4,_=save_eval(te,p,pr,'task4','train whole team -> test whole team',out,figs)
    members=[];loso=[]
    for s in TEAM:
        k=(te.speaker==s).to_numpy();members.append({'Speaker':s,**score(te.label.to_numpy()[k],p[k])[1]})
        ts=df[(df.split=='test')&(df.speaker==s)];tt=df[(df.split=='train')&(df.speaker!=s)]
        _,ps,prs=run(tt,ts,X);loso.append({'Held-out member':s,**score(ts.label,ps)[1]})
        save_predictions(ts,ps,prs,out/f'task4_loso_{s}_predictions.csv')
    t4members=pd.DataFrame(members);t4loso=pd.DataFrame(loso)
    t4members.to_csv(out/'task4_per_member.csv',index=False);t4loso.to_csv(out/'task4_loso.csv',index=False)
    big=df[df.split=='train100'].sort_values(['speaker','word','session','rep']).copy()
    big['order']=big.groupby(['speaker','word']).cumcount()
    curve=[]
    for n in [5,10,20,50,100]:
        tt=big[big.order<n];_,p,pr=run(tt,te,X)
        overlap=int(audit.loc[te.index,'sha256'].isin(audit.loc[tt.index,'sha256']).sum())
        curve.append({'Per member per word':n,'Team total per word':len(tt)/4,'Training files':len(tt),
            'Unique training audio':int(audit.loc[tt.index,'sha256'].nunique()),
            'Overlapping test files':overlap,**score(te.label,p)[1]})
    curve=pd.DataFrame(curve);curve.to_csv(out/'task5_learning_curve.csv',index=False)
    fig,ax=plt.subplots(figsize=(6.5,3.4))
    ax.plot(curve['Team total per word'],curve.Accuracy,'o-',label='Accuracy')
    ax.plot(curve['Team total per word'],curve['Macro F1'],'s--',label='Macro F1')
    ax.axhline(.25,color='gray',ls=':',label='Chance reference (0.25)')
    ax.set(xlabel='Training recordings per word (whole team)',ylabel='Score',ylim=(0,1.05),title='Task 5 learning curve - supplied data')
    ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(figs/'task5_learning_curve.png',dpi=180);plt.close(fig)
    _,p,pr=run(big,te,X);_,m5,_=save_eval(te,p,pr,'task5','train100 whole team -> test whole team',out,figs)
    loso5=[]
    for s in TEAM:
        ts=te[te.speaker==s];_,ps,prs=run(big[big.speaker!=s],ts,X)
        loso5.append({'Held-out member':s,**score(ts.label,ps)[1]});save_predictions(ts,ps,prs,out/f'task5_loso_{s}_predictions.csv')
    l5=pd.DataFrame(loso5);l5.to_csv(out/'task5_loso.csv',index=False)
    comp=[]
    for name,m in [('Task 4 team (15 per word)',m4),('Task 5 team (300 per word)',m5),('Task 4 LOSO mean',t4loso.select_dtypes('number').mean().to_dict()),('Task 5 LOSO mean',l5.select_dtypes('number').mean().to_dict())]:
        comp.append({'Model':name,**{k:m[k] for k in ['Accuracy','Macro precision','Macro recall','Macro F1','Kappa','Worst-word recall']}})
    pd.DataFrame(comp).to_csv(out/'task4_task5_comparison.csv',index=False)
    by=t4members[['Speaker','Accuracy']].rename(columns={'Accuracy':'Team accuracy'})
    by=by.merge(t3[t3.Train==t3.Test][['Test','Accuracy']].rename(columns={'Test':'Speaker','Accuracy':'Own-speaker accuracy'}),on='Speaker')
    cross=t3[t3.Train!=t3.Test].groupby('Test').Accuracy.mean().rename('Other-speaker mean').rename_axis('Speaker').reset_index()
    by.merge(cross,on='Speaker').to_csv(out/'task4_vs_task3.csv',index=False)
    # Deterministic examples: first training Hello from each speaker.
    fig,axes=plt.subplots(3,1,figsize=(7.5,5.0),sharex=True,sharey=True)
    for ax,s in zip(axes,TEAM):
        r=df[(df.speaker==s)&(df.split=='train')&(df.word=='Hello')].iloc[0]
        x=load_wav(r.path);a,b=speech_bounds(x)
        ax.plot(np.arange(len(x))/SR,x,lw=.5);ax.axvspan(a/SR,b/SR,color='orange',alpha=.16)
        ax.set_title(f'{s}: train / Hello / repetition {r.rep}',fontsize=9);ax.set_ylabel('Amplitude')
    axes[-1].set_xlabel('Time (s)');fig.tight_layout();fig.savefig(figs/'task1_waveform_comparison.png',dpi=180);plt.close(fig)
    versions={'Python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__,'scikit-learn':sklearn.__version__}
    (out/'environment.json').write_text(json.dumps(versions,indent=2))
    import shutil
    for filename in ['task2_predictions.csv','task3_metrics.csv','task5_learning_curve.csv']:
        target = out.parent/filename
        if target.resolve() != (out/filename).resolve():
            shutil.copyfile(out/filename,target)
    print('\nTask 2\n',m2,'\nTask 3\n',t3.to_string(index=False),'\nTask 4\n',m4,'\nTask 5\n',m5,'\nLearning curve\n',curve.to_string(index=False))
    return {'status':status,'task2':m2,'task4':m4,'task5':m5}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='lab05_data');parser.add_argument('--output',default='results');parser.add_argument('--figures',default='figures')
    args=parser.parse_args();analyze(args.root,args.output,args.figures)
