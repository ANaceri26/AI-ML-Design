"""Task 1 desktop browser: python recording_browser.py
Select a recording to play it. Play/Stop, waveform, spectrogram, missing slots,
and an optional listening-review log are provided. Audio requires sounddevice.
"""
import argparse,csv,re
from datetime import datetime,timezone
from pathlib import Path
import tkinter as tk
from tkinter import ttk,messagebox
import numpy as np
from scipy.io import wavfile
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

WORDS=['Hello','Windsor','Canada','Zebra']
TEAM=['Abderrahmene','Samuel','Aaron']

class RecordingBrowser:
    def __init__(self,root,data_root='lab05_data',autoplay=True):
        self.root=root;self.data_root=Path(data_root);self.autoplay=autoplay
        self.selected=None;self.audio=None;self.audio_error=None;self.items={};self.first=None
        root.title('ELEC 3000 - Lab 05 Recording Browser')
        root.geometry('1400x980');root.minsize(1050,720)
        style=ttk.Style();style.theme_use('clam');style.configure('Treeview',rowheight=23)
        top=ttk.Frame(root,padding=10);top.pack(fill='x')
        ttk.Label(top,text='LAB 05  |  TEAM RECORDING BROWSER',font=('Arial',16,'bold')).pack(side='left')
        self.auto=tk.BooleanVar(value=autoplay)
        ttk.Checkbutton(top,text='Play on selection',variable=self.auto).pack(side='right')
        body=ttk.Panedwindow(root,orient='horizontal')
        left=ttk.Frame(body);right=ttk.Frame(body);body.add(left,weight=2);body.add(right,weight=3)
        ttk.Label(left,text='All recordings: speaker / split / session / word / repetition').pack(anchor='w')
        self.tree=ttk.Treeview(left,columns=('state',),show='tree headings',selectmode='browse')
        self.tree.heading('#0',text='Recording');self.tree.heading('state',text='Status')
        self.tree.column('#0',width=345);self.tree.column('state',width=125,stretch=False)
        self.tree.tag_configure('missing',foreground='#b91c1c');self.tree.tag_configure('duplicate',foreground='#a66200')
        scroll=ttk.Scrollbar(left,orient='vertical',command=self.tree.yview);self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y');self.tree.pack(fill='both',expand=True)
        self.tree.bind('<<TreeviewSelect>>',self.select)
        self.filename=tk.StringVar(value='Select a recording')
        ttk.Label(right,textvariable=self.filename,wraplength=790,font=('Arial',10,'bold')).pack(anchor='w',padx=10,pady=8)
        self.fig=Figure(figsize=(7.5,4.7),dpi=100);self.ax1,self.ax2=self.fig.subplots(2,1)
        self.canvas=FigureCanvasTkAgg(self.fig,master=right)
        controls=ttk.Frame(right,padding=10);controls.pack(fill='x')
        ttk.Button(controls,text='Play',command=self.play).pack(side='left',padx=4)
        ttk.Button(controls,text='Stop',command=self.stop).pack(side='left',padx=4)
        ttk.Button(controls,text='Mark reviewed + save note',command=self.review).pack(side='left',padx=4)
        ttk.Label(right,text='Listening note (label, noise, clipping, cutoff, or no issue):').pack(anchor='w',padx=10)
        self.note=tk.StringVar();ttk.Entry(right,textvariable=self.note).pack(fill='x',padx=10,pady=6)
        self.info=tk.StringVar();ttk.Label(right,textvariable=self.info,wraplength=760).pack(anchor='w',padx=10,pady=6)
        self.canvas.get_tk_widget().pack(fill='both',expand=True)
        self.status=tk.StringVar(value='Ready. Select a file to inspect and play it.')
        ttk.Label(root,textvariable=self.status,relief='sunken',padding=8).pack(side='bottom',fill='x',padx=10,pady=8)
        body.pack(fill='both',expand=True,padx=10)
        self.populate();root.protocol('WM_DELETE_WINDOW',self.close)

    def populate(self):
        dup=set();audit_path=Path('results/duplicate_recordings.csv')
        if audit_path.exists():
            with audit_path.open(newline='') as f:dup={Path(r['path']).as_posix() for r in csv.DictReader(f)}
        count=missing=0
        for speaker in TEAM:
            sid=self.tree.insert('','end',text=speaker,open=True)
            for split in ['train','test','train100']:
                sp=self.tree.insert(sid,'end',text=split,open=split!='train100')
                sessions=[f'session{i:02}' for i in range(1,21)] if split=='train100' else ['.']
                folder=self.data_root/speaker/split
                if split=='train100':sessions=sorted(set(sessions)|{p.parent.relative_to(folder).as_posix() for p in folder.rglob('*.wav')})
                for session in sessions:
                    parent=self.tree.insert(sp,'end',text=session,open=False) if session!='.' else sp
                    sd=folder/session;files=list(sd.glob('*.wav')) if sd.exists() else []
                    for word in WORDS:
                        wi=self.tree.insert(parent,'end',text=word,open=speaker==TEAM[0] and split=='train' and word=='Hello')
                        matches={}
                        for p in files:
                            m=re.search(r'_'+word+r'_(\d+)\.wav$',p.name,re.I)
                            if m:matches[int(m.group(1))]=p
                        for rep in sorted(set(range(1,6))|set(matches)):
                            p=matches.get(rep);state='MISSING' if p is None else ('Duplicate audio' if p.as_posix() in dup else 'Present')
                            tag='missing' if p is None else ('duplicate' if state=='Duplicate audio' else 'present')
                            iid=self.tree.insert(wi,'end',text=f'{word} / repetition {rep}',values=(state,),tags=(tag,))
                            self.items[iid]=(p,speaker,split,session,word,rep)
                            if p is None:missing+=1
                            else:
                                count+=1
                                if self.first is None:self.first=iid
        self.info.set(f'{count} recordings found; {missing} expected slots missing. Amber means identical audio exists elsewhere; see results/duplicate_recordings.csv.')
        if self.first:self.tree.selection_set(self.first);self.tree.see(self.first)

    def select(self,event=None):
        ids=self.tree.selection()
        if not ids or ids[0] not in self.items:return
        self.stop();self.selected=self.items[ids[0]];p,s,split,session,w,rep=self.selected
        self.note.set('')
        if p is None:self.status.set(f'MISSING: {s} | {split} | {session} | {w} | repetition {rep}');return
        sr,raw=wavfile.read(p);x=raw.astype(float)/32768.0
        if x.ndim>1:x=x.mean(axis=1)
        self.filename.set(p.name)
        self.ax1.clear();self.ax2.clear();self.ax1.plot(np.arange(len(x))/sr,x,lw=.65,color='#1d5275')
        self.ax1.set(xlabel='Time (s)',ylabel='Amplitude',title='Waveform',xlim=(0,len(x)/sr))
        self.ax2.specgram(x,NFFT=512,Fs=sr,noverlap=352,cmap='magma')
        self.ax2.set(xlabel='Time (s)',ylabel='Frequency (Hz)',title='Spectrogram')
        self.fig.tight_layout();self.canvas.draw()
        self.status.set(f'Selected: {s} | {split} | {session} | {w} | repetition {rep} | {sr} Hz | {len(x)/sr:.2f} s')
        if self.auto.get():self.play()

    def get_audio(self):
        if self.audio is None:
            try:import sounddevice;self.audio=sounddevice
            except (ImportError,OSError) as exc:raise RuntimeError('Audio unavailable. Install sounddevice; Linux also needs PortAudio. '+str(exc))
        return self.audio

    def play(self):
        if not self.selected or self.selected[0] is None:return
        p,s,split,session,w,rep=self.selected
        try:
            sr,raw=wavfile.read(p);self.get_audio().play(raw.astype(np.float32)/32768.0,sr)
            self.status.set(f'Playing: {s} | {split} | {session} | {w} | repetition {rep}')
        except Exception as exc:self.status.set(str(exc))

    def stop(self):
        if self.audio is not None:self.audio.stop()
        if self.selected:self.status.set('Stopped. '+self.selected[0].name if self.selected[0] else 'Missing recording')

    def review(self):
        if not self.selected or self.selected[0] is None:return
        p,s,split,session,w,rep=self.selected
        out=Path('results/listening_review.csv');out.parent.mkdir(exist_ok=True);new=not out.exists()
        with out.open('a',newline='',encoding='utf-8') as f:
            writer=csv.writer(f)
            if new:writer.writerow(['review_time_utc','path','speaker','split','session','word','rep','note'])
            writer.writerow([datetime.now(timezone.utc).isoformat(),p.as_posix(),s,split,session,w,rep,self.note.get()])
        self.status.set('Review saved for '+p.name)

    def close(self):self.stop();self.root.destroy()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',default='lab05_data');parser.add_argument('--no-autoplay',action='store_true')
    args=parser.parse_args();window=tk.Tk();app=RecordingBrowser(window,args.root,not args.no_autoplay);window.mainloop()
