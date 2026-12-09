"""Group 27 CEI voice door. Run with python door_app.py (local Windows desktop)."""
import argparse
import sys
import json
import queue
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import joblib
import numpy as np
import sounddevice as sd
from PIL import Image, ImageTk, ImageGrab
import config
from lab5_analysis import SR, TEAM, WORDS
from door_core import BASE, TrialLog, decide, validate_settings


class Microphone:
    def __init__(self, device=None):
        self.device=device; self.stream=None
        self.chunks=queue.Queue(maxsize=200)
        self.last_time=0.; self.level_db=-100.; self.error=None

    def callback(self, data, frames, timing, status):
        self.last_time=time.monotonic()
        self.level_db=20*np.log10(float(np.sqrt(np.mean(data[:,0]**2)))+1e-12)
        item=(data[:,0].copy(),str(status) if status else '')
        try: self.chunks.put_nowait(item)
        except queue.Full:
            try: self.chunks.get_nowait()
            except queue.Empty: pass
            try: self.chunks.put_nowait(item)
            except queue.Full: pass

    def start(self):
        self.close(); self.error=None; self.last_time=0
        try:
            self.stream=sd.InputStream(device=self.device,samplerate=SR,channels=1,
                                       dtype='float32',blocksize=800,callback=self.callback)
            self.stream.start()
        except Exception as e:
            self.error=f'Microphone unavailable: {e}'; self.close()

    def record(self):
        if self.error: raise RuntimeError(self.error)
        if self.stream is None or not self.stream.active:
            raise RuntimeError('Microphone disconnected. Reconnect it and click Reconnect mic.')
        while True:
            try: self.chunks.get_nowait()
            except queue.Empty: break
        pieces=[]; samples=0; deadline=time.monotonic()+7
        while samples<5*SR:
            if time.monotonic()>deadline:
                raise RuntimeError('Microphone timeout: incomplete recording')
            try: block,status=self.chunks.get(timeout=1)
            except queue.Empty: raise RuntimeError('Microphone stopped sending audio')
            if status: raise RuntimeError('Microphone stream error: '+status)
            pieces.append(block);samples+=len(block)
        return np.concatenate(pieces)[:5*SR],time.perf_counter()

    def close(self):
        if self.stream is not None:
            try: self.stream.stop();self.stream.close()
            except Exception: pass
            self.stream=None


class DoorPlayer:
    def __init__(self, root, label, on_frame=None):
        self.root=root;self.label=label;self.cap=None;self.timer=None
        self.on_frame=on_frame;self.on_done=None;self.index=0
        cap=cv2.VideoCapture(str(BASE/'CEI_door_opening.mp4'))
        ok,frame=cap.read();cap.release()
        if not ok: raise FileNotFoundError('Cannot read CEI_door_opening.mp4')
        self.shut=self.photo(frame);self.show(self.shut)

    def photo(self, frame):
        im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        return ImageTk.PhotoImage(im.resize((180,240),Image.Resampling.LANCZOS))

    def show(self, image):
        self.label.configure(image=image);self.label.image=image

    def reset(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer);self.timer=None
        if self.cap is not None: self.cap.release();self.cap=None
        self.show(self.shut)

    def play(self, on_done):
        self.reset();self.on_done=on_done
        self.cap=cv2.VideoCapture(str(BASE/'CEI_door_opening.mp4'))
        self.index=0;self.started=time.perf_counter();self.tick()

    def tick(self):
        self.timer=None
        if self.cap is None: return
        ok,frame=self.cap.read()
        if not ok:
            self.reset()
            if self.on_done: self.on_done()
            return
        self.show(self.photo(frame));self.index+=1
        if self.on_frame: self.on_frame(self.index)
        # Schedule against the original clock to avoid accumulating render delays.
        wait=max(1,round((self.started+self.index/30-time.perf_counter())*1000))
        self.timer=self.root.after(wait,self.tick)


class DoorApp:
    def __init__(self, root, microphone=None, evidence_parent=None):
        self.root=root;self.root.title('Group 27 | CEI Voice Door')
        self.root.geometry('1210x660+10+10');self.root.minsize(1050,640)
        self.model=joblib.load(BASE/'class_model.joblib')
        self.training=json.loads((BASE/'results/training_summary.json').read_text())
        self.mic=microphone or Microphone()
        self.evidence_parent=Path(evidence_parent or BASE/'evidence')
        self.events=queue.Queue();self.busy=False;self.playing=False
        self.frozen=False;self.log=None;self.last_audio=None;self.last_result=None
        self.last_row=None;self.current_meta=None;self.record_started=0
        self.password=tk.StringVar(value=' '.join(config.PASSWORD))
        self.parameters={k:tk.StringVar(value=str(v)) for k,v in
            [('min_score',config.MIN_SCORE),('rise_db',config.RISE_DB),
             ('gap_s',config.GAP_S),('min_word_s',config.MIN_WORD_S)]}
        self.speaker=tk.StringVar(value=TEAM[0]);self.kind=tk.StringVar(value='Genuine')
        self.phrase=tk.StringVar(value=' '.join(config.PASSWORD))
        self.status=tk.StringVar(value='Practice first. Speak each word with a short pause.')
        self.session_text=tk.StringVar(value='PRACTICE | settings are editable')
        self.meter_text=tk.StringVar(value='Starting microphone...')
        self.result_text=tk.StringVar(value='Ready to listen')
        self.time_text=tk.StringVar(value='Decision time: --')
        self.build()
        self.player=DoorPlayer(root,self.door_label,self.on_video_frame)
        self.mic.start();self.root.after(50,self.poll)
        self.root.protocol('WM_DELETE_WINDOW',self.close)

    def build(self):
        s=ttk.Style();s.theme_use('clam')
        s.configure('Title.TLabel',font=('Segoe UI',20,'bold'))
        s.configure('Result.TLabel',font=('Segoe UI',15,'bold'))
        body=ttk.Frame(self.root,padding=10);body.pack(fill='both',expand=True)
        ttk.Label(body,text='CEI VOICE DOOR',style='Title.TLabel').pack(anchor='w')
        accuracy=self.training['task4']['Accuracy']
        ttk.Label(body,text=f'Group 27  |  {json.loads((BASE/"Results/task1.json").read_text())["recordings"]:,} training recordings  |  Lab 05 Task 4: {accuracy:.1%} (separate train/test)').pack(anchor='w',pady=(0,10))
        panels=ttk.Frame(body);panels.pack(fill='both',expand=True)
        panels.columnconfigure(1,weight=1);panels.columnconfigure(2,weight=1)
        panels.rowconfigure(0,weight=1)
        door=ttk.LabelFrame(panels,text='1  CEI entrance',padding=8);door.grid(row=0,column=0,sticky='nsew',padx=(0,10))
        self.door_label=ttk.Label(door);self.door_label.pack()
        ttk.Label(door,text='Shut by default. Opens on a complete match.').pack(pady=8)
        mic=ttk.LabelFrame(panels,text='2  Microphone',padding=10);mic.grid(row=0,column=1,sticky='nsew',padx=(0,10))
        ttk.Label(mic,textvariable=self.meter_text).pack(anchor='w')
        self.meter=ttk.Progressbar(mic,maximum=80);self.meter.pack(fill='x',pady=10)
        ttk.Label(mic,text='Last attempt (5 seconds)\nShaded areas = detected words').pack(anchor='w',pady=(10,8))
        self.wave=tk.Canvas(mic,height=100,width=350,bg='#f2f5f9',highlightthickness=0)
        self.wave.pack(fill='both',expand=True);self.wave.bind('<Configure>',lambda e:self.draw_wave())
        axis=ttk.Frame(mic);axis.pack(fill='x')
        ttk.Label(axis,text='0 s').pack(side='left');ttk.Label(axis,text='5 s').pack(side='right')
        words=ttk.LabelFrame(panels,text='3  Recognized words',padding=10);words.grid(row=0,column=2,sticky='nsew')
        self.word_list=tk.Text(words,width=27,height=7,font=('Consolas',12),wrap='word',state='disabled')
        self.word_list.pack(fill='both',expand=True)
        self.verdict=ttk.Label(words,textvariable=self.result_text,style='Result.TLabel',wraplength=260)
        self.verdict.pack(anchor='w',pady=10)
        ttk.Label(words,textvariable=self.time_text).pack(anchor='w')
        settings=ttk.LabelFrame(body,text='Practice settings / frozen for assessed trials',padding=8)
        settings.pack(fill='x',pady=10)
        ttk.Label(settings,text='Password').grid(row=0,column=0,sticky='w')
        self.password_entry=ttk.Entry(settings,textvariable=self.password,width=30)
        self.password_entry.grid(row=0,column=1,padx=6)
        self.settings_widgets=[self.password_entry]
        for i,(k,label) in enumerate([('min_score','Min score'),('rise_db','Rise dB'),('gap_s','Gap s'),('min_word_s','Min word s')]):
            ttk.Label(settings,text=label).grid(row=0,column=2+i*2,padx=(10,0))
            w=ttk.Entry(settings,textvariable=self.parameters[k],width=6);w.grid(row=0,column=3+i*2,padx=4)
            self.settings_widgets.append(w)
        trial=ttk.LabelFrame(body,text='Trial details - enter the intended phrase BEFORE Listen',padding=8)
        trial.pack(fill='x')
        ttk.Label(trial,text='Speaker').grid(row=0,column=0)
        a=ttk.Combobox(trial,textvariable=self.speaker,values=TEAM+['GA'],width=17);a.grid(row=0,column=1,padx=5)
        b=ttk.Combobox(trial,textvariable=self.kind,values=['Genuine','Impostor'],state='readonly',width=10);b.grid(row=0,column=2,padx=5)
        ttk.Label(trial,text='Phrase (or [room noise])').grid(row=0,column=3,padx=5)
        c=ttk.Entry(trial,textvariable=self.phrase,width=49);c.grid(row=0,column=4,sticky='ew')
        trial.columnconfigure(4,weight=1);self.meta_widgets=[a,b,c]
        controls=ttk.Frame(body);controls.pack(fill='x',pady=10)
        self.listen=ttk.Button(controls,text='Listen - 5 seconds',command=self.on_listen);self.listen.pack(side='left',padx=(0,6))
        self.reset_button=ttk.Button(controls,text='Reset door',command=self.reset);self.reset_button.pack(side='left',padx=6)
        self.freeze_button=ttk.Button(controls,text='Freeze / start GA trials',command=self.freeze);self.freeze_button.pack(side='left',padx=6)
        self.practice_button=ttk.Button(controls,text='New practice session',command=self.new_practice);self.practice_button.pack(side='left',padx=6)
        self.reconnect=ttk.Button(controls,text='Reconnect mic',command=self.reconnect_mic);self.reconnect.pack(side='left',padx=6)
        ttk.Button(controls,text='Training / GA help',command=self.help).pack(side='left',padx=6)
        ttk.Label(body,textvariable=self.session_text,font=('Segoe UI',10,'bold')).pack(anchor='w')
        ttk.Label(body,textvariable=self.status,wraplength=1120).pack(anchor='w',pady=5)

    def settings(self):
        d={k:float(v.get()) for k,v in self.parameters.items()}
        d['password']=[w.capitalize() for w in self.password.get().split()]
        validate_settings(d)
        return d

    def toggle(self):
        active=self.busy or self.playing
        for w in [self.listen,self.freeze_button,self.practice_button,self.reconnect]:
            w.configure(state='disabled' if active else 'normal')
        self.freeze_button.configure(state='disabled' if active or self.frozen else 'normal')
        self.reset_button.configure(state='disabled' if self.busy else 'normal')
        for w in self.settings_widgets: w.configure(state='disabled' if active or self.frozen else 'normal')
        for i,w in enumerate(self.meta_widgets): w.configure(state='disabled' if active else ('readonly' if i==1 else 'normal'))
        if self.frozen and self.log and self.log.summary()['valid_trials']>=10: self.listen.configure(state='disabled')

    def freeze(self):
        try:
            settings=self.settings()
            self.log=TrialLog(self.evidence_parent,settings,assessed=True)
        except Exception as e: messagebox.showerror('Cannot freeze',str(e));return
        self.frozen=True;self.session_text.set('GA SESSION | frozen | 0/10 completed')
        self.status.set('Tell the GA: '+ ' '.join(settings['password'])+'. Every completed decision will be saved automatically.')
        self.toggle()

    def new_practice(self):
        if self.frozen and self.log and self.log.rows and not self.log.summary()['ten_trial_record_complete']:
            if not messagebox.askyesno('End incomplete GA session?', 'The current record will remain saved as incomplete. Start a separate practice session?'): return
        self.frozen=False;self.log=None;self.session_text.set('PRACTICE | settings are editable');self.reset();self.toggle()

    def on_listen(self):
        if self.busy or self.playing: return
        try:
            settings=self.log.settings if self.frozen else self.settings()
            meta=dict(speaker=self.speaker.get().strip(),trial_type=self.kind.get(),phrase=self.phrase.get().strip())
            if not meta['speaker'] or not meta['phrase']: raise ValueError('Enter speaker and phrase before recording.')
            if meta['trial_type'] not in ['Genuine','Impostor']: raise ValueError('Select Genuine or Impostor.')
            is_password=meta['phrase'].casefold().split()==[w.casefold() for w in settings['password']]
            if is_password != (meta['trial_type']=='Genuine'):
                raise ValueError('Trial type does not match the intended phrase. Genuine means the exact password.')
            if self.frozen:
                done=sum(r['trial_type']==meta['trial_type'] and r['decision']!='ERROR' for r in self.log.rows)
                if done>=5: raise ValueError('Five '+meta['trial_type']+' trials are already recorded.')
            elif self.log is None or self.log.settings != settings:
                self.log=TrialLog(self.evidence_parent,settings)
        except Exception as e: messagebox.showerror('Check trial settings',str(e));return
        self.reset();self.current_meta=meta;self.busy=True;self.record_started=time.monotonic()
        self.result_text.set('LISTENING');self.status.set('Recording for 5 seconds...');self.toggle()
        threading.Thread(target=self.worker,args=(settings,),daemon=True).start()

    def worker(self, settings):
        audio=None
        try:
            audio,end=self.mic.record()
            result=decide(audio,self.model,settings)
            result['decision_ms']=(time.perf_counter()-end)*1000
            self.events.put((audio,result,None))
        except Exception as e: self.events.put((audio,{},str(e)))

    def poll(self):
        age=time.monotonic()-self.mic.last_time
        if self.mic.error or age>2:
            self.meter['value']=0;self.meter_text.set('No live input - check / reconnect microphone')
        else:
            db=self.mic.level_db;self.meter['value']=max(0,min(80,db+80))
            self.meter_text.set(f'Live input: {db:.1f} dBFS'+ (' | CLIPPING' if db>-3 else ''))
        if self.busy:
            elapsed=time.monotonic()-self.record_started
            self.status.set(f'Recording: {min(elapsed,5):.1f} / 5.0 s' if elapsed<5 else 'Recognizing words...')
        try:
            audio,result,error=self.events.get_nowait()
            self.complete(audio,result,error)
        except queue.Empty: pass
        self.root.after(50,self.poll)

    def complete(self, audio, result, error):
        self.busy=False;self.last_audio=audio;self.last_result=result
        try: self.last_row=self.log.save(audio,result,self.current_meta,error)
        except Exception as e:
            self.last_row=None;error='Evidence could not be saved: '+str(e)
        self.draw_wave()
        if error:
            self.set_words('');self.result_text.set('MIC / SYSTEM ERROR');self.verdict.configure(foreground='#b3261e')
            self.time_text.set('Decision time: --');self.status.set(error+' | No access granted. Check equipment before retrying.')
        else:
            lines=[f'{i+1}. {w:<9} {p:.3f}' for i,(w,p) in enumerate(zip(result['words'],result['scores']))]
            self.set_words('\n'.join(lines)+'\n\n'+result['reason'])
            self.result_text.set('ACCESS GRANTED' if result['accepted'] else 'ACCESS DENIED')
            self.verdict.configure(foreground='#167348' if result['accepted'] else '#b3261e')
            self.time_text.set(f'Decision time: {result["decision_ms"]:.1f} ms')
            self.status.set('Saved: '+str(self.log.path))
            if result['accepted']:
                self.playing=True;self.player.play(self.video_done)
        summary=self.log.summary()
        frr='--' if summary['FRR'] is None else f'{summary["FRR"]:.0%}'
        far='--' if summary['FAR'] is None else f'{summary["FAR"]:.0%}'
        self.session_text.set(f'{"GA | FROZEN" if self.frozen else "PRACTICE"} | {summary["valid_trials"]} valid trials | Correct {summary["correct"]} | FRR {frr} | FAR {far}')
        self.toggle()

    def set_words(self, text):
        self.word_list.configure(state='normal');self.word_list.delete('1.0','end')
        self.word_list.insert('1.0',text);self.word_list.configure(state='disabled')

    def draw_wave(self):
        self.wave.delete('all');w=max(self.wave.winfo_width(),100);h=max(self.wave.winfo_height(),100)
        self.wave.create_line(0,h/2,w,h/2,fill='#c9d4e0')
        if self.last_audio is None: return
        x=self.last_audio;N=len(x)
        if N==0:return
        for i,(a,b) in enumerate((self.last_result or {}).get('segments',[])):
            self.wave.create_rectangle(a/N*w,0,b/N*w,h,fill='#cee8d8',outline='')
            self.wave.create_text(a/N*w+8,12,text=str(i+1),anchor='w',fill='#155d3b')
        peak=max(float(np.max(np.abs(x))),1e-5)
        # Min/max envelope preserves short peaks when reducing 80,000 samples to pixels.
        for px in range(int(w)):
            block=x[int(px*N/w):max(int((px+1)*N/w),int(px*N/w)+1)]
            self.wave.create_line(px,h/2-float(block.max())/peak*h*.42,
                                  px,h/2-float(block.min())/peak*h*.42,fill='#264f80')

    def on_video_frame(self, index):
        if index==100 and self.log and self.last_row:
            self.root.after_idle(self.capture_open_door)

    def capture_open_door(self):
        if not self.playing:return
        try:
            path=self.log.folder/f'open_door_attempt_{self.last_row["attempt_id"]:03d}.png'
            capture_window(self.root).save(path)
        except Exception as e: self.status.set('Screenshot failed: '+str(e)+'. Take a screenshot manually while the door opens.')

    def video_done(self):
        self.playing=False;self.toggle()

    def reset(self):
        if self.busy:return
        self.player.reset();self.playing=False;self.last_audio=None;self.last_result=None
        self.set_words('');self.draw_wave();self.result_text.set('DOOR SHUT')
        self.verdict.configure(foreground='#23364b');self.time_text.set('Decision time: --');self.toggle()

    def reconnect_mic(self):
        self.mic.start();self.status.set(self.mic.error or 'Microphone reconnected. Check the live meter.')

    def help(self):
        counts=(BASE/'results/door_recording_counts.csv').read_text()
        messagebox.showinfo('Training and GA demonstration',
            counts+'\nTask 4 accuracy: '+f'{self.training["task4"]["Accuracy"]:.1%}'+
            '\n\nPractice with EVERY member, then freeze. Tell the GA the password.\n'+
            '5 genuine: each member once, then two GA-chosen repeats.\n'+
            '5 impostor: reverse, replace, missing last, extra last, room noise.\n'+
            'Enter the actual intended phrase and speaker before each Listen.\n'+
            'Keep the first completed decision. Errors are logged separately.\n'+
            'All evidence is saved under evidence/. Read GA_GUIDE.md.')

    def close(self):
        if self.busy:
            messagebox.showinfo('Attempt pending','Wait for the current attempt to finish so its first decision can be saved.');return
        self.player.reset();self.mic.close();self.root.destroy()


def capture_window(root):
    """Capture this app specifically on Windows, rather than an overlapping app."""
    root.update_idletasks()
    if sys.platform=='win32':
        import ctypes
        from ctypes import wintypes
        get_root=ctypes.windll.user32.GetAncestor
        get_root.argtypes=[wintypes.HWND,wintypes.UINT];get_root.restype=wintypes.HWND
        handle=get_root(root.winfo_id(),2)
        return ImageGrab.grab(window=handle)
    x,y=root.winfo_rootx(),root.winfo_rooty()
    return ImageGrab.grab(bbox=(x,y,x+root.winfo_width(),y+root.winfo_height()))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list-devices',action='store_true');p.add_argument('--device',type=int)
    args=p.parse_args()
    if args.list_devices: print(sd.query_devices());return
    root=tk.Tk()
    try: DoorApp(root,Microphone(args.device))
    except Exception as e:
        messagebox.showerror('Startup failed',str(e)+'\nRun TRAIN_LAB06.cmd if the trained model is missing.');root.destroy();return
    root.mainloop()

if __name__=='__main__':main()
