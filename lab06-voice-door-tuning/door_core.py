"""Recognition and evidence functions, independent of the desktop UI."""
from pathlib import Path
import csv
import hashlib
import json
import time
from datetime import datetime
import numpy as np
from scipy.io import wavfile
from lab5_analysis import SR, HOP, FRAME, WORDS, frames, extract_features

BASE = Path(__file__).resolve().parent

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate_settings(settings):
    p = settings['password']
    if len(p) < 2 or any(w not in WORDS for w in p):
        raise ValueError('Password must contain at least two of: ' + ', '.join(WORDS))
    for name, lo, hi in [('min_score', 0, 1), ('rise_db', 0, 60),
                         ('gap_s', .01, 2), ('min_word_s', .025, 2)]:
        value = float(settings[name])
        if not np.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f'{name} must be between {lo} and {hi}')

def split_words(x, rise_db=12.0, gap_s=.12, min_word_s=.15):
    """Lab handout segmentation; return sample-index pairs."""
    if len(x) < FRAME:
        return []
    e = 10 * np.log10(np.mean(frames(x) ** 2, axis=1) + 1e-12)
    quiet = e[e > -90]
    floor = np.percentile(quiet, 20) if len(quiet) else -90.0
    on = np.flatnonzero(e > floor + rise_db)
    if len(on) == 0:
        return []
    groups = np.split(on, np.flatnonzero(np.diff(on) > gap_s * SR / HOP) + 1)
    return [(int(g[0]*HOP), min(int(g[-1]*HOP+FRAME), len(x))) for g in groups
            if (g[-1]-g[0])*HOP/SR >= min_word_s]

def check_audio(x):
    """Digital silence is a device error; ordinary room noise is a valid attempt."""
    if len(x) != 5 * SR or not np.isfinite(x).all():
        raise ValueError('Microphone error: incomplete or non-finite 5-second recording')
    if np.ptp(x) < 1e-7:
        raise ValueError('Microphone error: digital silence / muted or disconnected input')

def decide(x, model, settings):
    start = time.perf_counter()
    validate_settings(settings)
    x = np.asarray(x, dtype=np.float64)
    check_audio(x)
    x = x - x.mean()
    segs = split_words(x, **{k: settings[k] for k in ['rise_db','gap_s','min_word_s']})
    words, scores = [], []
    # Display every detected segment even when the number of words is wrong.
    for a, b in segs:
        probs = model.predict_proba(extract_features(x[a:b])[None, :])[0]
        k = int(np.argmax(probs))
        words.append(WORDS[int(model.classes_[k])])
        scores.append(float(probs[k]))
    password = settings['password']
    if not segs:
        reason = 'No speech detected'
    elif len(segs) != len(password):
        reason = f'{len(segs)} words detected; expected {len(password)}'
    elif words != password:
        k = next(i for i, (a,b) in enumerate(zip(words,password)) if a != b)
        reason = f'Word {k+1} is {words[k]}, expected {password[k]}'
    elif min(scores) < settings['min_score']:
        k = int(np.argmin(scores))
        reason = f'Low score on word {k+1}: {scores[k]:.3f} < {settings["min_score"]:.3f}'
    else:
        reason = 'Complete password matched in order'
    accepted = bool(words == password and scores and min(scores) >= settings['min_score'])
    return dict(accepted=accepted, words=words, scores=scores, segments=segs,
                reason=reason, decision_ms=(time.perf_counter()-start)*1000)

FIELDS = ['attempt_id','timestamp','phase','trial_number','trial_type','phrase_spoken',
          'speaker','detected_words','scores','decision','reason','correct','decision_ms',
          'wav_file','settings_json']

class TrialLog:
    """Append-only trial rows; settings and source/model hashes are saved at freeze."""
    def __init__(self, parent, settings, assessed=False):
        self.folder = Path(parent)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.folder.mkdir(parents=True)
        self.settings = json.loads(json.dumps(settings))
        self.assessed = assessed
        self.rows = []
        self.path = self.folder/'trials.csv'
        snapshot = dict(settings=self.settings, phase='GA' if assessed else 'practice',
                        model_sha256=digest(BASE/'class_model.joblib'),
                        source_sha256={p: digest(BASE/p) for p in
                            ['lab5_analysis.py','door_core.py','door_app.py','config.py']})
        (self.folder/'frozen_settings.json').write_text(json.dumps(snapshot,indent=2))
        with self.path.open('w',newline='',encoding='utf-8') as f:
            f.write('# ' + json.dumps(snapshot, separators=(',',':')) + '\n')
            csv.DictWriter(f,fieldnames=FIELDS).writeheader()

    def save(self, x, result, meta, error=None):
        attempt = len(self.rows)+1
        wav_name = f'attempt_{attempt:03d}.wav' if x is not None else ''
        if x is not None:
            wavfile.write(self.folder/wav_name, SR,
                          np.round(np.clip(x,-1,32767/32768)*32768).astype(np.int16))
        decision = 'ERROR' if error else ('GRANTED' if result['accepted'] else 'DENIED')
        valid_count = sum(r['decision'] != 'ERROR' for r in self.rows)
        expected = meta['trial_type'] == 'Genuine'
        row = dict(attempt_id=attempt,timestamp=datetime.now().astimezone().isoformat(),
                   phase='GA' if self.assessed else 'practice',
                   trial_number='' if error else valid_count+1,
                   trial_type=meta['trial_type'],phrase_spoken=meta['phrase'],speaker=meta['speaker'],
                   detected_words=' '.join(result.get('words',[])),
                   scores=json.dumps(result.get('scores',[])),decision=decision,
                   reason=str(error) if error else result['reason'],
                   correct='' if error else result['accepted']==expected,
                   decision_ms=result.get('decision_ms',''),wav_file=wav_name,
                   settings_json=json.dumps(self.settings,separators=(',',':')))
        with self.path.open('a',newline='',encoding='utf-8') as f:
            csv.DictWriter(f,fieldnames=FIELDS).writerow(row)
        self.rows.append(row)
        summary = self.summary()
        (self.folder/'summary.json').write_text(json.dumps(summary,indent=2))
        return row

    def summary(self):
        valid = [r for r in self.rows if r['decision'] != 'ERROR']
        genuine = [r for r in valid if r['trial_type']=='Genuine']
        impostor = [r for r in valid if r['trial_type']=='Impostor']
        fr = sum(r['decision']=='DENIED' for r in genuine)
        fa = sum(r['decision']=='GRANTED' for r in impostor)
        return dict(valid_trials=len(valid),correct=sum(r['correct'] for r in valid),
                    genuine_trials=len(genuine),impostor_trials=len(impostor),
                    false_rejections=fr,false_acceptances=fa,
                    FRR=fr/len(genuine) if genuine else None,
                    FAR=fa/len(impostor) if impostor else None,
                    ten_trial_record_complete=len(genuine)==5 and len(impostor)==5)
