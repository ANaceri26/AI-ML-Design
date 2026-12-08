"""Software checks only. These are NOT GA trials or live recognition measurements."""
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import door_core as core
from door_app import Microphone

SETTINGS=dict(password=['Hello','Canada'],min_score=.6,rise_db=12.,gap_s=.12,min_word_s=.15)

class FakeModel:
    classes_=np.array([0,1,2,3])
    def __init__(self, words, score=.9):self.words=iter(words);self.score=score
    def predict_proba(self, X):
        p=np.full(4,(1-self.score)/3);p[next(self.words)]=self.score
        return p[None,:]

class Tests(unittest.TestCase):
    def setUp(self):self.noise=np.random.default_rng(3000).normal(0,.001,80000)
    def decision(self, labels, confidence=.9):
        segs=[(1000+i*8000,6000+i*8000) for i in range(len(labels))]
        with patch.object(core,'split_words',return_value=segs),patch.object(core,'extract_features',return_value=np.zeros(26)):
            return core.decide(self.noise,FakeModel(labels,confidence),SETTINGS)
    def test_password(self):self.assertTrue(self.decision([0,2])['accepted'])
    def test_reverse(self):self.assertFalse(self.decision([2,0])['accepted'])
    def test_substitution(self):self.assertFalse(self.decision([0,3])['accepted'])
    def test_missing(self):self.assertIn('1 words',self.decision([0])['reason'])
    def test_extra(self):self.assertFalse(self.decision([0,2,3])['accepted'])
    def test_threshold(self):self.assertIn('Low score',self.decision([0,2],.59)['reason'])
    def test_threshold_boundary(self):self.assertTrue(self.decision([0,2],.6)['accepted'])
    def test_room_noise(self):self.assertEqual(core.decide(self.noise,FakeModel([]),SETTINGS)['reason'],'No speech detected')
    def test_muted(self):
        with self.assertRaisesRegex(ValueError,'muted'):core.decide(np.zeros(80000),FakeModel([]),SETTINGS)
    def test_disconnected(self):
        with self.assertRaisesRegex(RuntimeError,'disconnected'):Microphone().record()
    def test_bad_audio(self):
        for x in [np.ones(100),np.full(80000,np.nan)]:
            with self.assertRaises(ValueError):core.check_audio(x)
    def test_segmentation(self):
        x=self.noise.copy()
        t=np.arange(8000)/16000
        for start in [8000,24000]:x[start:start+8000]+=.1*np.sin(2*np.pi*300*t)
        self.assertEqual(len(core.split_words(x)),2)
    def test_class_mapping(self):
        model=FakeModel([0,2]);model.classes_=np.array([2,1,0,3])
        with patch.object(core,'split_words',return_value=[(0,8000),(9000,17000)]),patch.object(core,'extract_features',return_value=np.zeros(26)):
            result=core.decide(self.noise,model,SETTINGS)
            self.assertEqual(result['words'],['Canada','Hello'])
            self.assertFalse(result['accepted'])
    def test_log_and_denominators(self):
        with tempfile.TemporaryDirectory() as folder:
            log=core.TrialLog(folder,SETTINGS,assessed=True)
            for kind,labels in [('Genuine',[0,2]),('Genuine',[2,0]),('Impostor',[0,2]),('Impostor',[2,0])]:
                log.save(self.noise,self.decision(labels),dict(trial_type=kind,phrase='test',speaker='software test'))
            log.save(np.zeros(80000),{},dict(trial_type='Genuine',phrase='test',speaker='software test'),error='muted')
            s=log.summary();self.assertEqual(s['FRR'],.5);self.assertEqual(s['FAR'],.5)
            self.assertEqual(s['valid_trials'],4);self.assertEqual(s['correct'],2)
            self.assertFalse(s['ten_trial_record_complete'])
            self.assertTrue(log.path.read_text().startswith('# '))
            self.assertEqual(len(list(log.folder.glob('*.wav'))),5)

if __name__=='__main__':unittest.main(verbosity=2)
