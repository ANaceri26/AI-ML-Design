# Lab 5: Spoken word recognition and a voice password door

Our team recorded 4 words: **Hello, Windsor, Canada, Zebra**. A model learns to tell them apart from simple sound features.

What we tested:

- **Train and test on the same person:** about **90%** correct for me.
- **Train on one person, test on another:** much worse (10% to 55%). Voices differ a lot.
- **Train on two people, test on the third:** about **48%** correct.
- **With 100 recordings per word per person:** up to **70%** correct on a new person.

Then we built the **voice door** (`voice-door/` folder): a desktop app that listens for a two-word password (for example "Hello Canada") and plays a door-opening video if it hears the right words.

## Files

| File / folder | What it is |
|---|---|
| `Lab05_Analysis.ipynb` | The full analysis with results |
| `lab5_analysis.py` | The same analysis as a plain script |
| `recording_browser.py` | A window to browse, play and check every recording |
| `results/`, `figures/` | All results tables and charts |
| `Lab05_Report.pdf` | Our team report |
| `voice-door/` | The voice password door app (has its own README) |

## Run it

The recordings are not included (privacy). Record your own 2-second WAV files (16 kHz) of each word and put them like this:

```
lab05_data/
  Abderrahmene/
    train/   me_Hello_1.wav, me_Hello_2.wav, ... me_Zebra_5.wav
    test/    me_Hello_1.wav, ...
  Samuel/
  Aaron/
```

File names must end in `_Word_Number.wav`. To use your own names for the folders, change the `TEAM` list near the top of `lab5_analysis.py`.

Then:

```
python -m pip install -r requirements.txt
python lab5_analysis.py
python recording_browser.py
```

The `lab05_data/` folder is ignored by Git, so your recordings never get uploaded.
