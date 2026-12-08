# Voice password door

A desktop app that acts like a door with a voice lock. Say the password (default **"Hello Canada"**). If it hears the right two words, it plays a door-opening video.

## Run it (Windows)

1. Install Python 3.10 or 3.11 from [python.org](https://www.python.org/downloads/).
2. Double-click `SETUP_WINDOWS.cmd` once. It installs what the app needs.
3. Double-click `START_DOOR.cmd`.
4. Click **Listen - 5 seconds** and say the password, leaving a short gap between words.

The trained model (`door_model.joblib`) is included, so the app works without any recordings.

Wrong microphone? List them and pick one by number:

```
.venv\Scripts\python.exe door_app.py --list-devices
.venv\Scripts\python.exe door_app.py --device 1
```

## Files

| File | What it is |
|---|---|
| `door_app.py` | The door app |
| `door_core.py` | Turns a recording into words and makes the open / stay shut decision |
| `config.py` | The password and default settings |
| `train_door.py` | Retrains the model (needs your own recordings in `lab05_data/`) |
| `test_door.py` | Automatic checks of the app's logic |
| `CEI_Door_Analysis.ipynb` | Notebook with the training results |
| `results/` | Model accuracy and recording counts |

To change the password, edit `config.py`. It must use words the model knows: Hello, Windsor, Canada, Zebra.
