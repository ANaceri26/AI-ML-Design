# Lab 6: Retraining the voice door and picking the best settings

The Lab 5 door was trained on just our 3 voices. Here we retrained it on recordings from the **whole class (61 people, about 20,800 clips)** so it works for more voices.

Then each of us tried the door **100 times with the right password** and **100 times with noise** (other words, music, background sounds), each using a different setting (A, B or C). We counted how often it:

- opened for the right password (we want this high), and
- opened for noise (we want this close to zero).

Then we chose the setting that best met the targets we wrote down before testing.

## Files

| File / folder | What it is |
|---|---|
| `TRAIN_LAB06.cmd` | Step 1: trains the model on the class recordings |
| `CHECK_DOOR.cmd` | Step 2: quick test of the door app |
| `RECORD_TRIALS.cmd` | Step 3: runs the 100 + 100 test attempts |
| `ANALYZE_RESULTS.cmd` | Step 4: works out the results and picks a setting |
| `lab06.py`, `workflow.py`, `door_app.py`, `door_core.py` | The code behind those steps |
| `config.py` | The password |
| `results/` | Recording counts, training summary and my trial logs |
| `Forms/` | Our filled-in lab handout and recording sheets |

## Run it (Windows)

1. Install Python 3.11 or 3.12 from [python.org](https://www.python.org/downloads/).
2. You need the class recordings as `_class_data_flat.zip` (from the course, not included here). Put it in this folder.
3. Double-click the `.cmd` files in order: `TRAIN_LAB06`, `CHECK_DOOR`, `RECORD_TRIALS`, `ANALYZE_RESULTS`.

The first run sets up everything it needs automatically. No class data? Train on your own recordings instead, in the same file format (`S01_0001_Hello.wav` = speaker, take number, word).
