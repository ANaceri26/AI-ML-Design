# AI-ML-Design

These are my labs from a university engineering design course on AI and machine learning (Fall 2026).
The labs build up to one goal: **a door that opens when you say the right password.**

## What's inside

| Lab | What it does | Main tools |
|---|---|---|
| [Lab 1](lab01-python-basics) | Python warm-up: small programs, then plots of a sound file and filters on photos | Python, NumPy, OpenCV, librosa |
| [Lab 2](lab02-audio-and-images) | How sound and pictures are stored as numbers, and how to change them with code | Python, SciPy, TensorFlow |
| [Lab 3](lab03-arduino-sound-meter) | A small board with a microphone measures loudness, blinks an LED, and counts claps | Arduino, XIAO ESP32-S3 |
| [Lab 4](lab04-digit-recognizer) | A neural network that reads handwritten digits (about 95% correct) | TensorFlow / Keras |
| [Lab 5](lab05-word-recognition) | Recognises 4 spoken words and uses them as a voice password for a door | scikit-learn, Tkinter |
| [Lab 6](lab06-voice-door-tuning) | Retrains the voice door on the whole class's recordings and picks the best settings | scikit-learn |

The final project, a voice-controlled model elevator, is in its own repo: **voice-controlled-elevator**.

## Try it yourself

1. Install Python 3.10, 3.11 or 3.12 from [python.org](https://www.python.org/downloads/). Tick **"Add Python to PATH"** during install.
2. Download this repo: green **Code** button > **Download ZIP**, then unzip it.
3. Open a lab folder and follow its README.

Every lab has a `requirements.txt` file listing what it needs. Open a terminal in the lab folder and run:

```
python -m pip install -r requirements.txt
```

## Left out on purpose

- **Voice recordings.** Mine, my teammates' and the class dataset are personal, so they're not here. To rerun Labs 2, 5 and 6, record your own (each lab README says where to put them).
- **Student ID numbers.** Replaced with `ID01`, `ID02`, ... in files and blacked out in the PDFs.
- **The instructor's handouts.**

## Team

Labs 4 to 6 were team work with my Team 27 teammates, Samuel and Aaron.
