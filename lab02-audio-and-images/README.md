# Lab 2: How sound and pictures are stored as numbers

- **Audio part:** a recording is just a long list of numbers. This part looks at sample rate and bit depth, cuts single words out of recordings, and joins them into new sentences with different gaps between words.
- **Image part:** a grayscale picture is a grid of numbers. Using handwritten digits from the MNIST dataset, this part normalises, flattens, rebuilds and filters images to show what changes and what doesn't.

## Files

| File / folder | What it is |
|---|---|
| `lab02_audio.py` | Audio experiments. Settings are in `audio_settings.json` |
| `lab02_images.py` | Image experiments on MNIST digits |
| `results/images/` | All the image results (plots and printed output) |
| `Lab02_Record_and_Run.ipynb` | Notebook to record your voice and run everything in Google Colab |
| `Record_Individual_Words.ipynb` | Notebook to record single words |
| `inputs/` | Put your own recordings here (not uploaded, for privacy) |
| `Lab02_Report.pdf` | Report. The audio measurement tables are blank in this copy |

## Run it

```
python -m pip install -r requirements.txt
python lab02_images.py
```

The first run downloads the MNIST digits automatically.

For the audio part, record yourself first (easiest with `Lab02_Record_and_Run.ipynb` in Google Colab), put the files in `inputs/sentences/` and `inputs/words/`, then run:

```
python lab02_audio.py
```
