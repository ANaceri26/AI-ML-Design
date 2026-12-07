"""ELEC 3000 Lab 02, A1-A5. Uses real recordings and manual trim limits.

Run python lab02_audio.py --config audio_settings.json
The program writes available results, then reports any missing inputs.
It never substitutes generated speech for a student's recordings.
"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import spectrogram, resample_poly

WORD_ORDER = ["I", "design", "smart", "circuits", "build", "useful",
              "systems", "test", "bold", "ideas", "and", "make", "cool",
              "things", "work"]
PHRASE_WORDS = {
    "full_sentence": WORD_ORDER,
    "i_build_smart_systems": ["I", "build", "smart", "systems"],
    "i_test_useful_circuits": ["I", "test", "useful", "circuits"],
    "i_make_cool_things": ["I", "make", "cool", "things"],
    "smart_systems_work": ["smart", "systems", "work"],
    "bold_ideas_work": ["bold", "ideas", "work"],
    "i_design_useful_things": ["I", "design", "useful", "things"],
}
FS = 16000


def read_audio(path):
    fs, values = wavfile.read(path)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError(f"Expected a nonempty mono recording: {path}")
    if fs != FS:
        raise ValueError(f"Expected {FS} Hz, found {fs} Hz: {path}")
    if values.dtype == np.uint8:
        audio = (values.astype(np.float64) - 128) / 128
    elif np.issubdtype(values.dtype, np.signedinteger):
        audio = values.astype(np.float64) / (2 ** (values.dtype.itemsize * 8 - 1))
    else:
        audio = values.astype(np.float64)
    if not np.all(np.isfinite(audio)) or np.max(np.abs(audio)) > 1:
        raise ValueError(f"Audio must have finite amplitudes within [-1, 1]: {path}")
    return audio.astype(np.float32)


def audio_properties(audio, fs):
    duration = len(audio) / fs
    peak = np.max(np.abs(audio))
    rms = np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2))
    return duration, float(peak), float(rms)


def proper_downsample(audio, fs, factor):
    if factor < 1 or fs % factor:
        raise ValueError("The factor must be positive and divide the sample rate.")
    reduced_audio = resample_poly(audio, up=1, down=factor)
    return reduced_audio.astype(np.float32), fs // factor


def naive_downsample(audio, fs, factor):
    if factor < 1 or fs % factor:
        raise ValueError("The factor must be positive and divide the sample rate.")
    reduced_audio = audio[::factor]
    reduced_fs = fs // factor
    return reduced_audio.astype(np.float32), reduced_fs


def quantize_audio(audio, bits):
    if not isinstance(bits, int) or bits < 1:
        raise ValueError("Bit depth must be a positive integer.")
    clipped = np.clip(audio, -1.0, 1.0)
    levels = 2 ** bits
    normalized = (clipped + 1.0) / 2.0
    indices = np.round(normalized * (levels - 1))
    quantized = 2.0 * indices / (levels - 1) - 1.0
    return quantized.astype(np.float32)


def apply_fade(clip, fs, fade_ms=5):
    clip = clip.astype(np.float32).copy()
    fade_samples = min(int(fade_ms * fs / 1000), len(clip) // 2)
    if fade_samples > 0:
        ramp = np.linspace(0, 1, fade_samples, dtype=np.float32)
        clip[:fade_samples] *= ramp
        clip[-fade_samples:] *= ramp[::-1]
    return clip


def build_phrase(words, gaps_s, word_clips, fs):
    if not words or len(gaps_s) != len(words) - 1:
        raise ValueError("One gap is required between each pair of words.")
    if any(not np.isfinite(gap) or gap < 0 for gap in gaps_s):
        raise ValueError("Gaps must be finite and nonnegative.")
    pieces = []
    for index, word in enumerate(words):
        clip = word_clips[word]
        if len(clip) == 0:
            raise ValueError(f"Empty word clip: {word}")
        pieces.append(apply_fade(clip, fs))
        if index < len(gaps_s):
            silence = np.zeros(int(gaps_s[index] * fs), dtype=np.float32)
            pieces.append(silence)
    phrase = np.concatenate(pieces)
    peak = np.max(np.abs(phrase))
    if peak > 0:
        phrase = phrase / peak
    return phrase


def save_wav(path, audio, fs):
    wavfile.write(path, fs, np.int16(np.clip(audio, -1, 1) * 32767))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audio_grid(clips, folder, name, spectrum=False, words=False):
    rows, cols = (5, 3) if words else (len(clips), 1)
    fig, axes = plt.subplots(rows, cols, figsize=(14, 13) if words
                             else (11, 2.8 * rows), squeeze=False)
    for ax, (title, audio) in zip(axes.ravel(), clips.items()):
        if spectrum:
            segment = min(256 if words else 512, len(audio))
            overlap = segment // 2 if words else min(384, segment - 1)
            f, t, power = spectrogram(audio, fs=FS, nperseg=segment, noverlap=overlap)
            # Common scale allows comparisons between recording conditions.
            im = ax.pcolormesh(t, f, 10 * np.log10(power + 1e-12),
                               shading="auto", vmin=-120, vmax=-20)
            ax.set_ylim(0, FS / 2)
            ax.set_ylabel("Frequency (Hz)")
            if not words:
                fig.colorbar(im, ax=ax, label="PSD (dB/Hz, reference 1)")
        else:
            time = np.arange(len(audio)) / FS
            ax.plot(time, audio, linewidth=0.7)
            ax.set_ylabel("Amplitude")
            ax.set_ylim(-1.05, 1.05)
            ax.grid(alpha=0.3)
        ax.set_title(title.replace("_", " "))
        ax.set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(folder / name, dpi=170, bbox_inches="tight")
    plt.close(fig)


def run(config_path, folder):
    settings = json.loads(config_path.read_text(encoding="utf-8"))
    root = config_path.resolve().parent
    folder.mkdir(parents=True, exist_ok=True)
    wav_folder = folder / "audio"
    wav_folder.mkdir(exist_ok=True)
    pending = []

    # A1-A2: Measurements are from original amplitudes, without peak scaling.
    sentence_recordings, rows = {}, []
    for condition, record in settings["sentence_recordings"].items():
        path = root / record["file"]
        if not path.exists():
            pending.append(f"Record {condition}: {record['file']}")
            continue
        audio = read_audio(path)
        sentence_recordings[condition] = audio
        duration, peak, rms = audio_properties(audio, FS)
        rows.append(dict(condition=condition, distance_cm=record["distance_cm"],
                         fs=FS, samples=len(audio), duration_s=duration, peak=peak, rms=rms))
    if rows:
        write_csv(folder / "A1_A2_properties.csv", rows)
        audio_grid(sentence_recordings, folder, "A2_waveforms.png")
        audio_grid(sentence_recordings, folder, "A2_spectrograms.png", spectrum=True)
    if len(sentence_recordings) < 3 or "quiet_near" not in sentence_recordings:
        pending.append("A1 needs quiet_near plus at least two other conditions.")

    # A3: Save each playback experiment so it can be heard outside a notebook.
    if "quiet_near" in sentence_recordings:
        natural_audio = sentence_recordings["quiet_near"]
        for rate, name in [(FS, "original"), (2 * FS, "double_rate"),
                            (FS // 2, "half_rate")]:
            save_wav(wav_folder / f"A3_{name}.wav", natural_audio, rate)
        table = [dict(factor=1, method="reference", rate_hz=FS, nyquist_hz=FS / 2,
                      samples=len(natural_audio), duration_s=len(natural_audio) / FS,
                      fully_intelligible="Enter after listening", observed_change="Enter after listening")]
        for factor in [2, 4, 8]:
            for method, function in [("proper", proper_downsample), ("naive", naive_downsample)]:
                reduced, rate = function(natural_audio, FS, factor)
                save_wav(wav_folder / f"A3_{method}_factor_{factor}.wav", reduced, rate)
                table.append(dict(factor=factor, method=method, rate_hz=rate,
                                  nyquist_hz=rate / 2, samples=len(reduced),
                                  duration_s=len(reduced) / rate,
                                  fully_intelligible="Enter after listening",
                                  observed_change="Enter after listening"))
        write_csv(folder / "A3_downsampling.csv", table)
        for rate, name in [(FS // 2, "correct_rate"), (FS, "original_rate")]:
            save_wav(wav_folder / f"A3_every_second_{name}.wav", natural_audio[::2], rate)
        bit_rows = []
        for bits in [16, 8, 4, 2]:
            quantized = quantize_audio(natural_audio, bits)
            # The WAV container stays 16-bit; only amplitude levels are simulated.
            save_wav(wav_folder / f"A3_simulated_{bits}_bit.wav", quantized, FS)
            bit_rows.append(dict(bits=bits, levels=2**bits, pcm_bit_rate=FS * bits,
                                 error_rms=float(np.sqrt(np.mean((quantized - natural_audio)**2)))))
        write_csv(folder / "A3_bit_depth.csv", bit_rows)

    # A4: First save the raw grid, which is used to choose manual boundaries.
    word_clips = {}
    for word in WORD_ORDER:
        path = root / settings["word_files"][word]
        if path.exists():
            word_clips[word] = read_audio(path)
        else:
            pending.append(f"Record word {word}: {settings['word_files'][word]}")
    if len(word_clips) == 15:
        audio_grid(word_clips, folder, "A4_word_waveforms.png", words=True)
        trimmed_clips, trim_rows = {}, []
        for word in WORD_ORDER:
            pair = settings["trim_limits"][word]
            if pair is None:
                pending.append(f"Choose manual trim limits for {word} from its waveform.")
                continue
            start_s, end_s = pair
            if not (0 <= start_s < end_s <= len(word_clips[word]) / FS):
                raise ValueError(f"Trim times outside recording for {word}: {pair}")
            start_sample = int(start_s * FS)
            end_sample = int(end_s * FS)
            if end_sample - start_sample < 2:
                raise ValueError(f"Trim for {word} must retain at least two samples.")
            trimmed_clips[word] = word_clips[word][start_sample:end_sample]
            save_wav(wav_folder / f"A4_trimmed_{word.lower()}.wav", trimmed_clips[word], FS)
            trim_rows.append(dict(word=word, start_s=start_s, end_s=end_s,
                                  start_sample=start_sample, end_sample=end_sample,
                                  samples=end_sample - start_sample))
        if len(trimmed_clips) == 15:
            write_csv(folder / "A4_manual_trims.csv", trim_rows)
            audio_grid(trimmed_clips, folder, "A4_word_spectrograms.png", spectrum=True, words=True)
            # A5: Export all seven phrases and one +0.20-second gap experiment.
            gap_rows = []
            for name, words in PHRASE_WORDS.items():
                gaps = settings["phrase_gaps"][name]
                phrase = build_phrase(words, gaps, trimmed_clips, FS)
                save_wav(wav_folder / f"{name}.wav", phrase, FS)
                gap_rows.append(dict(phrase=name, words=" ".join(words),
                                     gaps_s=json.dumps(gaps), duration_s=len(phrase) / FS))
            write_csv(folder / "A5_phrase_gaps.csv", gap_rows)
            gaps = list(settings["phrase_gaps"]["i_make_cool_things"])
            gaps[1] += 0.20
            changed = build_phrase(PHRASE_WORDS["i_make_cool_things"], gaps, trimmed_clips, FS)
            save_wav(wav_folder / "A5_gap_plus_020.wav", changed, FS)
    pending.append("Listen to the audio outputs and enter your observations in the report.")
    (folder / "remaining_steps.txt").write_text("\n".join(pending), encoding="utf-8")
    print("\n".join(pending))
    return pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("audio_settings.json"))
    parser.add_argument("--output", type=Path, default=Path("results/audio"))
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == "__main__":
    main()
