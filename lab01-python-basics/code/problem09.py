from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import librosa
import librosa.display

# Run from the extracted Lab01Submission folder.
audio_path = Path("original_short_melody_3s.wav")
figure_dir = Path("figures")
figure_dir.mkdir(exist_ok=True)

audio, sample_rate = sf.read(audio_path, dtype="float64")
if audio.size == 0:
    raise ValueError("The audio file is empty.")
if not np.all(np.isfinite(audio)):
    raise ValueError("The audio contains invalid samples.")

channels = 1 if audio.ndim == 1 else audio.shape[1]
signal = audio if channels == 1 else audio.mean(axis=1)
sample_count = len(signal)
duration = sample_count / sample_rate
maximum = np.max(np.abs(signal))
average = np.mean(signal)
mean_absolute = np.mean(np.abs(signal))

print("Loaded:", audio_path.name)
print("Samples:", sample_count)
print("Channels:", channels)
print(f"Duration: {duration:.3f} s")
print(f"Sampling rate: {sample_rate} Hz")
print(f"Maximum amplitude (absolute): {maximum:.6f}")
print(f"Average amplitude (signed): {average:.6f}")
print(f"Mean absolute amplitude: {mean_absolute:.6f}")

time = np.arange(sample_count) / sample_rate
plt.figure(figsize=(9, 3.4))
plt.plot(time, signal, linewidth=0.6)
plt.xlabel("Time (s)")
plt.ylabel("Amplitude (full scale)")
plt.title("Audio waveform")
plt.tight_layout()
plt.savefig(figure_dir / "audio_waveform.png", dpi=200)
plt.show()

frequencies = np.fft.rfftfreq(sample_count, d=1 / sample_rate)
spectrum = np.abs(np.fft.rfft(signal)) / sample_count
# Double positive-frequency bins, except DC and the Nyquist bin.
if sample_count % 2 == 0:
    spectrum[1:-1] *= 2
else:
    spectrum[1:] *= 2
plt.figure(figsize=(9, 3.4))
plt.plot(frequencies, spectrum, linewidth=0.8)
plt.xlim(0, sample_rate / 2)
plt.xlabel("Frequency (Hz)")
plt.ylabel("One-sided amplitude")
plt.title("Frequency spectrum of the complete recording")
plt.tight_layout()
plt.savefig(figure_dir / "audio_fft.png", dpi=200)
plt.show()

n_fft = 1024
hop = 256
stft = librosa.stft(signal, n_fft=n_fft, hop_length=hop)
power_db = librosa.power_to_db(np.abs(stft) ** 2, ref=np.max)
plt.figure(figsize=(9, 3.4))
librosa.display.specshow(power_db, sr=sample_rate,
    hop_length=hop, x_axis="time", y_axis="linear", cmap="magma")
plt.colorbar(format="%+2.0f dB", label="dB relative to peak")
plt.title("Spectrogram")
plt.tight_layout()
plt.savefig(figure_dir / "audio_spectrogram.png", dpi=200)
plt.show()

mel_power = librosa.feature.melspectrogram(y=signal,
    sr=sample_rate, n_fft=n_fft, hop_length=hop, n_mels=64,
    fmax=sample_rate / 2)
mel_db = librosa.power_to_db(mel_power, ref=np.max)
plt.figure(figsize=(9, 3.4))
librosa.display.specshow(mel_db, sr=sample_rate,
    hop_length=hop, x_axis="time", y_axis="mel",
    fmax=sample_rate / 2, cmap="magma")
plt.colorbar(format="%+2.0f dB", label="dB relative to peak")
plt.title("Mel spectrogram with 64 frequency bands")
plt.tight_layout()
plt.savefig(figure_dir / "audio_mel.png", dpi=200)
plt.show()
