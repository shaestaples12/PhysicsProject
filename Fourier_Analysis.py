import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, windows

FILE_NAME = "audacity_data.csv"
SAMPLING_FREQUENCY = 44100
NUM_PEAKS = 15
MIN_PROMINENCE = 0.01
REMOVE_DC = True
APPLY_WINDOW = True
ZOOM_FREQUENCY = 2000

data = pd.read_csv(FILE_NAME, header=None)
amplitude = data.iloc[:, 0].to_numpy(dtype=float)
amplitude = amplitude[np.isfinite(amplitude)]
N = len(amplitude)
dt = 1 / SAMPLING_FREQUENCY
time = np.arange(N) * dt
duration = N / SAMPLING_FREQUENCY


print("\nAUDIO INFORMATION")
print("----------------------------")
print(f"Number of samples: {N}")
print(f"Sampling frequency: {SAMPLING_FREQUENCY} Hz")
print(f"Sampling interval: {dt:.8f} seconds")
print(f"Duration: {duration:.4f} seconds")
print(f"Frequency resolution: {SAMPLING_FREQUENCY/N:.4f} Hz")

signal = amplitude.copy()
if REMOVE_DC:
    signal -= np.mean(signal)
if APPLY_WINDOW:
    window = windows.hann(N)
    signal *= window
    window_correction = np.mean(window)
else:
    window_correction = 1.0

fft_values = np.fft.rfft(signal)
frequencies = np.fft.rfftfreq(
    N,
    d=dt
)
fft_amplitude = (
    np.abs(fft_values) * 2 / (N * window_correction)
)
fft_amplitude[0] /= 2
if N % 2 == 0:
    fft_amplitude[-1] /= 2

peaks, properties = find_peaks(
    fft_amplitude,
    prominence=MIN_PROMINENCE * np.max(fft_amplitude),
    distance=1
)

sorted_indices = np.argsort(
    fft_amplitude[peaks]
)[::-1]
peaks = peaks[sorted_indices]
top_peaks = peaks[:NUM_PEAKS]

results = pd.DataFrame({
    "Frequency (Hz)": frequencies[top_peaks],
    "Amplitude": fft_amplitude[top_peaks]
})

results = results.sort_values(
    by="Amplitude",
    ascending=False
).reset_index(drop=True)


print("\nDOMINANT FREQUENCIES")
print("----------------------------")

if len(results) == 0:
    print("No prominent frequency peaks found.")

else:
    print(results.to_string(index=False))

results.to_csv(
    "dominant_frequencies.csv",
    index=False
)

print("\nResults saved to dominant_frequencies.csv")


plt.figure(figsize=(12, 5))

plt.plot(time, amplitude, linewidth=0.8)

plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.title("Original Audio Signal")

plt.grid(True)
plt.tight_layout()

plt.show()


plt.figure(figsize=(12, 5))

plt.plot(
    frequencies,
    fft_amplitude,
    linewidth=0.8,
    label="FFT Spectrum"
)

plt.scatter(
    frequencies[top_peaks],
    fft_amplitude[top_peaks],
    color="red",
    label="Dominant Frequencies",
    zorder=3
)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")

plt.title("Fourier Frequency Spectrum")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.show()


plt.figure(figsize=(12, 5))

plt.plot(
    frequencies,
    fft_amplitude,
    linewidth=0.8
)

zoom_peaks = top_peaks[
    frequencies[top_peaks] <= ZOOM_FREQUENCY
]

plt.scatter(
    frequencies[zoom_peaks],
    fft_amplitude[zoom_peaks],
    color="red",
    label="Dominant Frequencies",
    zorder=3
)

plt.xlim(0, min(
    ZOOM_FREQUENCY,
    SAMPLING_FREQUENCY / 2
))

plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")

plt.title(
    f"Frequency Spectrum (0–{ZOOM_FREQUENCY} Hz)"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.show()


print("\nFOURIER ANALYSIS COMPLETE")
print("----------------------------")

print(f"Analyzed duration: {duration:.4f} seconds")
print(f"Frequency resolution: {SAMPLING_FREQUENCY/N:.4f} Hz")
print(f"Maximum analyzable frequency: {SAMPLING_FREQUENCY/2:.2f} Hz")

print("\nExported file: dominant_frequencies.csv")

