import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from scipy.signal.windows import hann

# -----------------------------------------------------------------------------
# 1. Experimental Setup & Parameter Configuration
# -----------------------------------------------------------------------------
sampling_rate = 44100  # Standard audio sampling rate (Hz)
target_freq = 391.995  # Central frequency of the tone (Hz)

# Define the 4 different experimental durations (Delta t) in seconds
durations = [0.2, 0.04, 0.01, 0.002]  # From 200 ms down to 2 ms

# Create the figure for plotting the results
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

print(f"{'Duration (Δt)':<15} | {'Measured Bandwidth (Δf)':<25} | {'Uncertainty Product (Δt × Δf)':<30}")
print("-" * 78)

# -----------------------------------------------------------------------------
# 2. Run the Experiment for Each Duration
# -----------------------------------------------------------------------------
for i, dt in enumerate(durations):
    # Generate the time vector
    t = np.arange(0, dt, 1 / sampling_rate)

    # Generate a pure sine wave
    signal = np.sin(2 * np.pi * target_freq * t)

    # Apply a Hann window function to smooth edges and prevent digital artifact clicks
    window = hann(len(signal))
    windowed_signal = signal * window

    # 3. Frequency Analysis via FFT
    # Pad the short signals with zeros to get high-resolution frequency curves
    n_fft = max(len(windowed_signal), 16384)
    fft_values = fft(windowed_signal, n=n_fft)
    frequencies = fftfreq(n_fft, 1 / sampling_rate)

    # Take the positive magnitude spectrum and normalize it
    pos_mask = frequencies >= 0
    freq_axis = frequencies[pos_mask]
    magnitude = np.abs(fft_values[pos_mask])
    magnitude /= np.max(magnitude)  # Peak normalized to 1.0

    # 4. Measure Frequency Uncertainty (Δf) at Half-Maximum (-3dB / 0.707 amplitude)
    half_max = 0.707
    # Find indices where amplitude is above half-maximum
    above_half = np.where(magnitude >= half_max)[0]

    if len(above_half) > 0:
        f_low = freq_axis[above_half[0]]
        f_high = freq_axis[above_half[-1]]
        df = f_high - f_low  # Delta f bandwidth
    else:
        df = 0

    # Calculate the Uncertainty product
    uncertainty_product = dt * df

    # Print data row
    print(
        f"{dt*1000:>6.1f} ms       | {df:>18.2f} Hz           | {uncertainty_product:>20.4f}"
    )

    # 5. Plot Visualizations
    ax = axes[i]
    ax.plot(freq_axis, magnitude, label=f"Spectrum (Δt = {dt*1000:.1f}ms)", color="C0")
    ax.axhline(
        y=half_max,
        color="r",
        linestyle="--",
        alpha=0.7,
        label="Half-Maximum (-3 dB)",
    )

    # Highlight the bandwidth region
    ax.axvspan(f_low, f_high, color="red", alpha=0.1, label=f"Δf = {df:.1f} Hz")

    ax.set_title(f"Duration: {dt*1000:.1f} ms (Δt × Δf = {uncertainty_product:.3f})")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized Magnitude")
    ax.set_xlim(0, target_freq + 600)  # Zoom into the 1kHz zone
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")

plt.tight_layout()
plt.show()
