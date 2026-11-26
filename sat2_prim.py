import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from matplotlib.colors import TwoSlopeNorm

print("=" * 70)
print("FIGURE 2: SATURATOR SPECTROGRAM ANALYSIS")
print("Aliasing Reduction via 4x Oversampling")
print("=" * 70)

# ============================================================
# 1. SATURATOR FUNCTIONS
# ============================================================

def soft_clipper(x, a):
    """Enhanced soft clipper: f(x) = x / (1 + a * x^2)"""
    return x / (1 + a * x**2)

def hard_clipper(x):
    """Hard clipper: clips between -1 and 1"""
    return np.clip(x, -1, 1)

def tanh_saturator(x):
    """Hyperbolic tangent saturator"""
    return np.tanh(x)

# ============================================================
# 2. OVERSAMPLING FUNCTION
# ============================================================

def apply_oversampling(input_signal, fs, nonlinear_func,
                       oversample_factor=4,
                       aa_order=12,
                       aa_cutoff=19845.0):
    """
    4x oversampling with a causal 12th-order Butterworth
    anti-aliasing filter at 19.845 kHz.
    """
    upsampled = np.zeros(len(input_signal) * oversample_factor)
    upsampled[::oversample_factor] = input_signal

    fs_os = fs * oversample_factor
    nyquist_os = fs_os / 2

    # Anti-imaging filter after zero-stuffing upsampling
    sos_up = signal.butter(
        aa_order,
        aa_cutoff / nyquist_os,
        btype="low",
        output="sos"
    )
    upsampled_filtered = signal.sosfilt(sos_up, upsampled) * oversample_factor

    # Nonlinear saturation at the oversampled rate
    processed = nonlinear_func(upsampled_filtered)

    # Causal anti-aliasing filter before decimation
    sos_down = signal.butter(
        aa_order,
        aa_cutoff / nyquist_os,
        btype="low",
        output="sos"
    )
    processed_filtered = signal.sosfilt(sos_down, processed)

    # Decimate back to the base sampling rate
    downsampled = processed_filtered[::oversample_factor]

    return downsampled[:len(input_signal)]

# ============================================================
# 3. GENERATE TEST SIGNAL
# ============================================================

FS = 44100
DURATION = 2.0
DRIVE = 10.0
F_START = 1000.0
F_STOP = 10000.0

t = np.arange(int(FS * DURATION)) / FS

# Linear chirp: 1 kHz -> 10 kHz
instantaneous_frequency = F_START + (F_STOP - F_START) * t / DURATION
phase = 2 * np.pi * np.cumsum(instantaneous_frequency) / FS
input_signal = DRIVE * np.sin(phase)

print(f"Input signal: linear chirp {F_START:.0f} Hz -> {F_STOP:.0f} Hz")
print(f"Duration: {DURATION:.1f} s, Sample rate: {FS} Hz")
print(f"Drive: {DRIVE:.0f}x\n")

# ============================================================
# 4. PROCESS SATURATORS
# ============================================================

saturators = [
    ("Hard Clipper", hard_clipper, None),
    ("Tanh Saturator", tanh_saturator, None),
    ("Soft Clipper (a = 1.0)", soft_clipper, 1.0),
    ("Soft Clipper (a = 0.5)", soft_clipper, 0.5),
    ("Soft Clipper (a = 0.3)", soft_clipper, 0.3),
]

results = []

print("Processing saturators...")

for name, func, param in saturators:
    # Panel A: no oversampling
    if param is not None:
        y_no_os = func(input_signal, param)
    else:
        y_no_os = func(input_signal)

    # Panel B: 4x oversampling + causal 12th-order Butterworth AA filter
    if param is not None:
        y_os = apply_oversampling(
            input_signal, FS, lambda x: func(x, param)
        )
    else:
        y_os = apply_oversampling(input_signal, FS, func)

    results.append((name, y_no_os, y_os))
    print(f"  Processed: {name}")

# ============================================================
# 5. SPECTROGRAM PLOTTING
# ============================================================

nperseg = 2048
noverlap = nperseg * 3 // 4
nfft = 4096

fig, axes = plt.subplots(
    len(results), 3,
    figsize=(16, 4.0 * len(results)),
    constrained_layout=True
)

fig.suptitle(
    "Fig. 2: Spectrogram Analysis: Aliasing Reduction via 4× Oversampling "
    "for Saturator Models\n"
    "Panel A: No Oversampling | Panel B: 4× Oversampling + Causal "
    "12th-order Butterworth Anti-Aliasing Filter @ 19.845 kHz | "
    "Panel C: Difference (A–B)\n"
    "Input: linear chirp 1→10 kHz, Drive = 10×, FS = 44.1 kHz",
    fontsize=12,
    fontweight="bold"
)

vmin = -100
vmax = -10

for idx, (name, y_no_os, y_os) in enumerate(results):
    # Panel A spectrogram
    f_a, t_a, Sxx_a = signal.spectrogram(
        y_no_os, FS,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        window="hann",
        scaling="spectrum"
    )
    Sxx_a_db = 10 * np.log10(Sxx_a + 1e-12)

    # Panel B spectrogram
    f_b, t_b, Sxx_b = signal.spectrogram(
        y_os, FS,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        window="hann",
        scaling="spectrum"
    )
    Sxx_b_db = 10 * np.log10(Sxx_b + 1e-12)

    # Panel C: difference A - B
    # Positive values represent spectral energy removed by oversampling.
    S_diff_db = Sxx_a_db - Sxx_b_db

    # Highlight only meaningful removed energy
    S_diff_plot = np.where(S_diff_db > 3.0, S_diff_db, np.nan)

    # --- Panel A ---
    ax_a = axes[idx, 0]
    im_a = ax_a.pcolormesh(
        t_a, f_a / 1000, Sxx_a_db,
        shading="auto",
        cmap="inferno",
        vmin=vmin,
        vmax=vmax
    )
    ax_a.set_ylim([0, FS / 2 / 1000])
    ax_a.set_ylabel("Frequency (kHz)", fontsize=10)
    ax_a.set_xlabel("Time (s)", fontsize=10)
    ax_a.set_title(f"{name} — A: No Oversampling", fontsize=10, fontweight="bold")
    ax_a.axhline(
        FS / 2 / 1000,
        color="white",
        linestyle="--",
        linewidth=1.0,
        alpha=0.8
    )

    # --- Panel B ---
    ax_b = axes[idx, 1]
    im_b = ax_b.pcolormesh(
        t_b, f_b / 1000, Sxx_b_db,
        shading="auto",
        cmap="inferno",
        vmin=vmin,
        vmax=vmax
    )
    ax_b.set_ylim([0, FS / 2 / 1000])
    ax_b.set_ylabel("Frequency (kHz)", fontsize=10)
    ax_b.set_xlabel("Time (s)", fontsize=10)
    ax_b.set_title(
        f"{name} — B: 4× OS + Causal 12th-order\nButterworth AA Filter @ 19.845 kHz",
        fontsize=10,
        fontweight="bold"
    )
    ax_b.axhline(
        FS / 2 / 1000,
        color="white",
        linestyle="--",
        linewidth=1.0,
        alpha=0.8
    )

    # --- Panel C ---
    ax_c = axes[idx, 2]
    im_c = ax_c.pcolormesh(
        t_b, f_b / 1000, S_diff_plot,
        shading="auto",
        cmap="Greens",
        norm=TwoSlopeNorm(vmin=0, vcenter=10, vmax=40)
    )
    ax_c.set_ylim([0, FS / 2 / 1000])
    ax_c.set_ylabel("Frequency (kHz)", fontsize=10)
    ax_c.set_xlabel("Time (s)", fontsize=10)
    ax_c.set_title(
        f"{name} — C: Difference (A–B)\nGreen = removed aliasing energy",
        fontsize=10,
        fontweight="bold"
    )

# Shared colorbars
cbar_a = fig.colorbar(
    im_a, ax=axes[:, 0],
    label="Power (dB)",
    location="right",
    pad=0.02
)

cbar_c = fig.colorbar(
    im_c, ax=axes[:, 2],
    label="Removed energy (dB)",
    location="right",
    pad=0.02
)

plt.savefig(
    "figure2_saturator_aliasing.png",
    dpi=300,
    bbox_inches="tight"
)
plt.savefig(
    "figure2_saturator_aliasing.pdf",
    bbox_inches="tight"
)
plt.show()

print("\nSaved: figure2_saturator_aliasing.png")
print("Saved: figure2_saturator_aliasing.pdf")

# ============================================================
# 6. QUANTITATIVE METRIC
# ============================================================

def compute_alias_energy(signal_data, fs=FS):
    """Compute energy in the aliasing band (15-22.05 kHz)."""
    if np.max(np.abs(signal_data)) < 0.01:
        return 0.0

    freqs = np.fft.rfftfreq(len(signal_data), d=1 / fs)
    spectrum = np.abs(np.fft.rfft(signal_data))

    # Aliasing band: above 15 kHz, below Nyquist
    mask_alias = (freqs >= 15000) & (freqs <= fs / 2)

    # Signal band: 100 Hz - 15 kHz
    mask_signal = (freqs >= 100) & (freqs <= 15000)

    energy_alias = np.sum(spectrum[mask_alias]**2)
    energy_signal = np.sum(spectrum[mask_signal]**2)

    if energy_signal < 1e-12:
        return 0.0

    return (energy_alias / energy_signal) * 100

print("\n" + "=" * 70)
print("QUANTITATIVE ANTI-ALIASING METRIC")
print("(Lower percentage = less aliasing = better)")
print("=" * 70)

for name, y_no_os, y_os in results:
    alias_no_os = compute_alias_energy(y_no_os, FS)
    alias_os = compute_alias_energy(y_os, FS)

    if alias_no_os > 0:
        improvement = (alias_no_os - alias_os) / alias_no_os * 100
    else:
        improvement = 0.0

    print(f"\n{name}:")
    print(f"  Without 4x OS: {alias_no_os:.2f}% aliasing energy")
    print(f"  With 4x OS:    {alias_os:.2f}% aliasing energy")
    print(f"  Reduction:     {improvement:.1f}%")