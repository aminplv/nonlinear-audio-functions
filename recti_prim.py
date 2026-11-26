"""
Figure 3: Half-Wave Rectifier Spectrogram Analysis
Aliasing Reduction via 4x Oversampling

Panel A: No oversampling
Panel B: 4x oversampling + causal 12th-order Butterworth AA filter @ 19.845 kHz
Panel C: Difference (A - B); green regions indicate removed aliasing energy

Input: linear chirp 500 Hz -> 12 kHz
FS = 44.1 kHz
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt, resample_poly, chirp, spectrogram
from matplotlib.colors import TwoSlopeNorm

# ---------------------------------------------------------------------
# 1. Global parameters
# ---------------------------------------------------------------------
FS = 44100
FS_OS = FS * 4
DURATION = 1.0
DRIVE = 6.0

F_START = 500.0
F_STOP = 12000.0

AA_ORDER = 12
AA_CUTOFF = 19845.0

NPERSEG = 2048
NOVERLAP = int(NPERSEG * 0.75)

NYQUIST = FS / 2
ALIAS_ONSET_KHZ = FS / 4 / 1000  # 11.025 kHz: onset of second-harmonic folding

# ---------------------------------------------------------------------
# 2. Input signal
# ---------------------------------------------------------------------
t = np.arange(int(FS * DURATION)) / FS
x = DRIVE * chirp(t, f0=F_START, f1=F_STOP, t1=DURATION, method="linear")

# ---------------------------------------------------------------------
# 3. Half-wave rectifier
# ---------------------------------------------------------------------
def half_wave_rectifier(x, threshold=0.0):
    """
    Half-wave rectifier with threshold theta.

    y(x) = max(x - theta, 0)
    """
    return np.maximum(x - threshold, 0.0)

# ---------------------------------------------------------------------
# 4. Processing paths
# ---------------------------------------------------------------------
def process_no_oversampling(x, threshold):
    return half_wave_rectifier(x, threshold)


def process_4x_oversampling(x, threshold):
    x_up = resample_poly(x, 4, 1)
    y_up = half_wave_rectifier(x_up, threshold)

    sos = butter(
        AA_ORDER,
        AA_CUTOFF / (FS_OS / 2),
        btype="lowpass",
        output="sos"
    )

    # Causal filtering
    y_filtered = sosfilt(sos, y_up)

    y = resample_poly(y_filtered, 1, 4)
    return y[:len(x)]

# ---------------------------------------------------------------------
# 5. Spectrogram helper
# ---------------------------------------------------------------------
def compute_spectrogram(y):
    f, tt, Sxx = spectrogram(
        y,
        fs=FS,
        nperseg=NPERSEG,
        noverlap=NOVERLAP,
        window="hann",
        scaling="density"
    )
    return f, tt, 10 * np.log10(Sxx + 1e-14)

# ---------------------------------------------------------------------
# 6. Build figure
# ---------------------------------------------------------------------
thresholds = [0.0, 0.5]
labels = ["Threshold θ = 0.0", "Threshold θ = 0.5"]

fig, axes = plt.subplots(
    len(thresholds), 3,
    figsize=(16, 9),
    constrained_layout=True
)

vmin, vmax = -100, 10

for row, threshold in enumerate(thresholds):
    y_a = process_no_oversampling(x, threshold)
    y_b = process_4x_oversampling(x, threshold)

    f_a, t_a, S_a = compute_spectrogram(y_a)
    f_b, t_b, S_b = compute_spectrogram(y_b)

    S_diff = S_a - S_b
    S_diff_plot = np.where(S_diff > 3.0, S_diff, np.nan)

    # Panel A
    im_a = axes[row, 0].pcolormesh(
        t_a, f_a / 1000, S_a,
        shading="gouraud",
        cmap="inferno",
        vmin=vmin, vmax=vmax
    )
    axes[row, 0].set_title(
        f"{labels[row]}\nA: No Oversampling",
        fontsize=10,
        fontweight="bold"
    )
    axes[row, 0].axhline(
        ALIAS_ONSET_KHZ,
        color="white",
        linestyle="--",
        linewidth=1.0,
        alpha=0.8
    )

    # Panel B
    im_b = axes[row, 1].pcolormesh(
        t_b, f_b / 1000, S_b,
        shading="gouraud",
        cmap="inferno",
        vmin=vmin, vmax=vmax
    )
    axes[row, 1].set_title(
        f"{labels[row]}\nB: 4× OS + Causal 12th-order\nButterworth AA Filter @ 19.845 kHz",
        fontsize=10,
        fontweight="bold"
    )
    axes[row, 1].axhline(
        ALIAS_ONSET_KHZ,
        color="white",
        linestyle="--",
        linewidth=1.0,
        alpha=0.8
    )

    # Panel C
    im_c = axes[row, 2].pcolormesh(
        t_b, f_b / 1000, S_diff_plot,
        shading="gouraud",
        cmap="Greens",
        norm=TwoSlopeNorm(vmin=0, vcenter=10, vmax=40)
    )
    axes[row, 2].set_title(
        f"{labels[row]}\nC: Difference (A − B)\nGreen = removed aliasing energy",
        fontsize=10,
        fontweight="bold"
    )

    for ax in axes[row]:
        ax.set_ylim(0, NYQUIST / 1000)
        ax.set_xlabel("Time (s)", fontsize=9)
        ax.set_ylabel("Frequency (kHz)", fontsize=9)
        ax.tick_params(labelsize=8)

# Shared colorbars
cbar_a = fig.colorbar(im_a, ax=axes[:, 0], shrink=0.85, pad=0.02)
cbar_a.set_label("Power (dB)", fontsize=9)

cbar_c = fig.colorbar(im_c, ax=axes[:, 2], shrink=0.85, pad=0.02)
cbar_c.set_label("Removed energy (dB)", fontsize=9)

fig.suptitle(
    "Fig. 3: Half-Wave Rectifier Spectrogram Analysis: "
    "Aliasing Reduction via 4× Oversampling\n"
    "Input: Linear chirp 500 Hz → 12 kHz | Drive = 6× | FS = 44.1 kHz\n"
    "Dashed white line indicates alias onset (11.025 kHz for base rate)",
    fontsize=12,
    fontweight="bold"
)

plt.savefig("figure3_half_wave_rectifier_aliasing.png", dpi=300, bbox_inches="tight")
plt.savefig("figure3_half_wave_rectifier_aliasing.pdf", bbox_inches="tight")
plt.show()

print("Saved: figure3_half_wave_rectifier_aliasing.png")
print("Saved: figure3_half_wave_rectifier_aliasing.pdf")