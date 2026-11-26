"""
Figure 5: Diode Rectifier Spectrogram Analysis
Aliasing Reduction via 4x Oversampling

Baseline Diode: alpha = 1.93, beta = 0.2, theta = 0
Optimized Diode: alpha = 1.5, beta = 0.3, theta = 0

Panel A: No oversampling
Panel B: 4x oversampling + causal 12th-order Butterworth AA filter @ 19.845 kHz
Panel C: Difference (A - B); green regions indicate removed aliasing energy

ASR values are reported in Table 5.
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
DURATION = 0.6
DRIVE = 6.0

F_START = 300.0
F_STOP = 11000.0

AA_ORDER = 12
AA_CUTOFF = 19845.0

NPERSEG = 2048
NOVERLAP = int(NPERSEG * 0.75)

NYQUIST_KHZ = FS / 2000  # 22.05 kHz

# ---------------------------------------------------------------------
# 2. Input signal
# ---------------------------------------------------------------------
t = np.arange(int(FS * DURATION)) / FS
x = DRIVE * chirp(
    t,
    f0=F_START,
    f1=F_STOP,
    t1=DURATION,
    method="linear"
)

# ---------------------------------------------------------------------
# 3. Diode rectifier model
# ---------------------------------------------------------------------
def diode_rectifier(x, alpha, beta, theta=0.0):
    """
    f(x) = beta * (exp(alpha * (x - theta)) - 1) * u(x - theta)
    """
    shifted = x - theta
    active = (shifted >= 0).astype(float)
    exp_arg = np.clip(alpha * shifted, -50, 50)
    return beta * (np.exp(exp_arg) - 1.0) * active

# ---------------------------------------------------------------------
# 4. Anti-aliasing filter and processing paths
# ---------------------------------------------------------------------
AA_SOS = butter(
    AA_ORDER,
    AA_CUTOFF / (FS_OS / 2),
    btype="lowpass",
    output="sos"
)

def process_no_oversampling(nl_fn, x):
    return nl_fn(x)

def process_4x_oversampling(nl_fn, x):
    x_up = resample_poly(x, 4, 1)
    y_up = nl_fn(x_up)

    # Causal anti-aliasing filtering
    y_filtered = sosfilt(AA_SOS, y_up)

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
# 6. Diode configurations
# ---------------------------------------------------------------------
MODELS = [
    {
        "label": "Baseline Diode\n(α = 1.93, β = 0.2)",
        "fn": lambda x: diode_rectifier(x, alpha=1.93, beta=0.2, theta=0.0)
    },
    {
        "label": "Optimized Diode\n(α = 1.5, β = 0.3)",
        "fn": lambda x: diode_rectifier(x, alpha=1.5, beta=0.3, theta=0.0)
    }
]

# ---------------------------------------------------------------------
# 7. Build figure
# ---------------------------------------------------------------------
fig, axes = plt.subplots(
    len(MODELS), 3,
    figsize=(15, 8),
    constrained_layout=True
)

vmin, vmax = -100, 10

for row, model in enumerate(MODELS):
    y_a = process_no_oversampling(model["fn"], x)
    y_b = process_4x_oversampling(model["fn"], x)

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
        f"{model['label']}\nA: No Oversampling — Aliasing Foldback",
        fontsize=10,
        fontweight="bold"
    )

    # Panel B
    im_b = axes[row, 1].pcolormesh(
        t_b, f_b / 1000, S_b,
        shading="gouraud",
        cmap="inferno",
        vmin=vmin, vmax=vmax
    )
    axes[row, 1].set_title(
        f"{model['label']}\nB: 4× Oversampled — Harmonic Structure Restored",
        fontsize=10,
        fontweight="bold"
    )

    # Panel C
    im_c = axes[row, 2].pcolormesh(
        t_b, f_b / 1000, S_diff_plot,
        shading="gouraud",
        cmap="Greens",
        norm=TwoSlopeNorm(vmin=0, vcenter=10, vmax=40)
    )
    axes[row, 2].set_title(
        f"{model['label']}\nC: Difference (A − B)\nGreen = Removed Aliasing Energy",
        fontsize=10,
        fontweight="bold"
    )

    for ax in axes[row]:
        ax.set_ylim(0, NYQUIST_KHZ)
        ax.set_xlabel("Time (s)", fontsize=9)
        ax.set_ylabel("Frequency (kHz)", fontsize=9)
        ax.tick_params(labelsize=8)

# Shared colorbars
cbar_a = fig.colorbar(im_a, ax=axes[:, 0], shrink=0.85, pad=0.02)
cbar_a.set_label("Power (dB)", fontsize=9)

cbar_c = fig.colorbar(im_c, ax=axes[:, 2], shrink=0.85, pad=0.02)
cbar_c.set_label("Removed energy (dB)", fontsize=9)

fig.suptitle(
    "Fig. 5: Diode Rectifier Spectrogram Analysis: "
    "Aliasing Reduction via 4× Oversampling\n"
    "Top row: Baseline Diode (α = 1.93, β = 0.2) | "
    "Bottom row: Optimized Diode (α = 1.5, β = 0.3)\n"
    "ASR values are given in Table 5.",
    fontsize=12,
    fontweight="bold"
)

plt.savefig("figure5_diode_rectifier_aliasing.png", dpi=300, bbox_inches="tight")
plt.savefig("figure5_diode_rectifier_aliasing.pdf", bbox_inches="tight")
plt.show()

print("Saved: figure5_diode_rectifier_aliasing.png")
print("Saved: figure5_diode_rectifier_aliasing.pdf")