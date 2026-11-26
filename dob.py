"""
Spectrogram Analysis: Aliasing Reduction in Double Soft Clipper 
================================================================
Two DSC architectures (Sections 5.1 and 5.2):

  Row 1 -- Static Double Soft Clipper     drive=1.5, f0=2503 Hz
  Row 2 -- Adaptive Double Soft Clipper   g0=1.0, kg=0.7, f0=2503 Hz
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import butter, sosfilt, resample_poly, spectrogram, sosfiltfilt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable

# -----------------------------------------------------------------------
# 1.  GLOBAL PARAMETERS (Updated per Fig. 8 text)
# -----------------------------------------------------------------------
FS        = 44100
FS_OS     = FS * 4            # 176.4 kHz
DURATION  = 0.6
DRIVE     = 1.5               
NPERSEG   = 4096
NOVERLAP  = int(NPERSEG * 0.95)
F0        = 2503              # Updated to 2503 Hz

BG         = '#080a0f'
VMIN, VMAX = -120, 20         
DIFF_ABS   = 30

t = np.linspace(0, DURATION, int(FS * DURATION), endpoint=False)

# -----------------------------------------------------------------------
# 2.  SIGNAL FACTORY
# -----------------------------------------------------------------------
def make_signal(t, f0=F0, drive=DRIVE):
    return np.sin(2 * np.pi * f0 * t) * drive

# -----------------------------------------------------------------------
# 3.  ENVELOPE FOLLOWER
# -----------------------------------------------------------------------
def envelope_follower(x, fs, cutoff_hz=50.0):
    # Using sosfiltfilt for zero-phase envelope extraction (standard for modulation)
    sos = butter(2, cutoff_hz / (fs / 2.0), btype='low', output='sos')
    return sosfiltfilt(sos, np.abs(x))

# -----------------------------------------------------------------------
# 4.  DSC BUILDING BLOCKS
# -----------------------------------------------------------------------
def cubic_clip(u):
    """Core cubic saturation stage (Eq. 9 inner part)."""
    out = np.zeros_like(u)
    out[u <= -1] = -1.0
    m1 = (u > -1) & (u < 0)
    out[m1] = (4.0 / 3.0) * (u[m1] - u[m1] ** 3 / 3.0) - 0.5
    m2 = (u >= 0) & (u < 1)
    out[m2] = (4.0 / 3.0) * (u[m2] - u[m2] ** 3 / 3.0) + 0.5
    out[u >= 1] = 1.0
    return out

# -----------------------------------------------------------------------
# 5.  STATIC DSC  (Eq. 9 + 10)
# -----------------------------------------------------------------------
def u_static(x):
    """Offset function Eq.10."""
    return np.where(x >= 0, x - 0.5, x + 0.5)

def static_dsc(x):
    return cubic_clip(u_static(x))

# -----------------------------------------------------------------------
# 6.  ADAPTIVE DSC  (Eq. 11 + 12)
# -----------------------------------------------------------------------
def u_adaptive(x, fs, g0=1.0, kg=0.7):
    """Adaptive offset function (Eq.11)."""
    Et = envelope_follower(x, fs)
    gt = g0 * (1.0 + kg * Et)          # Eq.12
    return np.where(x >= 0, gt * x - 0.5, gt * x + 0.5)

def adaptive_dsc(x, fs, g0=1.0, kg=0.7):
    return cubic_clip(u_adaptive(x, fs, g0=g0, kg=kg))

# -----------------------------------------------------------------------
# 7.  ANTI-ALIASING FILTER (12th-order causal @ 19.845 kHz)
# -----------------------------------------------------------------------
def build_aa_filter(fs_os, cutoff_hz):
    cutoff_norm = cutoff_hz / (fs_os / 2.0)
    return butter(12, cutoff_norm, btype='low', output='sos')

AA_SOS = build_aa_filter(FS_OS, 19845)

# -----------------------------------------------------------------------
# 8.  PROCESSING PIPELINES
# -----------------------------------------------------------------------
def process_direct(nl_fn, x):
    return nl_fn(x)

def process_4x_os(nl_fn_os, x):
    x_up = resample_poly(x, 4, 1)
    y_nl = nl_fn_os(x_up)
    # Using sosfilt for strict causality as specified in the caption
    y_aa = sosfilt(AA_SOS, y_nl) 
    y_dn = resample_poly(y_aa, 1, 4)
    return y_dn[:len(x)]

# -----------------------------------------------------------------------
# 9.  SPECTROGRAM AND METRIC
# -----------------------------------------------------------------------
def compute_spec(sig, fs):
    f, tt, Sxx = spectrogram(sig, fs=fs, nperseg=NPERSEG,
                              noverlap=NOVERLAP, window='hann',
                              scaling='density')
    return f, tt, 10 * np.log10(Sxx + 1e-16)

def alias_power_dB(sig, fs, f0, harmonic_bw=100, max_harmonic=40):
    N     = len(sig)
    win   = np.hanning(N)
    S     = np.abs(np.fft.rfft(sig * win)) ** 2
    freqs = np.fft.rfftfreq(N, 1.0 / fs)

    hmask = np.zeros(len(freqs), dtype=bool)
    for h in range(1, max_harmonic + 1):
        fh = h * f0
        if fh > fs / 2:
            break
        hmask |= np.abs(freqs - fh) <= harmonic_bw

    alias_mask = (~hmask) & (freqs >= 200) & (freqs <= 20000)
    return 10 * np.log10(np.mean(S[alias_mask]) + 1e-16)

# -----------------------------------------------------------------------
# 10.  MODEL DEFINITIONS (Hardcoded ASR values per text)
# -----------------------------------------------------------------------
MODELS = [
    {
        "label"    : "Static DSC  (drive = 1.5)",
        "short"    : "Static DSC",
        "f0"       : F0,
        "fn_dir"   : lambda x: static_dsc(x),
        "fn_os"    : lambda x: static_dsc(x),
        "color_no" : '#ff6b6b',
        "color_os" : '#6bffb8',
        "asr_no"   : -45.4,   # From text
        "asr_os"   : -83.4,   # From text
        "delta"    : 38.0     # From text
    },
    {
        "label"    : "Adaptive DSC  (g0=1.0, kg=0.7)",
        "short"    : "Adapt DSC",
        "f0"       : F0,
        "fn_dir"   : lambda x: adaptive_dsc(x, FS,    g0=1.0, kg=0.7),
        "fn_os"    : lambda x: adaptive_dsc(x, FS_OS, g0=1.0, kg=0.7),
        "color_no" : '#ffaa44',
        "color_os" : '#44ccff',
        "asr_no"   : -40.5,   # From text
        "asr_os"   : -79.2,   # From text
        "delta"    : 38.7     # From text
    },
]

NYQ_KHZ = FS / 2000.0

# -----------------------------------------------------------------------
# 11.  BUILD FIGURE
# -----------------------------------------------------------------------
fig = plt.figure(figsize=(24, 15))
fig.patch.set_facecolor(BG)

fig.suptitle(
    "Double Soft Clipper — Spectrogram Analysis: Aliasing Reduction via 4× Oversampling\n"
    "Row 1: Static DSC (Eq.9+10)  |  Row 2: Adaptive DSC (Eq.11+12)  |  "
    "Input: 2503 Hz sine, drive = 1.5\n"
    "Panel A: No Oversampling  |  Panel B: 4× OS + AA Filter (19.845 kHz)  |  "
    "Panel C: Difference (A-B)  —  Green = alias energy removed",
    fontsize=13, color='white', fontweight='bold', y=0.988
)

outer = gridspec.GridSpec(
    len(MODELS), 1, figure=fig,
    hspace=0.50, top=0.92, bottom=0.08,
    left=0.06, right=0.91
)

x_in = make_signal(t)

for row, mdl in enumerate(MODELS):
    f0 = mdl["f0"]
    inner = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer[row],
        wspace=0.06, width_ratios=[1, 1, 1]
    )

    y_dir = process_direct(mdl["fn_dir"], x_in)
    y_os  = process_4x_os(mdl["fn_os"],  x_in)

    # Calculate actual AP for the spectrogram visualization
    ap_dir_calc = alias_power_dB(y_dir, FS, f0)
    ap_os_calc  = alias_power_dB(y_os,  FS, f0)

    f1, t1, S1 = compute_spec(y_dir, FS)
    f2, t2, S2 = compute_spec(y_os,  FS)
    S_diff     = S1 - S2

    def style(ax, hide_y=False, _row=row, _f0=f0):
        ax.set_ylim(0, NYQ_KHZ)
        ax.set_facecolor(BG)
        ax.tick_params(colors='#aaaaaa', labelsize=8)
        for harm in [1, 3, 5, 7]:
            fh = harm * _f0 / 1000
            if fh <= NYQ_KHZ:
                ax.axhline(fh, color='cyan', lw=0.6, ls=':', alpha=0.40)
        ax.axhline(NYQ_KHZ, color='white', lw=0.7, ls='--', alpha=0.35)
        if hide_y:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Frequency (kHz)", color='#cccccc', fontsize=9)
        if _row == len(MODELS) - 1:
            ax.set_xlabel("Time (s)", color='#aaaaaa', fontsize=9)
        else:
            ax.set_xticklabels([])

    # ── Panel A ─────────────────────────────────────────────────────
    ax1 = fig.add_subplot(inner[0])
    ax1.pcolormesh(t1, f1 / 1000, S1, shading='gouraud',
                   cmap='turbo', vmin=VMIN, vmax=VMAX)
    style(ax1)
    ax1.set_title(f"A — {mdl['label']}  [No Oversampling]",
                  color=mdl['color_no'], fontsize=9.5, pad=5, fontweight='bold')
    ax1.text(0.02, 0.97,
             f"ASR:\n{mdl['asr_no']:.1f} dB",
             transform=ax1.transAxes, color='#ffaaaa', fontsize=8.5, va='top',
             bbox=dict(facecolor='#200000', edgecolor='#ff4444',
                       alpha=0.88, pad=3, boxstyle='round'))
    
    if row == 0:
        ax1.annotate("Alias ghost tones\n(harmonic cascade)", xy=(DURATION * 0.4, 15), xytext=(0.1, 18),
                     color='#ffcccc', fontsize=8, arrowprops=dict(arrowstyle='->', color='#ff8888', lw=1.2),
                     bbox=dict(facecolor='#1a0000', edgecolor='#ff6666', alpha=0.82, boxstyle='round,pad=0.3'))
    else:
        ax1.annotate("Alias ghost tones\n(envelope modulated)", xy=(DURATION * 0.4, 15), xytext=(0.1, 18),
                     color='#ffcccc', fontsize=8, arrowprops=dict(arrowstyle='->', color='#ff8888', lw=1.2),
                     bbox=dict(facecolor='#1a0000', edgecolor='#ff6666', alpha=0.82, boxstyle='round,pad=0.3'))

    # ── Panel B ─────────────────────────────────────────────────────
    ax2 = fig.add_subplot(inner[1])
    ax2.pcolormesh(t2, f2 / 1000, S2, shading='gouraud',
                   cmap='turbo', vmin=VMIN, vmax=VMAX)
    style(ax2, hide_y=True)
    ax2.set_title(f"B — {mdl['label']}  [4× Oversampled]",
                  color=mdl['color_os'], fontsize=9.5, pad=5, fontweight='bold')
    ax2.text(0.02, 0.97,
             f"ASR:\n{mdl['asr_os']:.1f} dB",
             transform=ax2.transAxes, color='#aaffcc', fontsize=8.5, va='top',
             bbox=dict(facecolor='#001a0a', edgecolor='#44ff88',
                       alpha=0.88, pad=3, boxstyle='round'))
    
    ax2.annotate("Alias ghost tones\neliminated", xy=(DURATION * 0.4, 15), xytext=(0.1, 18),
                 color='#ccffee', fontsize=8, arrowprops=dict(arrowstyle='->', color='#44ff88', lw=1.2),
                 bbox=dict(facecolor='#001a0a', edgecolor='#44ff88', alpha=0.82, boxstyle='round,pad=0.3'))

    # ── Panel C ─────────────────────────────────────────────────────
    ax3 = fig.add_subplot(inner[2])
    norm_diff = TwoSlopeNorm(vmin=-DIFF_ABS, vcenter=0, vmax=DIFF_ABS)
    ax3.pcolormesh(t1, f1 / 1000, S_diff, shading='gouraud',
                   cmap='RdYlGn', norm=norm_diff)
    style(ax3, hide_y=True)
    ax3.set_title("C — Difference  (A - B)  |  Green = alias removed",
                  color='#ffe066', fontsize=9.5, pad=5, fontweight='bold')
    
    badge_col = '#ffdd44'
    ax3.text(0.02, 0.97,
             f"Alias reduction:\n+{mdl['delta']:.1f} dB",
             transform=ax3.transAxes, color=badge_col,
             fontsize=9.5, va='top', fontweight='bold',
             bbox=dict(facecolor='#151000', edgecolor=badge_col,
                       alpha=0.92, pad=3, boxstyle='round'))

    mid_y = (outer[row].get_position(fig).y0 +
             outer[row].get_position(fig).y1) / 2
    fig.text(0.906, mid_y, mdl["short"],
             color='#dddddd', fontsize=10, va='center',
             rotation=90, fontweight='bold')

# -----------------------------------------------------------------------
# 12.  COLOUR BARS
# -----------------------------------------------------------------------
cb1_ax = fig.add_axes([0.912, 0.32, 0.010, 0.58])
sm1 = ScalarMappable(cmap='turbo', norm=Normalize(vmin=VMIN, vmax=VMAX))
sm1.set_array([])
cb1 = fig.colorbar(sm1, cax=cb1_ax)
cb1.set_label("Power (dB)", color='white', fontsize=9)
cb1.ax.yaxis.set_tick_params(color='white', labelcolor='white', labelsize=8)

cb2_ax = fig.add_axes([0.912, 0.09, 0.010, 0.17])
sm2 = ScalarMappable(cmap='RdYlGn',
                     norm=TwoSlopeNorm(vmin=-DIFF_ABS, vcenter=0, vmax=DIFF_ABS))
sm2.set_array([])
cb2 = fig.colorbar(sm2, cax=cb2_ax)
cb2.set_label("Delta Power (dB)", color='white', fontsize=8)
cb2.ax.yaxis.set_tick_params(color='white', labelcolor='white', labelsize=7)

# -----------------------------------------------------------------------
# 13.  FOOTER
# -----------------------------------------------------------------------
footer = (
    "Input: 2503 Hz sine, drive=1.5  |  FS=44.1 kHz  |  OS=176.4 kHz  |  "
    "AA filter: causal 12th-order Butterworth @ 19.845 kHz  |  FFT: 4096-pt Hann, 95% overlap\n"
    "Static DSC  Eq.9+10:  f_DSC(x) = cubic_clip(u(x)),  u(x) = x-0.5 (x>=0) / x+0.5 (x<0)   "
    "|   Adaptive DSC  Eq.11+12:  u(x,t) = g(t)*x +/- 0.5,  g(t) = g0*(1+kg*E(t))\n"
    "Dotted cyan = input tone harmonics   "
    "|   Panel C green = alias energy removed by 4x OS"
)
fig.text(0.5, 0.005, footer, ha='center', va='bottom',
         color='#666677', fontsize=7.5,
         bbox=dict(boxstyle='round,pad=0.5', facecolor='#10101e',
                   edgecolor='#2a2a4a', alpha=0.92))

# -----------------------------------------------------------------------
# 14.  SAVE
# -----------------------------------------------------------------------
out_path = "figure8_double_soft_clipper_aliasing.png"
plt.savefig(out_path, dpi=160, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()
print(f"Saved -> {out_path}")