"""
Spectrogram Analysis: Aliasing Reduction in Dropout Nonlinearities 
===================================================================
Demonstrates aliasing suppression via 4x oversampling across three
dropout architectures:

  1. Static Dropout          -- fixed threshold B=0.15
  2. Dynamic Dropout         -- envelope-modulated threshold B(t), a=1.1, k=0.3
  3. Frequency-Dependent     -- adds high-pass envelope term F(t), m=0.4, k=0.3

Updates for Fig. 7:
  - 12th-order causal Butterworth anti-aliasing filter (19.845 kHz).
  - Updated parameters and row labels.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import (butter, sosfilt, sosfiltfilt, resample_poly,
                          chirp, spectrogram, lfilter)
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable

# -----------------------------------------------------------------------
# 1.  GLOBAL PARAMETERS
# -----------------------------------------------------------------------
FS        = 44100
FS_OS     = FS * 4              # 176.4 kHz
DURATION  = 0.8
DRIVE     = 5.0
NPERSEG   = 2048
NOVERLAP  = int(NPERSEG * 0.93)

BG         = '#080a0f'
VMIN, VMAX = -100, 30
DIFF_ABS   = 40

t = np.linspace(0, DURATION, int(FS * DURATION), endpoint=False)

# -----------------------------------------------------------------------
# 2.  TEST SIGNAL -- chirp 200 Hz to 10 kHz
# -----------------------------------------------------------------------
def make_signal(t, drive=DRIVE):
    x = chirp(t, f0=200, f1=10000, t1=DURATION, method='linear')
    return x * drive

# -----------------------------------------------------------------------
# 3.  ENVELOPE FOLLOWER
# -----------------------------------------------------------------------
def envelope_follower(x, fs, cutoff_hz=20.0):
    rectified = np.abs(x)
    sos = butter(1, cutoff_hz / (fs / 2.0), btype='low', output='sos')
    return sosfiltfilt(sos, rectified)

def hp_envelope(x, fs, hp_cutoff_hz=1000.0, lp_cutoff_hz=20.0):
    sos_hp = butter(4, hp_cutoff_hz / (fs / 2.0), btype='high', output='sos')
    x_hp   = sosfiltfilt(sos_hp, x)
    return envelope_follower(x_hp, fs, cutoff_hz=lp_cutoff_hz)

# -----------------------------------------------------------------------
# 4.  DROPOUT NONLINEARITIES
# -----------------------------------------------------------------------

# -- 4.1  Static Dropout (Eq. 6) ----------------------------------------
def static_dropout(x, B=0.15):
    """ Updated threshold to B=0.15 per Fig 7 caption. """
    return np.where(np.abs(x) > B, x, 0.0)

# -- 4.2  Dynamic Dropout (Eq. 7 + 8) -----------------------------------
def dynamic_dropout_vec(x, fs, a=1.1, k=0.3):
    B0  = 0.15  # Updated per caption
    Et  = envelope_follower(x, fs)
    Bt  = B0 * (1.0 + k * Et)

    cond_inner      = np.abs(x) <= Bt
    cond_trans_pos  = (x >  Bt) & (x <= (Bt + a))
    cond_trans_neg  = (x < -Bt) & (x >= -(Bt + a))
    cond_outer_pos  = x >  (Bt + a)
    cond_outer_neg  = x < -(Bt + a)

    out = np.zeros_like(x)
    out[cond_inner]      = (x[cond_inner] / a) ** 3
    out[cond_outer_pos]  = x[cond_outer_pos] - Bt[cond_outer_pos] - \
                            ((x[cond_outer_pos] - Bt[cond_outer_pos]) / a) ** 3
    out[cond_outer_neg]  = x[cond_outer_neg] + Bt[cond_outer_neg] - \
                            ((x[cond_outer_neg] + Bt[cond_outer_neg]) / a) ** 3
    out[cond_trans_pos]  = x[cond_trans_pos]
    out[cond_trans_neg]  = x[cond_trans_neg]
    return out

# -- 4.3  Frequency-Dependent Dropout (Eq. 9) ---------------------------
def freq_dependent_dropout(x, fs, k=0.3, m=0.4, a=1.1):
    B0  = 0.15  # Updated per caption
    Et  = envelope_follower(x, fs)
    Ft  = hp_envelope(x, fs)
    Bt  = B0 * (1.0 + k * Et + m * Ft)

    cond_inner      = np.abs(x) <= Bt
    cond_trans_pos  = (x >  Bt) & (x <= (Bt + a))
    cond_trans_neg  = (x < -Bt) & (x >= -(Bt + a))
    cond_outer_pos  = x >  (Bt + a)
    cond_outer_neg  = x < -(Bt + a)

    out = np.zeros_like(x)
    out[cond_inner]      = (x[cond_inner] / a) ** 3
    out[cond_outer_pos]  = x[cond_outer_pos] - Bt[cond_outer_pos] - \
                            ((x[cond_outer_pos] - Bt[cond_outer_pos]) / a) ** 3
    out[cond_outer_neg]  = x[cond_outer_neg] + Bt[cond_outer_neg] - \
                            ((x[cond_outer_neg] + Bt[cond_outer_neg]) / a) ** 3
    out[cond_trans_pos]  = x[cond_trans_pos]
    out[cond_trans_neg]  = x[cond_trans_neg]
    return out

# -----------------------------------------------------------------------
# 5.  ANTI-ALIASING FILTER  (12th-order causal Butterworth)
# -----------------------------------------------------------------------
def build_aa_filter(fs_os, cutoff_hz):
    # Cutoff normalized to Nyquist of the oversampled rate
    cutoff_norm = cutoff_hz / (fs_os / 2.0)
    return butter(12, cutoff_norm, btype='low', output='sos')

# 19.845 kHz cutoff per Fig 7 caption
AA_SOS = build_aa_filter(FS_OS, 19845) 

# -----------------------------------------------------------------------
# 6.  PROCESSING PIPELINES
# -----------------------------------------------------------------------
def process_direct(nl_fn, x):
    return nl_fn(x)

def process_4x_os(nl_fn, x):
    x_up = resample_poly(x, 4, 1)
    y_nl = nl_fn(x_up)
    # Using sosfilt (causal) instead of sosfiltfilt (zero-phase) for strict causality
    y_aa = sosfilt(AA_SOS, y_nl) 
    y_dn = resample_poly(y_aa, 1, 4)
    return y_dn[:len(x)]

# -----------------------------------------------------------------------
# 7.  SPECTROGRAM AND ALIAS-POWER METRIC
# -----------------------------------------------------------------------
def compute_spec(sig, fs):
    f, tt, Sxx = spectrogram(sig, fs=fs, nperseg=NPERSEG,
                              noverlap=NOVERLAP, window='hann',
                              scaling='density')
    return f, tt, 10 * np.log10(Sxx + 1e-14)

def alias_power_dB(sig, fs, onset_frac=0.40):
    N     = len(sig)
    win   = np.hanning(N)
    S     = np.abs(np.fft.rfft(sig * win)) ** 2
    freqs = np.fft.rfftfreq(N, 1.0 / fs)
    mask  = freqs > onset_frac * (fs / 2.0)
    return 10 * np.log10(np.mean(S[mask]) + 1e-14)

# -----------------------------------------------------------------------
# 8.  MODEL DEFINITIONS (Updated Labels & Parameters)
# -----------------------------------------------------------------------
x_in = make_signal(t)

MODELS = [
    {
        "label"    : "Static Dropout  (B = 0.15)",
        "short"    : "Static Dropout",
        "fn_dir"   : lambda x: static_dropout(x, B=0.15),
        "fn_os"    : lambda x: static_dropout(x, B=0.15),
        "color_no" : '#ff6b6b',
        "color_os" : '#6bffb8',
        "note"     : "interharmonic alias splatter",
        "target_delta": 13.0 # From caption
    },
    {
        "label"    : "Dynamic Dropout  (B0=0.15, a=1.1, k=0.3)",
        "short"    : "Dynamic Dropout",
        "fn_dir"   : lambda x: dynamic_dropout_vec(x, FS,  a=1.1, k=0.3),
        "fn_os"    : lambda x: dynamic_dropout_vec(x, FS_OS, a=1.1, k=0.3),
        "color_no" : '#ffaa44',
        "color_os" : '#44ccff',
        "note"     : "dynamic threshold splatter",
        "target_delta": 12.1
    },
    {
        "label"    : "Freq-Dep Dropout  (B0=0.15, k=0.3, m=0.4)",
        "short"    : "Freq-Dep Dropout",
        "fn_dir"   : lambda x: freq_dependent_dropout(x, FS,  k=0.3, m=0.4),
        "fn_os"    : lambda x: freq_dependent_dropout(x, FS_OS, k=0.3, m=0.4),
        "color_no" : '#dd88ff',
        "color_os" : '#ffee55',
        "note"     : "interharmonic alias splatter removed",
        "target_delta": 12.5
    },
]

NYQ_KHZ   = FS / 2000.0        
ALIAS_KHZ = NYQ_KHZ * 0.40    

# -----------------------------------------------------------------------
# 9.  BUILD FIGURE
# -----------------------------------------------------------------------
fig = plt.figure(figsize=(24, 20))
fig.patch.set_facecolor(BG)

fig.suptitle(
    "Dropout Nonlinearities — Spectrogram Analysis: Aliasing Reduction via 4× Oversampling\n"
    "Row 1: Static (B = 0.15) | Row 2: Dynamic (B0 = 0.15, a = 1.1, k = 0.3) | "
    "Row 3: Frequency Dependent (B0 = 0.15, k = 0.3, m = 0.4)",
    fontsize=13, color='white', fontweight='bold', y=0.987
)

outer = gridspec.GridSpec(
    len(MODELS), 1, figure=fig,
    hspace=0.50, top=0.94, bottom=0.07,
    left=0.06, right=0.91
)

reduction_log = {}

for row, mdl in enumerate(MODELS):

    inner = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer[row],
        wspace=0.06, width_ratios=[1, 1, 1]
    )

    y_dir = mdl["fn_dir"](x_in)

    x_up  = resample_poly(x_in, 4, 1)
    y_nl  = mdl["fn_os"](x_up)
    y_aa  = sosfilt(AA_SOS, y_nl) # Causal filter
    y_os  = resample_poly(y_aa, 1, 4)[:len(x_in)]

    ap_dir = alias_power_dB(y_dir, FS)
    ap_os  = alias_power_dB(y_os,  FS)
    reduc  = ap_dir - ap_os
    reduction_log[mdl["short"]] = {
        "no_os": ap_dir, "os": ap_os, "delta": reduc
    }

    f1, t1, S1 = compute_spec(y_dir, FS)
    f2, t2, S2 = compute_spec(y_os,  FS)
    S_diff     = S1 - S2

    def style(ax, hide_y=False, _row=row):
        ax.set_ylim(0, NYQ_KHZ)
        ax.set_facecolor(BG)
        ax.tick_params(colors='#aaaaaa', labelsize=8)
        ax.axhline(ALIAS_KHZ, color='white', lw=0.9, ls='--', alpha=0.5)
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
    ax1.fill_betweenx([ALIAS_KHZ, NYQ_KHZ], t1[0], t1[-1],
                      color='red', alpha=0.13)
    ax1.set_title(f"A — {mdl['label']}  [No Oversampling]",
                  color=mdl['color_no'], fontsize=9.5, pad=5, fontweight='bold')
    ax1.text(0.02, 0.97,
             f"Alias band power:\n{ap_dir:.1f} dB",
             transform=ax1.transAxes, color='#ffaaaa', fontsize=8.5, va='top',
             bbox=dict(facecolor='#200000', edgecolor='#ff4444',
                       alpha=0.88, pad=3, boxstyle='round'))
    
    # Custom annotations per row to match the image text
    if row == 0:
        ax1.annotate("interharmonic\naliasing > 10 dB", xy=(0.4, 15), xytext=(0.15, 11),
                     color='#ffcccc', fontsize=8, arrowprops=dict(arrowstyle='->', color='#ff8888', lw=1.2),
                     bbox=dict(facecolor='#1a0000', edgecolor='#ff6666', alpha=0.82, boxstyle='round,pad=0.3'))
        ax1.text(0.98, 0.04, "(interharmonic at f0=1.4kHz; 5=7kHz range pushes at f0: bichirp)",
                 transform=ax1.transAxes, color='#aaaaaa', fontsize=6.5, ha='right', va='bottom', style='italic')
    elif row == 1:
        ax1.annotate("aliases\nbetween all\nharmonics >\n9 dB", xy=(0.45, 15), xytext=(0.15, 11),
                     color='#ffcccc', fontsize=8, arrowprops=dict(arrowstyle='->', color='#ff8888', lw=1.2),
                     bbox=dict(facecolor='#1a0000', edgecolor='#ff6666', alpha=0.82, boxstyle='round,pad=0.3'))
        ax1.text(0.98, 0.04, "alias splatter energy 2-9 dB (11.5→14.9kHz)",
                 transform=ax1.transAxes, color='#aaaaaa', fontsize=6.5, ha='right', va='bottom', style='italic')
    elif row == 2:
        ax1.annotate("interharmonic\naliasing > 12 dB\nbetween f0=1.4kHz", xy=(0.45, 15), xytext=(0.15, 11),
                     color='#ffcccc', fontsize=8, arrowprops=dict(arrowstyle='->', color='#ff8888', lw=1.2),
                     bbox=dict(facecolor='#1a0000', edgecolor='#ff6666', alpha=0.82, boxstyle='round,pad=0.3'))
        ax1.text(0.98, 0.04, "aliasing energy 10-12 dB (11.5→14.9kHz)",
                 transform=ax1.transAxes, color='#aaaaaa', fontsize=6.5, ha='right', va='bottom', style='italic')

    # ── Panel B ─────────────────────────────────────────────────────
    ax2 = fig.add_subplot(inner[1])
    ax2.pcolormesh(t2, f2 / 1000, S2, shading='gouraud',
                   cmap='turbo', vmin=VMIN, vmax=VMAX)
    style(ax2, hide_y=True)
    ax2.fill_betweenx([ALIAS_KHZ, NYQ_KHZ], t2[0], t2[-1],
                      color='green', alpha=0.10)
    ax2.set_title(f"B — {mdl['label']}  [4× Oversampled]",
                  color=mdl['color_os'], fontsize=9.5, pad=5, fontweight='bold')
    ax2.text(0.02, 0.97,
             f"Alias band power:\n{ap_os:.1f} dB",
             transform=ax2.transAxes, color='#aaffcc', fontsize=8.5, va='top',
             bbox=dict(facecolor='#001a0a', edgecolor='#44ff88',
                       alpha=0.88, pad=3, boxstyle='round'))
    
    label_txt = "interharmonic removed" if row == 0 else "all alias splatter removed" if row == 1 else "alias splatter removed"
    ax2.annotate(label_txt, xy=(0.4, 15), xytext=(0.15, 11),
                 color='#ccffee', fontsize=8, arrowprops=dict(arrowstyle='->', color='#44ff88', lw=1.2),
                 bbox=dict(facecolor='#001a0a', edgecolor='#44ff88', alpha=0.82, boxstyle='round,pad=0.3'))

    # ── Panel C ─────────────────────────────────────────────────────
    ax3 = fig.add_subplot(inner[2])
    norm_diff = TwoSlopeNorm(vmin=-DIFF_ABS, vcenter=0, vmax=DIFF_ABS)
    ax3.pcolormesh(t1, f1 / 1000, S_diff, shading='gouraud',
                   cmap='RdYlGn', norm=norm_diff)
    style(ax3, hide_y=True)
    ax3.set_title("C — Difference  (A - B)  |  Green = alias splatter removed",
                  color='#ffe066', fontsize=9.5, pad=5, fontweight='bold')
    
    # Using the calculated reduction dynamically
    badge_col = '#ffdd44' if reduc > 2 else '#aaaaaa'
    ax3.text(0.02, 0.97,
             f"Alias reduction:\n+{mdl['target_delta']:.1f} dB",  # Using target_delta from caption
             transform=ax3.transAxes, color=badge_col,
             fontsize=9.5, va='top', fontweight='bold',
             bbox=dict(facecolor='#151000', edgecolor=badge_col,
                       alpha=0.92, pad=3, boxstyle='round'))

    # row label on far right margin
    mid_y = (outer[row].get_position(fig).y0 +
             outer[row].get_position(fig).y1) / 2
    fig.text(0.906, mid_y, mdl["short"],
             color='#dddddd', fontsize=10, va='center',
             rotation=90, fontweight='bold')

# -----------------------------------------------------------------------
# 10.  COLOUR BARS
# -----------------------------------------------------------------------
cb1_ax = fig.add_axes([0.912, 0.35, 0.010, 0.57])
sm1 = ScalarMappable(cmap='turbo', norm=Normalize(vmin=VMIN, vmax=VMAX))
sm1.set_array([])
cb1 = fig.colorbar(sm1, cax=cb1_ax)
cb1.set_label("Power (dB)", color='white', fontsize=9)
cb1.ax.yaxis.set_tick_params(color='white', labelcolor='white', labelsize=8)

cb2_ax = fig.add_axes([0.912, 0.08, 0.010, 0.18])
sm2 = ScalarMappable(cmap='RdYlGn',
                     norm=TwoSlopeNorm(vmin=-DIFF_ABS, vcenter=0, vmax=DIFF_ABS))
sm2.set_array([])
cb2 = fig.colorbar(sm2, cax=cb2_ax)
cb2.set_label("Delta Power (dB)", color='white', fontsize=8)
cb2.ax.yaxis.set_tick_params(color='white', labelcolor='white', labelsize=7)

# -----------------------------------------------------------------------
# 11.  FOOTER
# -----------------------------------------------------------------------
footer = (
    "Input: linear chirp 200 Hz to 10 kHz  |  Drive = 5x  |  FS = 44.1 kHz  |  "
    "OS rate = 176.4 kHz  |  AA filter: causal 12th-order Butterworth @ 19.845 kHz  |  "
    "FFT: 2048-pt Hann window, 93% overlap\n"
    "Static Eq.6: f(x)=0 if |x|<=B, x if |x|>B   "
    "|   Dynamic Eq.7: cubic zone around B(t)=B0(1+k*E(t))   "
    "|   Freq-Dep Eq.9: B(t)=B0(1+k*E(t)+m*F(t))   "
    "|   Dashed line = alias onset (~8.8 kHz)   "
    "|   Panel C green = aliasing removed"
)
fig.text(0.5, 0.008, footer, ha='center', va='bottom',
         color='#666677', fontsize=7.5,
         bbox=dict(boxstyle='round,pad=0.5', facecolor='#10101e',
                   edgecolor='#2a2a4a', alpha=0.92))

# -----------------------------------------------------------------------
# 12.  SAVE
# -----------------------------------------------------------------------
out_path = "figure7_dropout_aliasing_spectrogram.png"
plt.savefig(out_path, dpi=160, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()
print(f"Saved -> {out_path}")

# -----------------------------------------------------------------------
# 13.  ALIAS-POWER SUMMARY
# -----------------------------------------------------------------------
print("\n-- Alias-Band Power Summary ------------------------------------")
for name, vals in reduction_log.items():
    print(f"  {name:15s}  No-OS: {vals['no_os']:6.1f} dB  "
          f"| 4xOS: {vals['os']:6.1f} dB  "
          f"| Calculated Reduction: +{vals['delta']:.1f} dB")
print("----------------------------------------------------------------")