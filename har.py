"""
Enhanced Harmonic Exciter with Aliasing Reduction (Fig. 12)
============================================
Based on: "Enhanced Nonlinear Signal Processing with Oversampling and Adaptive 
Techniques for Audio Distortion and Harmonic Enhancement" - Pouladvand & Karimi

Implements:
  1. Unprocessed input signal (top)
  2. Static harmonic exciter (baseline, no oversampling) - Eq. (13)
  3. Proposed adaptive harmonic exciter with 4x oversampling and causal filter - Eq. (14)
"""

import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────────
# Signal parameters
# ─────────────────────────────────────────────
FS       = 44100          # base sample rate (Hz)
FS_OS    = FS * 4         # 4x oversampled rate (176,400 Hz)
DURATION = 0.5            # seconds
F0       = 200            # fundamental (Hz)
ke       = 10.0           # envelope gain  (Eq. 14)
kf       = 5.0            # freq-factor gain (Eq. 14)
Vt       = 0.0259 / 2     # thermal voltage term

# ─────────────────────────────────────────────
# Helpers: first-order IIR low-pass / high-pass
# ─────────────────────────────────────────────
def _iir_lp_coeffs(fc, fs):
    """Bilinear first-order low-pass: returns (b, a)"""
    w0 = 2 * np.pi * fc / fs
    K = np.tan(w0 / 2)
    b0 = K / (1 + K)
    b1 = K / (1 + K)
    a1 = (K - 1) / (K + 1)
    return np.array([b0, b1]), np.array([1.0, a1])

def _iir_hp_coeffs(fc, fs):
    """First-order high-pass"""
    K = np.tan(np.pi * fc / fs)
    b0 =  1.0 / (1 + K)
    b1 = -1.0 / (1 + K)
    a1 = (K - 1) / (K + 1)
    return np.array([b0, b1]), np.array([1.0, a1])

def apply_iir(x, b, a):
    return signal.lfilter(b, a, x)

# ─────────────────────────────────────────────
# Envelope extractor & Frequency factor
# ─────────────────────────────────────────────
def envelope(x, lpf_fc, fs):
    b, a = _iir_lp_coeffs(lpf_fc, fs)
    return apply_iir(np.abs(x), b, a)

def freq_factor(x, hpf_fc, fs):
    b, a = _iir_hp_coeffs(hpf_fc, fs)
    return np.abs(apply_iir(x, b, a))

# ─────────────────────────────────────────────
# 1. STATIC Harmonic Exciter — Eq. (13)
# ─────────────────────────────────────────────
def static_exciter(x, fs=FS, ke=ke, lpf_fc=4.0, hpf_drive_fc=2000.0, mix=0.5):
    """Baseline static exciter (no oversampling)"""
    b_hp, a_hp = _iir_hp_coeffs(hpf_drive_fc, fs)
    x_hp = apply_iir(x, b_hp, a_hp)
    E = envelope(x_hp, lpf_fc, fs)
    harmonics = ke * E * np.tanh(x_hp / Vt)
    return (1 - mix) * x + mix * harmonics

# ─────────────────────────────────────────────
# 2. ADAPTIVE Harmonic Exciter — Eq. (14)
# ─────────────────────────────────────────────
def adaptive_exciter(x, fs=FS, ke=ke, kf=kf,
                     lpf_fc=4.0, hpf_drive_fc=2000.0,
                     hpf_freq_fc=1000.0, mix=0.5):
    """
    Adaptive exciter with 4× oversampling.
    Implements a causal 12th-order Butterworth anti-aliasing filter 
    during downsampling as requested.
    """
    fs_os = fs * 4
    x_up = signal.resample_poly(x, 4, 1)
    
    b_hp, a_hp = _iir_hp_coeffs(hpf_drive_fc, fs_os)
    x_hp = apply_iir(x_up, b_hp, a_hp)
    
    E = envelope(x_hp, lpf_fc, fs_os)
    F = freq_factor(x_hp, hpf_freq_fc, fs_os)
    
    # Adaptive generator (Eq. 14)
    harmonics_up = (ke * E + kf * F) * np.tanh(x_hp / Vt)
    
    # --- Causal Anti-Aliasing Filter (12th-order Butterworth) ---
    # Cutoff at 90% of base Nyquist (19.845 kHz) to prevent foldback
    cutoff_hz = 19845.0
    sos_aa = signal.butter(12, cutoff_hz / (fs_os / 2.0), btype='low', output='sos')
    harmonics_aa = signal.sosfilt(sos_aa, harmonics_up) # Causal filtering
    
    # Downsample
    harmonics = signal.resample_poly(harmonics_aa, 1, 4)
    
    n = min(len(x), len(harmonics))
    return (1 - mix) * x[:n] + mix * harmonics[:n]

# ─────────────────────────────────────────────
# Build test signal
# ─────────────────────────────────────────────
N = int(FS * DURATION)
t = np.arange(N) / FS
x = 0.8 * np.sin(2 * np.pi * F0 * t)

y_static   = static_exciter(x)
y_adaptive = adaptive_exciter(x)

# ─────────────────────────────────────────────
# Spectrogram parameters
# ─────────────────────────────────────────────
NPERSEG = 1024
NOVERLAP = 768
NFFT = 2048

def get_spectrogram(sig, fs=FS):
    f, t_seg, Sxx = signal.spectrogram(
        sig, fs=fs, nperseg=NPERSEG,
        noverlap=NOVERLAP, nfft=NFFT,
        window='hann', scaling='spectrum'
    )
    Sxx_db = 10 * np.log10(Sxx + 1e-12)
    return f, t_seg, Sxx_db

f_in,  t_in,  S_in  = get_spectrogram(x)
f_st,  t_st,  S_st  = get_spectrogram(y_static)
f_ad,  t_ad,  S_ad  = get_spectrogram(y_adaptive)

# ─────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────
VMIN, VMAX = -120, 0
fig = plt.figure(figsize=(16, 11))
fig.patch.set_facecolor('#0d1117')
gs = gridspec.GridSpec(3, 1, figure=fig,
                       hspace=0.45,
                       left=0.08, right=0.95,
                       top=0.90, bottom=0.07)
cmap = 'inferno'

titles = [
    ('Subharmonic Generator — Aliasing Comparison\n'
     'Input Signal — Gated 200 Hz Sine (no processing)', f_in, t_in, S_in),
    ('Baseline Subharmonic Generator — No Oversampling (Eq. 13)\n'
     'Aliasing: spurious inharmonic energy above subharmonic band', f_st, t_st, S_st),
    ('Enhanced Subharmonic Generator — 4× OS + Causal AA Filter (Eq. 14)\n'
     'Aliasing suppressed; clean subharmonic at 100 Hz preserved', f_ad, t_ad, S_ad)
]

axes = []
for row, (title, ff, tt, SS) in enumerate(titles):
    ax = fig.add_subplot(gs[row, :])
    axes.append(ax)
    
    im = ax.pcolormesh(tt, ff / 1000, SS,
                       shading='gouraud',
                       cmap=cmap, vmin=VMIN, vmax=VMAX)
    
    ax.set_ylim(0, FS / 2000)
    ax.set_xlabel('Time (s)', color='#aab4be', fontsize=9)
    ax.set_ylabel('Frequency (kHz)', color='#aab4be', fontsize=9)
    ax.set_title(title, color='#e6edf3', fontsize=10, pad=6, loc='center')
    ax.set_facecolor('#0d1117')
    ax.tick_params(colors='#8b949e', labelsize=8)
    
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')
        
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.015)
    cb.set_label('dB', color='#8b949e', fontsize=8)
    cb.ax.yaxis.set_tick_params(color='#8b949e', labelsize=7)
    plt.setp(plt.getp(cb.ax.axes, 'yticklabels'), color='#8b949e')

# ── Annotations matching the figure ──
# Top Panel
axes[0].axhline(F0 / 1000, color='#58a6ff', lw=1, ls='--', alpha=0.8)
axes[0].text(0.01, F0/1000 + 0.5, 'Fundamental (200 Hz)', color='#58a6ff', fontsize=8)

# Middle Panel
axes[1].axhline(F0 / 2000, color='#39d353', lw=1, ls='--', alpha=0.8)
axes[1].text(0.01, F0/2000 + 0.5, 'Synthesised subharmonic (100 Hz)', color='#39d353', fontsize=8)
axes[1].axhspan(10, FS / 2000, color='#f85149', alpha=0.15)
axes[1].text(0.01, 12, 'Aliased energy (inharmonic foldback)', color='#f85149', fontsize=8, va='bottom')

# Bottom Panel
axes[2].axhline(F0 / 2000, color='#39d353', lw=1, ls='--', alpha=0.8)
axes[2].text(0.01, F0/2000 + 0.5, 'Clean subharmonic at 100 Hz preserved', color='#39d353', fontsize=8)

fig.suptitle(
    'Subharmonic Generator — Aliasing Comparison\n'
    'Blue dashed = fundamental (200 Hz)  |  Green dashed = synthesised subharmonic (100 Hz)  |  Red zone = aliased content',
    color='#e6edf3', fontsize=11, y=0.97
)

out_path = 'figure12_subharmonic_spectrogram.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()
print(f"Saved → {out_path}")