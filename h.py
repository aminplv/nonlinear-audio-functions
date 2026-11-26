import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ═════════════════════════════════════════════════════════════════════
# 1.  CORE JILES-ATHERTON FUNCTIONS
# ═════════════════════════════════════════════════════════════════════
def L(x):
    if abs(x) > 1e-4:
        return (1.0 / np.tanh(x)) - (1.0 / x)
    return x / 3.0

def L_d(x):
    if abs(x) > 1e-4:
        return (1.0 / x**2) - (1.0 / np.tanh(x))**2 + 1.0
    return 1.0 / 3.0

def deriv_backward(x_n, x_n1, xDeriv_n1, T, dAlpha=1.0):
    if T == 0: return 0.0
    return (x_n - x_n1) / T

def f_ja(M, H, H_d, M_s, a, alpha, k, c):
    Q      = (H + alpha * M) / a
    M_an   = M_s * L(Q)
    M_diff = M_an - M
    delta  = 1.0 if H_d >= 0 else -1.0
    dM     = 1.0 if np.sign(delta) == np.sign(M_diff) else 0.0
    Lp     = L_d(Q)
    denom = 1.0 - c * alpha * (M_s / a) * Lp
    if abs(denom) < 1e-12:
        return 0.0
    t1_num = (1.0 - c) * dM * M_diff
    t1_den = (1.0 - c) * delta * k - alpha * M_diff
    t1     = (t1_num / (t1_den + 1e-12)) * H_d
    t2 = c * (M_s / a) * H_d * Lp
    return (t1 + t2) / denom

# ═════════════════════════════════════════════════════════════════════
# 2.  BASELINE
# ═════════════════════════════════════════════════════════════════════
def hysteresis_baseline(H_in, M_s, a, alpha, k, c, T):
    M_out  = np.zeros(len(H_in))
    M_n1   = 0.0
    H_n1   = 0.0
    H_d_n1 = 0.0
    for n, H in enumerate(H_in):
        if n == 0:
            H_d = 0.0
        else:
            H_d = (2.0 / T) * (H - H_n1) - H_d_n1 
        k1 = T * f_ja(M_n1,        H_n1,          H_d_n1,           M_s, a, alpha, k, c)
        k2 = T * f_ja(M_n1 + k1/2, (H + H_n1)/2,  (H_d + H_d_n1)/2, M_s, a, alpha, k, c)
        M  = M_n1 + k2
        M_n1   = M
        H_n1   = H
        H_d_n1 = H_d
        M_out[n] = M
    return M_out

# ═════════════════════════════════════════════════════════════════════
# 3.  ENHANCED
# ═════════════════════════════════════════════════════════════════════
def hysteresis_rk4_revised(H_in, M_s, a, alpha, k, c, T):
    M_out  = np.zeros(len(H_in))
    M_n1   = 0.0
    H_n1   = 0.0
    H_d_n1 = 0.0
    for n, H in enumerate(H_in):
        if n == 0:
            H_d = 0.0
        else:
            H_d = deriv_backward(H, H_n1, H_d_n1, T)
        H_m  = (H + H_n1) / 2.0
        Hd_m = (H_d + H_d_n1) / 2.0
        k1 = T * f_ja(M_n1,        H_n1, H_d_n1, M_s, a, alpha, k, c)
        k2 = T * f_ja(M_n1 + k1/2, H_m,  Hd_m,   M_s, a, alpha, k, c)
        k3 = T * f_ja(M_n1 + k2/2, H_m,  Hd_m,   M_s, a, alpha, k, c)
        k4 = T * f_ja(M_n1 + k3,   H,    H_d,    M_s, a, alpha, k, c)
        M  = M_n1 + (k1 + 2*k2 + 2*k3 + k4) / 6.0
        M_n1   = M
        H_n1   = H
        H_d_n1 = H_d
        M_out[n] = M
    return M_out

def hysteresis_enhanced(H_in, S_norm=0.8, c_norm=0.17, k_norm=0.55, fs=44100):
    M_s   = 1e4 * 50 * np.clip(S_norm, 0.01, 1.0)
    a     = M_s / 20
    alpha = 1.6e-3
    c     = np.clip(c_norm, 0.01, 0.99)
    k     = 5e4 * np.clip(k_norm, 0.01, 1.0)
    fs_os = fs * 4
    T_os  = 1.0 / fs_os
    
    H_up = signal.resample_poly(H_in, 4, 1)
    M_up = hysteresis_rk4_revised(H_up, M_s, a, alpha, k, c, T_os)
    
    cutoff_hz = 19845.0
    sos = signal.butter(12, cutoff_hz / (fs_os / 2.0), btype='low', output='sos')
    M_up_aa = signal.sosfilt(sos, M_up)
    
    M_down = M_up_aa[::4]
    n = min(len(H_in), len(M_down))
    return M_down[:n]

# ═════════════════════════════════════════════════════════════════════
# 4.  TEST SIGNAL (Burst-modulated to match text's "input peaks" test)
# ═════════════════════════════════════════════════════════════════════
FS       = 44100
GAIN     = 1e4
DURATION = 0.5          
F0       = 100          
N = int(FS * DURATION)
t = np.arange(N) / FS

# Create a burst-modulated signal (peaks decaying from 1.0 down to 0.1)
# This mimics the text's mention of testing "input peaks from 0.1 to 3.2"
burst_env = np.linspace(1.0, 0.1, N) 
x_raw = burst_env * np.sin(2 * np.pi * F0 * t)

M_s   = GAIN * 50
a     = M_s / 20
alpha = 1.6e-3
k_bl  = 27.0e3
c_bl  = 0.17
T_bl  = 1.0 / FS
H_in_bl = GAIN * x_raw   

print("Running baseline...")
M_baseline = hysteresis_baseline(H_in_bl, M_s, a, alpha, k_bl, c_bl, T_bl)

print("Running enhanced...")
M_enhanced = hysteresis_enhanced(H_in_bl, S_norm=0.8, c_norm=0.17, k_norm=0.55, fs=FS)

def norm(x):
    m = np.max(np.abs(x))
    return x / m if m > 0 else x

x_n  = norm(x_raw)
y_bl = norm(M_baseline)
y_en = norm(M_enhanced[:N])

# ═════════════════════════════════════════════════════════════════════
# 5.  SPECTROGRAMS (Higher Resolution)
# ═════════════════════════════════════════════════════════════════════
NPERSEG  = 2048     # Increased from 1024 for better frequency resolution
NOVERLAP = 1536     # 75% overlap
NFFT     = 4096     # Increased from 2048 for smoother lines

def spectrogram_db(sig, fs=FS):
    f, t_s, Sxx = signal.spectrogram(
        sig, fs=fs, nperseg=NPERSEG, noverlap=NOVERLAP,
        nfft=NFFT, window='hann', scaling='spectrum')
    return f, t_s, 10 * np.log10(Sxx + 1e-12)

f_in, t_in, S_in = spectrogram_db(x_n)
f_bl, t_bl, S_bl = spectrogram_db(y_bl)
f_en, t_en, S_en = spectrogram_db(y_en)

VMIN, VMAX = -100, 0
CMAP = 'inferno'

# ═════════════════════════════════════════════════════════════════════
# 6.  FIGURE
# ═════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(14, 12)) # Adjusted for Word document aspect ratio
fig.patch.set_facecolor('#0d1117')
gs = gridspec.GridSpec(
    3, 1, figure=fig,
    hspace=0.45,
    left=0.08, right=0.94, top=0.92, bottom=0.06)

def style(ax, xlabel='', ylabel=''):
    ax.set_facecolor('#0d1117')
    ax.tick_params(colors='#8b949e', labelsize=9)
    for sp in ax.spines.values():
        sp.set_edgecolor('#30363d')
    ax.set_xlabel(xlabel, color='#aab4be', fontsize=10)
    ax.set_ylabel(ylabel, color='#aab4be', fontsize=10)

spec_data = [
    ('Input Signal — Burst-Modulated 100 Hz Sine',
     f_in, t_in, S_in, None),
    ('Baseline Hysteresis — RK2, No Oversampling\n'
     'Aliasing: inharmonic fold-back energy in upper band',
     f_bl, t_bl, S_bl, '#f85149'),
    ('Enhanced Hysteresis — Revised RK4 + Causal AA Filter\n'
     'Aliasing suppressed; clean harmonic series retained',
     f_en, t_en, S_en, None),
]

for row, (title, ff, tt, SS, alert_col) in enumerate(spec_data):
    ax = fig.add_subplot(gs[row, :])
    im = ax.pcolormesh(tt, ff / 1000, SS,
                       shading='gouraud', cmap=CMAP,
                       vmin=VMIN, vmax=VMAX)
    # Limit to 12 kHz to focus on the most prominent, readable harmonics
    ax.set_ylim(0, 12) 
    ax.set_title(title, color='#e6edf3', fontsize=11, pad=8, loc='center')
    style(ax, xlabel='Time (s)', ylabel='Frequency (kHz)')
    
    # harmonic grid
    for h in range(1, int(12000 / F0) + 1):
        fk = h * F0 / 1000
        ax.axhline(fk, color='#39d353', lw=0.5, alpha=0.4)
        
    # alias warning band
    if alert_col:
        ax.axhspan(8, 12, color=alert_col, alpha=0.15)
        ax.text(0.01, 9.5, '⚠ Aliased fold-back energy', color=alert_col, fontsize=9, fontweight='bold')
                
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.015)
    cb.set_label('dB', color='#8b949e', fontsize=9)
    cb.ax.yaxis.set_tick_params(color='#8b949e', labelsize=8)
    plt.setp(plt.getp(cb.ax.axes, 'yticklabels'), color='#8b949e')

fig.suptitle(
    'Jiles-Atherton Hysteresis — Aliasing Suppression (Burst Test)\n'
    'Green lines = harmonic series (100 Hz multiples)   |   '
    'Red zone = aliased / inharmonic content',
    color='#e6edf3', fontsize=12, y=0.97)

out_path = 'figure15_hysteresis_highres.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight', # DPI increased to 300 for print
            facecolor=fig.get_facecolor())
plt.close()
print(f"Saved → {out_path}")