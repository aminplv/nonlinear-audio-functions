import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings

# Suppress minor plotting warnings
warnings.filterwarnings("ignore", category=UserWarning)

# ═════════════════════════════════════════════════════════════════════
# 1. BIQUAD COEFFICIENTS
# ═════════════════════════════════════════════════════════════════════
def lpf2_coefs(fc, Q, fs):
    w0    = 2 * np.pi * fc / fs
    alpha = np.sin(w0) / (2 * Q)
    cos_w = np.cos(w0)
    
    b0 =  (1 - cos_w) / 2
    b1 =   1 - cos_w
    b2 =  (1 - cos_w) / 2
    a0 =   1 + alpha
    a1 =  -2 * cos_w
    a2 =   1 - alpha
    
    return (np.array([b0, b1, b2]) / a0, np.array([1, a1/a0, a2/a0]))

# ═════════════════════════════════════════════════════════════════════
# 2. NONLINEARITY FUNCTIONS (Static)
# ═════════════════════════════════════════════════════════════════════
def nl_tanh(x, sat=1.0):
    return np.tanh(x / sat) * sat

def nl_sin(x, sat=1.0):
    return np.sin(np.clip(x / sat, -np.pi/2, np.pi/2)) * sat

def nl_softclip(x, sat=1.0):
    x = x / sat
    return sat * np.where(np.abs(x) >= 1.0, np.sign(x), x - x**3 / 3.0)

NL_FUNCS = {
    'linear':   lambda x, s=1.0: x,
    'tanh':     nl_tanh,
    'sin':      nl_sin,
    'softclip': nl_softclip,
}

# ═════════════════════════════════════════════════════════════════════
# 3. BASELINE BIQUAD (No Oversampling)
# ═════════════════════════════════════════════════════════════════════
class BiquadBaseline:
    def __init__(self, b, a, nl='sin'):
        self.b = np.array(b, dtype=float)
        self.a = np.array(a, dtype=float)
        self.z = np.zeros(3)
        self.nl = NL_FUNCS[nl]
    
    def process_sample(self, x):
        y        = self.z[1] + self.b[0] * x
        self.z[1] = self.nl(self.z[2] + self.b[1] * x - self.a[1] * y)
        self.z[2] = self.nl(            self.b[2] * x - self.a[2] * y)
        return y
    
    def process_block(self, block):
        out = np.empty_like(block)
        for n, x in enumerate(block):
            out[n] = self.process_sample(x)
        return out

# ═════════════════════════════════════════════════════════════════════
# 4. ENHANCED BIQUAD (Fixed Saturation, Causal 12th-Order AA Filter)
# ═════════════════════════════════════════════════════════════════════
class BiquadEnhanced:
    def __init__(self, b, a, nl='tanh', fs=44100, clip_limit=50.0):
        self.b = np.array(b, dtype=float)
        self.a = np.array(a, dtype=float)
        self.nl_fn    = NL_FUNCS[nl]
        self.fs       = fs
        self.fs_os    = fs * 4
        self.clip     = clip_limit
        
        # Causal 12th-order Butterworth filter at 19.845 kHz
        cutoff_hz = 19845.0
        self.aa_sos = signal.butter(12, cutoff_hz / (self.fs_os / 2), btype='low', output='sos')
    
    def _process_os(self, x_up):
        z      = np.zeros(3)
        out    = np.empty_like(x_up)
        
        # Fixed saturation parameter (no envelope modulation)
        sat = 1.0 
        
        for n, x in enumerate(x_up):
            y     = z[1] + self.b[0] * x
            # Apply static non-linearity and state clipping
            z[1]  = np.clip(self.nl_fn(z[2] + self.b[1] * x - self.a[1] * y, sat), -self.clip, self.clip)
            z[2]  = np.clip(self.nl_fn(       self.b[2] * x - self.a[2] * y, sat), -self.clip, self.clip)
            out[n] = y
        return out
    
    def process_block(self, block):
        x_up = signal.resample_poly(block, 4, 1)
        y_up = self._process_os(x_up)
        # Apply strictly causal AA filter
        y_aa = signal.sosfilt(self.aa_sos, y_up)
        y_dn = signal.resample_poly(y_aa, 1, 4)
        n = min(len(block), len(y_dn))
        return y_dn[:n]

# ═════════════════════════════════════════════════════════════════════
# 5. LOG CHIRP INPUT
# ═════════════════════════════════════════════════════════════════════
def chirp_log(f0, f1, duration, fs, gain=0.5):
    N     = int(duration * fs)
    n_arr = np.arange(N)
    beta  = N / np.log(f1 / f0)
    phase = 2 * np.pi * beta * f0 * (np.power(f1 / f0, n_arr / N) - 1.0)
    return gain * np.cos(phase / fs)

# ═════════════════════════════════════════════════════════════════════
# 6. PROCESSING
# ═════════════════════════════════════════════════════════════════════
FS       = 44100
FC       = 1000
Q        = 10
DURATION = 1.0
GAIN     = 0.5

b, a = lpf2_coefs(FC, Q, FS)
x = chirp_log(20, 20000, DURATION, FS, gain=GAIN)

print("Processing baseline (sin NL, no oversampling)…")
bq_baseline = BiquadBaseline(b, a, nl='sin')
y_baseline  = bq_baseline.process_block(np.copy(x))

print("Processing enhanced (tanh NL + 4x OS + Causal Filter)...")
bq_tanh   = BiquadEnhanced(b, a, nl='tanh', fs=FS)
y_tanh    = bq_tanh.process_block(np.copy(x))

def norm(sig):
    m = np.max(np.abs(sig))
    return sig / m if m > 1e-9 else sig

x_n   = norm(x)
y_bl  = norm(y_baseline)
y_th  = norm(y_tanh)

# ═════════════════════════════════════════════════════════════════════
# 7. SPECTROGRAMS
# ═════════════════════════════════════════════════════════════════════
NPERSEG  = 1024
NOVERLAP = 768
NFFT     = 2048
VMIN, VMAX = -100, 0
CMAP = 'inferno'

def spectrogram_db(sig, fs=FS):
    f, t, Sxx = signal.spectrogram(sig, fs=fs, nperseg=NPERSEG, noverlap=NOVERLAP, nfft=NFFT, window='hann', scaling='spectrum')
    return f, t, 10 * np.log10(Sxx + 1e-12)

f_in, t_in, S_in = spectrogram_db(x_n)
f_bl, t_bl, S_bl = spectrogram_db(y_bl)
f_th, t_th, S_th = spectrogram_db(y_th)

# ═════════════════════════════════════════════════════════════════════
# 8. FIGURE (3 Spectrograms matching Fig. 18)
# ═════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(14, 12))
fig.patch.set_facecolor('#0d1117')
gs = gridspec.GridSpec(3, 1, figure=fig, hspace=0.4, left=0.08, right=0.92, top=0.92, bottom=0.08)

def style(ax, xlabel='', ylabel=''):
    ax.set_facecolor('#0d1117')
    ax.tick_params(colors='#8b949e', labelsize=9)
    for sp in ax.spines.values():
        sp.set_edgecolor('#30363d')
    ax.set_xlabel(xlabel, color='#aab4be', fontsize=10)
    ax.set_ylabel(ylabel, color='#aab4be', fontsize=10)

spec_rows = [
    ('Input Signal — Log Chirp 20 Hz→20 kHz (no processing)',
     f_in, t_in, S_in, None),
    ('Baseline Nonlinear Biquad — sin NL, No Oversampling (Eq. 21)\n'
     'Aliasing: inharmonic intermodulation above resonance peak',
     f_bl, t_bl, S_bl, '#f85149'),
    ('Enhanced Nonlinear Biquad — tanh NL + 4× Oversampling + Causal AA Filter (19.845 kHz)\n'
     'Aliasing artifact reduction; harmonic distortion clean and controlled',
     f_th, t_th, S_th, None),
]

for row, (title, ff, tt, SS, alert) in enumerate(spec_rows):
    ax = fig.add_subplot(gs[row, :])
    im = ax.pcolormesh(tt, ff / 1000, SS, shading='gouraud', cmap=CMAP, vmin=VMIN, vmax=VMAX)
    ax.set_ylim(0, FS / 2000)
    ax.set_title(title, color='#e6edf3', fontsize=11, pad=8)
    style(ax, xlabel='Time (s)', ylabel='Frequency (kHz)')
    
    # Resonance marker
    ax.axhline(FC / 1000, color='#58a6ff', lw=0.8, alpha=0.7, ls='--')
    ax.text(0.01, FC / 1000 + 0.5, f'Resonance {FC} Hz', color='#58a6ff', fontsize=8)
    
    # AA cutoff marker (enhanced only)
    if row == 2:
        ax.axhline(19.845, color='#3fb950', lw=0.8, alpha=0.7, ls=':')
        ax.text(0.01, 18.5, 'AA cutoff 19.845 kHz', color='#3fb950', fontsize=8)
        
    if alert:
        ax.axhspan(16, FS / 2000, color=alert, alpha=0.15)
        ax.text(0.01, 17.5, '⚠ Aliased / inharmonic energy', color=alert, fontsize=9)
        
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.015)
    cb.set_label('dB', color='#8b949e', fontsize=9)
    cb.ax.yaxis.set_tick_params(color='#8b949e', labelsize=8)
    plt.setp(plt.getp(cb.ax.axes, 'yticklabels'), color='#8b949e')

fig.suptitle(
    'Nonlinear Biquad Filter — Aliasing Comparison\n'
    'Blue dashed = resonance frequency (1 kHz)  |  '
    'Green dotted = anti-alias cutoff (19.845 kHz)  |  '
    'Red zone = aliased / inharmonic energy',
    color='#e6edf3', fontsize=12, y=0.97
)

out_path = 'figure18_biquad_spectrogram.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print(f"Saved → {out_path}")