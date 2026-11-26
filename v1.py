import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings

# Suppress warnings for clean output
warnings.filterwarnings("ignore")

# ═════════════════════════════════════════════════════════════════════
# 0. FILTER HELPERS
# ═════════════════════════════════════════════════════════════════════
def butter_lpf_sos(fc, order, fs):
    return signal.butter(order, fc / (fs / 2), btype='low', output='sos')

def cheby1_lpf_sos(fc, order, rp_db, fs):
    return signal.cheby1(order, rp_db, fc / (fs / 2), btype='low', output='sos')

def apply_sos(sos, x):
    # sosfilt is strictly causal
    return signal.sosfilt(sos, x)

# ═════════════════════════════════════════════════════════════════════
# 1. ENVELOPE FOLLOWER (exponential attack / release)
# ═════════════════════════════════════════════════════════════════════
def envelope_follower(x, attack_ms=1.0, release_ms=200.0, fs=44100):
    a_c = np.exp(-1.0 / (attack_ms  * 1e-3 * fs))
    r_c = np.exp(-1.0 / (release_ms * 1e-3 * fs))
    env = np.zeros(len(x))
    prev = 0.0
    for n, s in enumerate(np.abs(x)):
        c = a_c if s > prev else r_c
        prev = c * prev + (1 - c) * s
        env[n] = prev
    return env

# ═════════════════════════════════════════════════════════════════════
# 2. BASELINE — simple direction-change frequency divider
# ═════════════════════════════════════════════════════════════════════
def get_square_half_freq_baseline(sig):
    y            = np.zeros(len(sig))
    rising       = True
    last_x       = 0.0
    output       = 1.0
    switch_count = 0
    for n, x in enumerate(sig):
        y[n] = output
        if rising and x < last_x:
            switch_count += 1
            rising = False
        elif not rising and x > last_x:
            switch_count += 1
            rising = True
        if switch_count == 2:
            output = -output
            switch_count = 0
        last_x = x
    return y

def baseline_subharmonic(x, fs=44100, prefilter_fc=2000, lpf_fc=1200, lpf_order=6, attack_ms=1.0, release_ms=200.0):
    sos_pre = butter_lpf_sos(prefilter_fc, 4, fs)
    x_filt  = apply_sos(sos_pre, x)
    sq = get_square_half_freq_baseline(x_filt)
    sos_lp = butter_lpf_sos(lpf_fc, lpf_order, fs)
    sub    = apply_sos(sos_lp, sq)
    env = envelope_follower(x_filt, attack_ms, release_ms, fs)
    sub = sub * env
    peak = np.max(np.abs(sub))
    return sub / peak if peak > 0 else sub

# ═════════════════════════════════════════════════════════════════════
# 3. ENHANCED — hysteresis detector + 4× OS + Causal 12th-Order AA
# ═════════════════════════════════════════════════════════════════════
def get_square_half_freq_hysteresis(sig, hyst_thresh=0.02):
    y            = np.zeros(len(sig))
    rising       = True
    output       = 1.0
    switch_count = 0
    last_peak    = sig[0] if len(sig) > 0 else 0.0
    for n, x in enumerate(sig):
        y[n] = output
        if rising:
            if x > last_peak:
                last_peak = x
            elif x < last_peak - hyst_thresh:
                switch_count += 1
                rising    = False
                last_peak = x
        else:
            if x < last_peak:
                last_peak = x
            elif x > last_peak + hyst_thresh:
                switch_count += 1
                rising    = True
                last_peak = x
        if switch_count == 2:
            output       = -output
            switch_count = 0
    return y

def enhanced_subharmonic(x, fs=44100, prefilter_fc=2000, lpf_fc=1200, lpf_order=8, 
                         final_lpf_fc=1000, final_lpf_order=12, cheby_rp=0.5, 
                         attack_ms=1.0, release_ms=200.0, hyst_thresh=0.02):
    fs_os = fs * 4
    
    # Pre-filter at base rate
    sos_pre = butter_lpf_sos(prefilter_fc, 4, fs)
    x_filt  = apply_sos(sos_pre, x)
    
    # Upsample
    x_up = signal.resample_poly(x_filt, 4, 1)
    
    # Hysteresis frequency divider at OS rate
    sq_up = get_square_half_freq_hysteresis(x_up, hyst_thresh=hyst_thresh)
    
    # 8th-order Chebyshev I LP at OS rate (Causal)
    sos_cheby8 = cheby1_lpf_sos(lpf_fc, lpf_order, cheby_rp, fs_os)
    sub_up     = apply_sos(sos_cheby8, sq_up)
    
    # --- CAUSAL 12TH-ORDER BUTTERWORTH AA FILTER ---
    # Applied strictly causally before downsampling to prevent foldback
    cutoff_hz = 19845.0
    sos_aa = signal.butter(12, cutoff_hz / (fs_os / 2), btype='low', output='sos')
    sub_up = apply_sos(sos_aa, sub_up)
    
    # Manual strict decimation (avoids zero-phase filter in resample_poly)
    sub_down = sub_up[::4]
    
    n   = min(len(x), len(sub_down))
    sub = sub_down[:n]
    
    # 12th-order Chebyshev I LP at base rate (Causal)
    sos_cheby12 = cheby1_lpf_sos(final_lpf_fc, final_lpf_order, cheby_rp, fs)
    sub         = apply_sos(sos_cheby12, sub)
    
    # Envelope gating
    env = envelope_follower(x_filt[:n], attack_ms, release_ms, fs)
    sub = sub * env
    
    peak = np.max(np.abs(sub))
    return sub / peak if peak > 0 else sub

# ═════════════════════════════════════════════════════════════════════
# 4. TEST SIGNAL — gated 200 Hz sine
# ═════════════════════════════════════════════════════════════════════
FS       = 44100
F0       = 200
DURATION = 0.5
N        = int(FS * DURATION)
t        = np.arange(N) / FS

x_full = np.sin(2 * np.pi * F0 * t)
gate   = np.ones(N)
gate[:int(0.05*N)]  = 0
gate[int(0.95*N):]  = 0
ramp = int(0.02 * N)
gate[:ramp]  = np.linspace(0, 1, ramp)
gate[-ramp:] = np.linspace(1, 0, ramp)
x = x_full * gate

print("Processing baseline (no oversampling)…")
y_base = baseline_subharmonic(x, fs=FS)

print("Processing enhanced (4× OS + hysteresis + causal filters)…")
y_enh  = enhanced_subharmonic(x, fs=FS)

n_min = min(len(x), len(y_base), len(y_enh))
x, y_base, y_enh = x[:n_min], y_base[:n_min], y_enh[:n_min]

# ═════════════════════════════════════════════════════════════════════
# 5. SPECTROGRAMS & SPECTRUM
# ═════════════════════════════════════════════════════════════════════
NPERSEG  = 1024
NOVERLAP = 896
NFFT     = 4096
VMIN, VMAX = -110, 0
CMAP = 'inferno'

def spectrogram_db(sig, fs=FS):
    f, ts, Sxx = signal.spectrogram(sig, fs=fs, nperseg=NPERSEG, noverlap=NOVERLAP, nfft=NFFT, window='hann', scaling='spectrum')
    return f, ts, 10 * np.log10(Sxx + 1e-12)

f_in,  t_in,  S_in  = spectrogram_db(x)
f_bl,  t_bl,  S_bl  = spectrogram_db(y_base)
f_en,  t_en,  S_en  = spectrogram_db(y_enh)

def mag_spectrum(sig, fs=FS):
    N  = len(sig)
    S  = np.abs(np.fft.rfft(sig, n=N*4))
    S /= np.max(S) + 1e-12
    f  = np.fft.rfftfreq(N*4, 1.0/fs)
    return f, 20 * np.log10(S + 1e-12)

f_sp, S_x    = mag_spectrum(x)
_,    S_base = mag_spectrum(y_base)
_,    S_enh  = mag_spectrum(y_enh)

# ═════════════════════════════════════════════════════════════════════
# 6. FIGURE
# ═════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(17, 14))
fig.patch.set_facecolor('#0d1117')
gs = gridspec.GridSpec(4, 2, figure=fig, height_ratios=[1.3, 1.3, 1.3, 1.2], 
                       hspace=0.55, wspace=0.32, left=0.07, right=0.97, top=0.93, bottom=0.06)

def style(ax, xlabel='', ylabel=''):
    ax.set_facecolor('#0d1117')
    ax.tick_params(colors='#8b949e', labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor('#30363d')
    ax.set_xlabel(xlabel, color='#aab4be', fontsize=9)
    ax.set_ylabel(ylabel, color='#aab4be', fontsize=9)

spec_rows = [
    ('Input Signal — Gated 200 Hz Sine (no processing)',
     f_in, t_in, S_in, None),
    ('Baseline Subharmonic Generator — No Oversampling\n'
     'Aliasing: spurious inharmonic energy above subharmonic band',
     f_bl, t_bl, S_bl, '#f85149'),
    ('Enhanced Subharmonic Generator — 4× OS + Hysteresis + Causal Filters\n'
     'Aliasing suppressed; clean subharmonic at 100 Hz preserved',
     f_en, t_en, S_en, None),
]

for row, (title, ff, tt, SS, alert) in enumerate(spec_rows):
    ax = fig.add_subplot(gs[row, :])
    im = ax.pcolormesh(tt, ff / 1000, SS, shading='gouraud', cmap=CMAP, vmin=VMIN, vmax=VMAX)
    ax.set_ylim(0, 6)
    ax.set_title(title, color='#e6edf3', fontsize=10, pad=5)
    style(ax, xlabel='Time (s)', ylabel='Frequency (kHz)')
    
    ax.axhline(F0 / 1000, color='#58a6ff', lw=0.9, ls='--', alpha=0.7)
    ax.axhline(F0/2 / 1000, color='#3fb950', lw=0.9, ls='--', alpha=0.7)
    ax.text(0.005, F0/1000 + 0.07, f'Fundamental ({F0} Hz)', color='#58a6ff', fontsize=7)
    ax.text(0.005, F0/2/1000 + 0.07, f'Subharmonic ({F0//2} Hz)', color='#3fb950', fontsize=7)
    
    if alert:
        ax.axhspan(2.5, 6, color=alert, alpha=0.11)
        ax.text(0.005, 5.6, '⚠ Aliased energy', color=alert, fontsize=8)
        
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.015)
    cb.set_label('dB', color='#8b949e', fontsize=8)
    cb.ax.yaxis.set_tick_params(color='#8b949e', labelsize=7)
    plt.setp(plt.getp(cb.ax.axes, 'yticklabels'), color='#8b949e')

# --- row 3 left: magnitude spectrum ---
ax_sp = fig.add_subplot(gs[3, 0])
mask = (f_sp >= 20) & (f_sp <= 3000)
ax_sp.plot(f_sp[mask], S_x[mask], color='#58a6ff', lw=1.1, label='Input (200 Hz)')
ax_sp.plot(f_sp[mask], S_base[mask], color='#f85149', lw=1.0, alpha=0.85, label='Baseline output')
ax_sp.plot(f_sp[mask], S_enh[mask], color='#3fb950', lw=1.0, alpha=0.90, label='Enhanced output')
ax_sp.axvline(F0, color='#58a6ff', lw=0.7, ls=':', alpha=0.6)
ax_sp.axvline(F0/2, color='#3fb950', lw=0.7, ls=':', alpha=0.6)
ax_sp.text(F0 + 8, -5, '200 Hz', color='#58a6ff', fontsize=7)
ax_sp.text(F0/2 + 4, -5, '100 Hz\n(sub)', color='#3fb950', fontsize=7)
ax_sp.set_ylim(-110, 5)
ax_sp.set_title('Magnitude Spectrum — Input vs Output', color='#e6edf3', fontsize=10, pad=5)
style(ax_sp, xlabel='Frequency (Hz)', ylabel='Magnitude (dB)')
ax_sp.legend(fontsize=8, facecolor='#161b22', labelcolor='#e6edf3', edgecolor='#30363d')

# --- row 3 right: time-domain ---
ax_td = fig.add_subplot(gs[3, 1])
seg   = slice(int(0.06 * FS), int(0.12 * FS))
tv_ms = np.arange(seg.stop - seg.start) / FS * 1000
ax_td.plot(tv_ms, x[seg], color='#58a6ff', lw=1.1, label='Input (200 Hz)')
ax_td.plot(tv_ms, y_base[seg], color='#f85149', lw=0.9, alpha=0.85, label='Baseline (100 Hz sub)')
ax_td.plot(tv_ms, y_enh[seg], color='#3fb950', lw=0.9, alpha=0.90, label='Enhanced (100 Hz sub)')
ax_td.set_title('Time-Domain — Settled Region (2 cycles of subharmonic)', color='#e6edf3', fontsize=10, pad=5)
style(ax_td, xlabel='Time (ms)', ylabel='Amplitude (normalised)')
ax_td.legend(fontsize=8, facecolor='#161b22', labelcolor='#e6edf3', edgecolor='#30363d')

fig.suptitle(
    'Subharmonic Generator — Aliasing Comparison\n'
    'Blue dashed = fundamental (200 Hz)  |  '
    'Green dashed = synthesised subharmonic (100 Hz)  |  '
    'Red zone = aliased content',
    color='#e6edf3', fontsize=11, y=0.975)

out_path = 'figure21_subharmonic_spectrogram.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print(f"Saved → {out_path}")