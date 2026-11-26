import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

# -----------------------------------------------------------------------
# 1. PARAMETERS
# -----------------------------------------------------------------------
FS = 44100
DURATION = 1.0
t = np.linspace(0, DURATION, int(FS * DURATION), endpoint=False)

F_CARRIER = 100.0   # Hz
F_MOD = 4.0         # Hz
DRIVE = 1.5         # Drive level to push the DSC into saturation

G0 = 1.0            # Initial gain
KG = 0.7            # Envelope modulation factor for gain

# -----------------------------------------------------------------------
# 2. INPUT SIGNAL
# -----------------------------------------------------------------------
# Modulated sinusoidal input
# The amplitude swings from 0 to ~0.8, pushing the envelope to track this
envelope_signal = 0.5 * (1 - np.cos(2 * np.pi * F_MOD * t)) # ranges from 0 to 1
x_in = DRIVE * envelope_signal * np.sin(2 * np.pi * F_CARRIER * t)

# -----------------------------------------------------------------------
# 3. ENVELOPE FOLLOWER E(t)
# -----------------------------------------------------------------------
def envelope_follower(x, fs, cutoff_hz=50.0):
    """LP_50Hz(|x(t)|) as defined in Eq. 7a"""
    rectified = np.abs(x)
    sos = butter(2, cutoff_hz / (fs / 2.0), btype='low', output='sos')
    return sosfiltfilt(sos, rectified)

E_t = envelope_follower(x_in, FS)

# -----------------------------------------------------------------------
# 4. CONTINUOUS DSC FUNCTION (From Fig 8 text)
# -----------------------------------------------------------------------
def continuous_cubic_clip(u):
    """Continuous formulation of the cubic clipper (Eq. 9 inner)"""
    out = np.zeros_like(u)
    out[u <= -1] = -1.0
    m1 = (u > -1) & (u < 0)
    out[m1] = (4.0 / 3.0) * (u[m1] - u[m1] ** 3 / 3.0) - 0.5
    m2 = (u >= 0) & (u < 1)
    out[m2] = (4.0 / 3.0) * (u[m2] - u[m2] ** 3 / 3.0) + 0.5
    out[u >= 1] = 1.0
    return out

# -----------------------------------------------------------------------
# 5. STATIC AND ADAPTIVE MODELS
# -----------------------------------------------------------------------
# Static DSC (Eq. 9 + 10)
def static_dsc(x):
    u_static = np.where(x >= 0, x - 0.5, x + 0.5)
    return continuous_cubic_clip(u_static)

# Adaptive Gain g(t) (Eq. 12)
g_t = G0 * (1.0 + KG * E_t)

# Adaptive DSC (Eq. 11 + 9)
def adaptive_dsc(x, g):
    u_adaptive = np.where(x >= 0, g * x - 0.5, g * x + 0.5)
    return continuous_cubic_clip(u_adaptive)

y_static = static_dsc(x_in)
y_adaptive = adaptive_dsc(x_in, g_t)

# -----------------------------------------------------------------------
# 6. PLOTTING
# -----------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(12, 9))

# --- Top Panel: Input and Envelope ---
axes[0].plot(t, x_in, label='Input Signal', alpha=0.5, linewidth=1, color='steelblue')
axes[0].plot(t, E_t, label='Envelope', color='darkorange', linewidth=2)
axes[0].set_title('Input Signal and Envelope')
axes[0].set_ylabel('Amplitude')
axes[0].set_ylim(-1.1, 1.1)
axes[0].grid(True, linestyle='--', alpha=0.6)
axes[0].legend(loc='upper right', fontsize='small')

# --- Middle Panel: Time-Varying Gain ---
axes[1].plot(t, g_t, color='tab:blue')
axes[1].set_title(f'Time-Varying Gain (g0={G0}, kg={KG})')
axes[1].set_ylabel('Gain')
axes[1].grid(True, linestyle='--', alpha=0.6)
# Add text annotation for the gain range
axes[1].text(0.05, 0.9, f"Max Gain: {np.max(g_t):.2f}", transform=axes[1].transAxes, 
             fontsize=10, bbox=dict(facecolor='white', alpha=0.8))

# --- Bottom Panel: Output Comparison ---
# Note: Plotting a subset of time for visual clarity since 100Hz is dense
plot_slice = slice(0, int(FS * 0.2))  # Show first 0.2 seconds

axes[2].plot(t[plot_slice], x_in[plot_slice], label='Input', color='steelblue', 
             alpha=0.6, linestyle='--', linewidth=1.5)
axes[2].plot(t[plot_slice], y_static[plot_slice], label='Static Clipper', 
             color='darkorange', linewidth=1.5, alpha=0.9)
axes[2].plot(t[plot_slice], y_adaptive[plot_slice], label='Adaptive Clipper', 
             color='forestgreen', linewidth=1.5, alpha=0.9)

axes[2].set_title('Output Comparison')
axes[2].set_xlabel('Time (s)')
axes[2].set_ylabel('Amplitude')
axes[2].set_ylim(-1.1, 1.1)
axes[2].grid(True, linestyle='--', alpha=0.6)
axes[2].legend(loc='upper right', fontsize='small')

# Add labels to the plot to mimic the dense nature of the original
axes[2].text(0.01, 0.95, "Input", transform=axes[2].transAxes, color='steelblue', fontsize=8)
axes[2].text(0.01, 0.88, "Static", transform=axes[2].transAxes, color='darkorange', fontsize=8)
axes[2].text(0.01, 0.81, "Adaptive", transform=axes[2].transAxes, color='forestgreen', fontsize=8)


plt.tight_layout()
plt.show()