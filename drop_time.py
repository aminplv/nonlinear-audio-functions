import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter, hilbert

# --- 1. Parameters from Caption ---
a = 1.1
k = 0.3
B0 = 0.15
fs = 10000  # High sampling rate for accurate filtering
t = np.linspace(0, 1, fs, endpoint=False)

# --- 2. Generate Input Signal ---
# Creating an amplitude-modulated signal to simulate a temporal envelope
carrier_freq = 100 # Hz
modulation_freq = 2 # Hz
# Input signal x(t)
x = np.sin(2 * np.pi * carrier_freq * t) * (0.5 + 0.5 * np.sin(2 * np.pi * modulation_freq * t))

# --- 3. Filtering Functions ---
def butter_lowpass(cutoff, fs, order=2):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a_coeff = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a_coeff

def butter_highpass(cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a_coeff = butter(order, normal_cutoff, btype='high', analog=False)
    return b, a_coeff

# --- 4. Calculate Envelope E(t) ---
# E(t) = LP_50Hz(|x(t)|)
b_lp, a_lp = butter_lowpass(50, fs, order=2)
E_t = lfilter(b_lp, a_lp, np.abs(x))

# (Note: F(t) is not used in the Dynamic Dropout equation or B(t), so it's omitted here)

# --- 5. Calculate Dynamic Threshold B(t) ---
# B(t) = B0 * (1 + k * E(t))
B_t = B0 * (1 + k * E_t)

# --- 6. Calculate Dynamic Dropout Output ---
def dynamic_dropout(x, B, a):
    y = np.zeros_like(x)
    # Condition 1: x < -B(t)
    mask1 = x < -B
    y[mask1] = x[mask1] + B[mask1] - ((x[mask1] + B[mask1]) / a)**3
    
    # Condition 2: -B(t) <= x <= B(t)
    mask2 = (x >= -B) & (x <= B)
    y[mask2] = (x[mask2] / a)**3
    
    # Condition 3: x > B(t)
    mask3 = x > B
    y[mask3] = x[mask3] - B[mask3] + ((x[mask3] - B[mask3]) / a)**3
    return y

y_out = dynamic_dropout(x, B_t, a)

# --- 7. Plotting ---
fig, axes = plt.subplots(3, 1, figsize=(10, 10))

# Top Panel: Input Signal and Envelope
axes[0].plot(t, x, label='Input Signal', alpha=0.6, linewidth=0.8)
axes[0].plot(t, E_t, label='Envelope E(t)', color='orange', linewidth=2)
axes[0].set_title(f'Input Signal and Envelope (k={k})')
axes[0].set_ylabel('Amplitude')
axes[0].legend(loc='upper right', fontsize='small')
axes[0].grid(True)
axes[0].set_ylim(-1.1, 1.1)

# Middle Panel: Dynamic Threshold
axes[1].plot(t, B_t, color='tab:blue')
axes[1].set_title(f'Dynamic Threshold (B0={B0})')
axes[1].set_ylabel('Threshold')
axes[1].grid(True)
# Set y-limits slightly below min and above max to show variation clearly
axes[1].set_ylim(B0 - 0.02, B0 * (1 + k) + 0.02) 

# Bottom Panel: Input and Output Waveforms
axes[2].plot(t, x, label='Input', linestyle='--', color='tab:blue', alpha=0.5, linewidth=1)
axes[2].plot(t, y_out, label='Output', color='orange', linewidth=1.2)
axes[2].set_title(f'Dynamic Dropout Nonlinearity (a={a}, k={k})')
axes[2].set_xlabel('Time (s)')
axes[2].set_ylabel('Amplitude')
axes[2].legend(loc='upper right', fontsize='small')
axes[2].grid(True)
axes[2].set_ylim(-1.1, 1.1)

plt.tight_layout()
plt.show()