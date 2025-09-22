import numpy as np 

import matplotlib.pyplot as plt 

from matplotlib.animation import FuncAnimation 

from WC_functions import * 

import os 

 

 

# === Parameters === 

CHI_MAX = 25000 

CHI_CONV = 0.0005 

CONV = 0.188 

chi_list = np.arange(0, CHI_MAX * CHI_CONV, CHI_CONV) 

total_chi_list = np.concatenate([-chi_list[::-1], chi_list]) 

print('len chi list', len(chi_list)) 

 

# === Load combined files (skip first row) === 

data = np.loadtxt( 

    r"C:\Users\Imogen Strong\Downloads\Open Quantum systems\--init--.py\WC_RCME\wcf-files-local\wcf-files\ALL-WCF_M8_E8000.0_D200.0_w7900.0_a1.0_G10.0_WO220.0_T300.0_R1_t00.0_tf10.0_dt0.01_Xf25000_CHI_CONV0.0005.txt", 

    delimiter=" ", 

    skiprows=0 

) 

 

 

data_RWA = np.loadtxt( 

    r"C:\Users\Imogen Strong\Downloads\Open Quantum systems\--init--.py\WC_RCME\wcf-files-local\wcf-files\ALL-WCF-RWA_M8_E8000.0_D200.0_w7900.0_a1.0_G10.0_WO220.0_T300.0_R1_t00.0_tf10.0_dt0.01_Xf25000_CHI_CONV0.0005.txt", 

    delimiter=" ", 

    skiprows=0

) 

 

 

 

 

def flip_and_combine(data): 

    """ 

    data: 2D array of shape (n_rows, 2*n_chi) with alternating real/imag columns 

    Returns: 2D array of shape (2*n_rows, n_chi) with combined complex values 

    """ 
    n_rows, n_cols = data.shape 
    assert n_cols % 2 == 0, "Columns must be even (real/imag pairs)." 
    n_chi = n_cols // 2 

    # Preallocate output 
    out = np.zeros((2*n_rows, n_chi), dtype=complex) 


    for i in range(n_chi): 
        real_col = data[:, 2*i]      # even column 
        imag_col = data[:, 2*i+1]    # odd column 

        # Flip vertically 
        real_flipped = np.concatenate([real_col[::-1], real_col]) 
        imag_flipped = np.concatenate([-imag_col[::-1], imag_col]) 



        # Combine into complex and store 
        out[:, i] = real_flipped + 1j * imag_flipped 

 

    return out 

 


 

def flip_and_combine_col(cf_trunc): 

    """ 

    Flip along χ for a complex 1D array. 

    Real part: even reflection 

    Imag part: odd reflection 

    Example: [a+ib, c+id] -> [c- id, a- ib, a+ib, c+id] 

    """

    cf_trunc = np.asarray(cf_trunc, dtype=complex) 

    real_part = cf_trunc.real 
    imag_part = cf_trunc.imag 

    # Flip (χ axis) 
    real_flipped = np.concatenate([real_part[::-1], real_part]) 
    imag_flipped = np.concatenate([-imag_part[::-1], imag_part]) 
 
    return real_flipped + 1j * imag_flipped 

 

 

# Build arrays as before 

total_CF = flip_and_combine(data) 
total_CF_RWA = flip_and_combine(data_RWA) 



# Extract last two columns (real and imag parts) 
last_col_re = total_CF.real[:, -1]   # explicitly real part 
last_col_im = total_CF.imag[:, -1]   # explicitly imag part 
 

last_col_re_RWA = total_CF_RWA.real[:, -1] 
last_col_im_RWA = total_CF_RWA.imag[:, -1] 
 

# Stack with chi values 
total_last_cols = np.column_stack([last_col_re, last_col_im]) 
total_last_cols_RWA = np.column_stack([last_col_re_RWA, last_col_im_RWA]) 

 

 

def build_chi_truncated_spectra_generator(data_tot, data_tot_RWA, chi_list, CHI_CONV, CONV, interval=10):
    """
    Generator version: yields one (f_raw, amps, chi) per iteration instead of storing everything.
    """
    data_tf = data_tot[:, -2] + 1j * data_tot[:, -1]
    data_tf_RWA = data_tot_RWA[:, -2] + 1j * data_tot_RWA[:, -1]

    chi_list = chi_list[::interval]
    data_tf = data_tf[::interval]
    data_tf_RWA = data_tf_RWA[::interval]

    freqs_list = []
    amps_list = []
    freqs_RWA_list = []
    amps_RWA_list = []

    for j, chi in enumerate(chi_list):
        cf_trunc = data_tf[:j+1]
        cf_trunc_RWA = data_tf_RWA[:j+1]

        cf_combined = flip_and_combine_col(cf_trunc)
        cf_combined_RWA = flip_and_combine_col(cf_trunc_RWA)

        f_raw, amps = fourier_transform(CHI_CONV, cf_combined, CONV)
        f_raw_RWA, amps_RWA = fourier_transform(CHI_CONV, cf_combined_RWA, CONV)

        freqs_list.append(f_raw)
        freqs_RWA_list.append(f_raw_RWA)
        amps_list.append(amps)
        amps_RWA_list.append(amps_RWA)

    return freqs_list, amps_list, freqs_RWA_list, amps_RWA_list


freqs_list, amps_list, freqs_RWA_list, amps_RWA_list = build_chi_truncated_spectra_generator(data, data_RWA, chi_list, CHI_CONV, CONV, interval=10) 


def animate_chi(freqs_list, amps_list, freqs_RWA_list, amps_RWA_list, chi_list, interval=1):
    """
    Animate chi-truncated spectra (WC vs RWA) and their difference using lists of freqs/amps.
    Uses the same color scheme as plot_FT.
    Saves as GIF to avoid ffmpeg.

    Parameters
    ----------
    freqs_list : list of 1D arrays
        Frequency arrays for WC at each frame.
    amps_list : list of 1D arrays
        Amplitude arrays for WC at each frame.
    freqs_RWA_list : list of 1D arrays
        Frequency arrays for RWA at each frame.
    amps_RWA_list : list of 1D arrays
        Amplitude arrays for RWA at each frame.
    chi_list : 1D array
        Chi values corresponding to each frame.
    interval : int
        Animation frame interval in ms.
    save_path : str
        Path to save the GIF.
    """

    fig, ax = plt.subplots(figsize=(16, 4))

    line_WC, = ax.plot([], [], '.-', color='blue', label='WC')
    line_RWA, = ax.plot([], [], '.-', color='red', label='RWA')
    line_diff, = ax.plot([], [], '.-', color='orange', label='Difference')

    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(-25000, 25000)
    ax.grid(True)
    ax.legend()

    n_frames = len(freqs_list)

    # Precompute y-limits
    y_max = max(max(np.max(a) for a in amps_list),
                max(np.max(a) for a in amps_RWA_list)) * 1.1
    ax.set_ylim(0, y_max)

    def update(frame):
        f_wc = freqs_list[frame]
        a_wc = amps_list[frame]
        f_rwa = freqs_RWA_list[frame]
        a_rwa = amps_RWA_list[frame]

        line_WC.set_data(f_wc, a_wc)
        line_RWA.set_data(f_rwa, a_rwa)
        line_diff.set_data(f_wc, np.abs(a_wc - a_rwa))

        chi = chi_list[frame * interval] if len(chi_list) > interval else chi_list[frame]
        ax.set_title(f"Fourier Transform (up to χ ≈ {chi:.1f})")

        return line_WC, line_RWA, line_diff

    anim = FuncAnimation(fig, update, frames=n_frames, interval=interval, blit=True)
    plt.show()

    return anim

animate_chi(freqs_list, amps_list, freqs_RWA_list, amps_RWA_list, chi_list, interval=10)

def animate_FT(amps_list, amps_RWA_list, freqs_list, freqs_RWA_list, chi_list):
    """
    Create an animation of Fourier transforms evolving with χ.
    Uses the limited-frame generator version to reduce memory usage.
    Saves as a GIF (no ffmpeg required).
    """
    # Get all the precomputed FT lists

    fig, ax = plt.subplots(figsize=(10, 5))
    line_WC, = ax.plot([], [], lw=1.5, color='blue', label='WC')
    line_RWA, = ax.plot([], [], lw=1.5, color='red', label='RWA')

    ax.set_xlim(-1000, 1000)
    y_max = max(max(a) for a in amps_list) * 1.1
    ax.set_ylim(0, y_max)
    ax.set_xlabel("Frequency [scaled]")
    ax.set_ylabel("Amplitude")
    ax.grid(True)
    ax.legend()

    def update(frame):
        f_raw = freqs_list[frame]
        amps = amps_list[frame]
        f_raw_RWA = freqs_RWA_list[frame]
        amps_RWA = amps_RWA_list[frame]
        chi = chi_list[frame * 100] if len(chi_list) > 100 else chi_list[frame]  # account for downsampling
        line_WC.set_data(f_raw, amps)
        line_RWA.set_data(f_raw_RWA, amps_RWA)
        ax.set_title(f"FT at χ ≈ {chi:.1f}")
        return line_WC, line_RWA

    anim = FuncAnimation(fig, update, frames=len(freqs_list), interval=100, blit=True)
    plt.show()
    return anim

animate_FT(amps_list, amps_RWA_list, freqs_list, freqs_RWA_list, chi_list)

 
# def force_decay(last_col_re, last_col_im, last_col_re_RWA, last_col_im_RWA, total_chi_list, lim_list):
#     """
#     Apply exponential decay to input columns for each limit in lim_list.

#     Returns
#     -------
#     results : dict
#         Dictionary keyed by lim, each containing a dict with:
#             're', 'im', 're_RWA', 'im_RWA'
#     """
#     chi_last = total_chi_list[-1]
#     results = {}

#     for lim in lim_list:
#         # Decay rate (reference from last real value)
#         if lim ==0:
#             decay_rate = 0
        
#         else:
#             decay_rate = np.log(last_col_re[-1] / lim) / chi_last

#         decayed_re_list = []
#         decayed_im_list = []
#         decayed_re_RWA_list = []
#         decayed_im_RWA_list = []

#         # Apply exponential rescaling
#         for val_re, val_im, val_re_RWA, val_im_RWA, chi in zip(
#             last_col_re, last_col_im, last_col_re_RWA, last_col_im_RWA, total_chi_list
#         ):
#             val_re_decay = np.exp(-decay_rate * chi) * val_re
#             val_im_decay = np.exp(-decay_rate * chi) * val_im
#             val_re_RWA_decay = np.exp(-decay_rate * chi) * val_re_RWA
#             val_im_RWA_decay = np.exp(-decay_rate * chi) * val_im_RWA

#             decayed_re_list.append(val_re_decay)
#             decayed_im_list.append(val_im_decay)
#             decayed_re_RWA_list.append(val_re_RWA_decay)
#             decayed_im_RWA_list.append(val_im_RWA_decay)

#         decayed_re_list = np.array(decayed_re_list)
#         decayed_im_list = np.array(decayed_im_list)
#         decayed_re_RWA_list = np.array(decayed_re_RWA_list)
#         decayed_im_RWA_list = np.array(decayed_im_RWA_list)

#         total_decayed_re_list = np.concatenate([decayed_re_list[::-1], decayed_re_list])
#         total_decayed_im_list = np.concatenate([-decayed_im_list[::-1], decayed_im_list])
#         total_decayed_re_RWA_list = np.concatenate([decayed_re_RWA_list[::-1], decayed_re_RWA_list])
#         total_decayed_im_RWA_list = np.concatenate([-decayed_im_RWA_list[::-1], decayed_im_RWA_list])

#         total_decayed_list = total_decayed_re_list + 1j*total_decayed_im_list
#         total_decayed_RWA_list = total_decayed_re_RWA_list + 1j*total_decayed_im_RWA_list

#         freqs, amps = fourier_transform(CHI_CONV, total_decayed_list, CONV)
#         freqs_RWA, amps_RWA = fourier_transform(CHI_CONV, total_decayed_RWA_list, CONV)

#         plot_FT(amps, freqs, amps_RWA, freqs_RWA)


#         results[lim] = {
#             "re": np.array(decayed_re_list),
#             "im": np.array(decayed_im_list),
#             "re_RWA": np.array(decayed_re_RWA_list),
#             "im_RWA": np.array(decayed_im_RWA_list),
#         }

#     return total_decayed_list, total_decayed_RWA_list

def force_decay(last_col_re, last_col_im, last_col_re_RWA, last_col_im_RWA, total_chi_list, decay_vals):
    """
    Apply exponential decay to input columns for each limit in lim_list.
    Returns frequency and amplitude spectra for WC and RWA at each decay value.
    """
    chi_last = total_chi_list[-1]
    results = []

    for val in decay_vals:
        # Decay rate
        decay_rate = 0 if val == 0 else decay_rate == val

        decayed_re = np.exp(-decay_rate * total_chi_list) * last_col_re
        decayed_im = np.exp(-decay_rate * total_chi_list) * last_col_im
        decayed_re_RWA = np.exp(-decay_rate * total_chi_list) * last_col_re_RWA
        decayed_im_RWA = np.exp(-decay_rate * total_chi_list) * last_col_im_RWA

        total_decayed = np.concatenate([decayed_re[::-1], decayed_re]) + \
                        1j * np.concatenate([-decayed_im[::-1], decayed_im])
        total_decayed_RWA = np.concatenate([decayed_re_RWA[::-1], decayed_re_RWA]) + \
                            1j * np.concatenate([-decayed_im_RWA[::-1], decayed_im_RWA])

        freqs, amps = fourier_transform(CHI_CONV, total_decayed, CONV)
        freqs_RWA, amps_RWA = fourier_transform(CHI_CONV, total_decayed_RWA, CONV)

        results.append((freqs, amps, freqs_RWA, amps_RWA, decay_rate))

    return results

decay_vals = [0, 0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001]

decay_results = force_decay(last_col_re, last_col_im, last_col_re_RWA, last_col_im_RWA, total_chi_list, decay_vals)

def animate_decay(decay_results):
    """
    Animate Fourier transforms for different decay limits.
    decay_results is a list of tuples: (freqs, amps, freqs_RWA, amps_RWA, lim).
    """
    fig, ax = plt.subplots(figsize=(12, 5))

    line_WC, = ax.plot([], [], '.-', color='blue', label='WC')
    line_RWA, = ax.plot([], [], '.-', color='red', label='RWA')
    line_diff, = ax.plot([], [], '.-', color='orange', label='Difference')

    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(-7000, 12000)
    ax.grid(True)
    ax.legend()

    # Compute y limits from all spectra
    y_max = max(max(np.max(a) for _, a, _, _, _ in decay_results),
                max(np.max(a_rwa) for _, _, _, a_rwa, _ in decay_results)) * 1.1
    ax.set_ylim(0, y_max)

    def update(frame):
        f_wc, a_wc, f_rwa, a_rwa, lim = decay_results[frame]

        line_WC.set_data(f_wc, a_wc)
        line_RWA.set_data(f_rwa, a_rwa)
        line_diff.set_data(f_wc, np.abs(a_wc - a_rwa))

        ax.set_title(f"Fourier Transform with Decay Limit = {lim}")
        return line_WC, line_RWA, line_diff

    anim = FuncAnimation(fig, update, frames=len(decay_results), blit=True)
    plt.show()
    return anim

animate_decay(decay_results)


def animate_time_evolution(freqs, spectra, spectra_RWA, chi_list, interval=1):
    """
    Animate the time evolution of chi-truncated spectra.
    At each frame (time step), plot all chi-truncated spectra up to chi_max.

    Parameters
    ----------
    freqs : 1D array
        Frequency grid.
    spectra : array (n_time, n_chi, n_freqs)
        WC spectra.
    spectra_RWA : array (n_time, n_chi, n_freqs)
        RWA spectra.
    chi_list : 1D array
        List of chi values.
    interval : int
        Animation frame interval in ms.
    """
    n_time, n_chi, n_freqs = spectra.shape
    assert spectra_RWA.shape == spectra.shape

    fig, ax = plt.subplots(figsize=(10, 6))

    # One line per χ for WC and RWA
    lines_WC = [ax.plot([], [], '-', lw=1.2, alpha=0.6, color='blue', label='H(t)')[0] for _ in chi_list]
    lines_RWA = [ax.plot([], [], '-', lw=1.2, alpha=0.6, color='red', label='RWA')[0] for _ in chi_list]

    ax.set_xlabel("Frequency (scaled)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(freqs.min(), freqs.max())
    ax.set_ylim(0, max(np.nanmax(spectra), np.nanmax(spectra_RWA)) * 1.1)
    ax.grid(True)
    ax.set_title("Fourier Transform (time evolution)")
    # Legend (just show one blue & one red entry)
    ax.plot([], [], '-', lw=1.5, color='blue', label="WC")
    ax.plot([], [], '-', lw=1.5, color='red', label="RWA")
    ax.legend()

    def update(t):
        for j, chi in enumerate(chi_list):
            lines_WC[j].set_data(freqs, spectra[t, j, :])
            lines_RWA[j].set_data(freqs, spectra_RWA[t, j, :])
        ax.set_title(f"Fourier Transform (time step {t}, all χ curves)")
        return lines_WC + lines_RWA

    anim = FuncAnimation(fig, update, frames=n_time, interval=interval, blit=False)
    plt.show()
    return anim

#animate_time_evolution(freqs, spectra, spectra_RWA, chi_list, interval=50)
# last_col_re = data[:, -2]   # explicitly real part
# last_col_im = data[:, -1]   # explicitly imag part

# last_col_re_RWA = data_RWA[:, -1]
# last_col_im_RWA = data_RWA[:, -1]

# decayed_re_list, decayed_im_list, decayed_re_RWA_list, decayed_im_RWA_list = force_decay(last_col_re, last_col_im, last_col_re_RWA, last_col_im_RWA, chi_list, lim=1e-3)

# # get total lists
# total_decayed_re_list = np.concatenate([decayed_re_list[::-1], decayed_re_list])
# total_decayed_im_list = np.concatenate([-decayed_im_list[::-1], decayed_im_list])
# total_decayed_re_RWA_list = np.concatenate([decayed_re_RWA_list[::-1], decayed_re_RWA_list])
# total_decayed_im_RWA_list = np.concatenate([-decayed_im_RWA_list[::-1], decayed_im_RWA_list])


# decayed_total_last_cols = np.column_stack([decayed_re_list, decayed_im_list]) 
# decayed_total_last_cols_RWA = np.column_stack([decayed_re_RWA_list, decayed_im_RWA_list]) 


#decayed_freqs, decayed_spectra, decayed_spectra_RWA, _, _  = build_chi_truncated_spectra(decayed_total_last_cols, decayed_total_last_cols_RWA, chi_list, CHI_CONV, CONV, n_freqs=500) 

 
