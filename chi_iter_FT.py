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
    r"C:\Users\Imogen Strong\Downloads\Open Quantum systems\--init--.py\WC_RCME\wcf-files-local\wcf-files\ALL-WCF_M8_E1000.0_D200.0_w900.0_a1.0_G10.0_WO220.0_T300.0_R1_t00.0_tf10.0_dt0.01_Xf25000_CHI_CONV0.0005.txt",
    delimiter=" ",
    skiprows=0
)


data_RWA = np.loadtxt(
    r"C:\Users\Imogen Strong\Downloads\Open Quantum systems\--init--.py\WC_RCME\wcf-files-local\wcf-files\ALL-WCF-RWA_M8_E1000.0_D200.0_w900.0_a1.0_G10.0_WO220.0_T300.0_R1_t00.0_tf10.0_dt0.01_Xf25000_CHI_CONV0.0005.txt",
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

# Find dimensions
n_rows, n_time = total_CF.shape

# middle 50 rows
mid_row = n_rows // 2
row_slice = slice(mid_row - 200, mid_row + 200)  # 50 rows centered at middle

# Extract last two columns (real and imag parts)
last_col_re = total_CF.real[:, -1]   # explicitly real part
last_col_im = total_CF.imag[:, -1]   # explicitly imag part

last_col_re_RWA = total_CF_RWA.real[:, -1]
last_col_im_RWA = total_CF_RWA.imag[:, -1]

last_col_real = data[:, -2]

plot_CF(last_col_re_RWA, last_col_im_RWA, last_col_re, last_col_im, total_chi_list, xlim_lower=-100, xlim_upper=100)

# Stack with chi values
total_last_cols = np.column_stack([last_col_re, last_col_im])
total_last_cols_RWA = np.column_stack([last_col_re_RWA, last_col_im_RWA])


# Path to your folder
save_dir = r"C:\Users\Imogen Strong\Downloads\Open Quantum systems\--init--.py\WC_RCME\wcf-files-local\wcf-files"

# Make sure directory exists
os.makedirs(save_dir, exist_ok=True)

# # Save full path
np.savetxt(os.path.join(save_dir, "last_cols.txt"),
           total_last_cols, delimiter="\t", header="chi\tRe\tIm", comments='')

np.savetxt(os.path.join(save_dir, "last_cols_RWA.txt"),
           total_last_cols_RWA, delimiter="\t", header="chi\tRe\tIm", comments='')


def build_chi_truncated_spectra(data_tot, data_tot_RWA, chi_list, CHI_CONV, CONV, n_freqs):
    """
    Build χ-truncated spectra by Fourier transforming along the time axis (columns = χ, rows = time).

    Returns
    -------
    freqs : 1D array
        Common frequency grid.
    spectra : 2D array (n_chi, n_freqs)
        WC spectra.
    spectra_RWA : 2D array (n_chi, n_freqs)
        RWA spectra.
    CF_tot : 1D array (last computed WC CF, for reference)
    CF_RWA_tot : 1D array (last computed RWA CF, for reference)
    """
    n_chi, n_time = data_tot.shape
    assert n_chi == len(chi_list), "chi_list length must match number of rows in data_tot"

    # Fixed frequency grid (same for all χ)
    freqs = np.linspace(-1000, 1000, n_freqs)

    data_tf = data_tot[:, -2] + 1j * data_tot[:, -1]
    data_tf_RWA = data_tot_RWA[:, -2] + 1j * data_tot_RWA[:, -1]

    # Preallocate arrays
    spectra = np.zeros((n_chi, n_freqs))
    spectra_RWA = np.zeros((n_chi, n_freqs))

    for j, chi in enumerate(chi_list):
        # Truncate
        cf_trunc = data_tf[:j+1]
        cf_trunc_RWA = data_tf_RWA[:j+1]

        # Flip and combine
        cf_combined = flip_and_combine_col(cf_trunc)
        cf_combined_RWA = flip_and_combine_col(cf_trunc_RWA)

        # Fourier transform
        f_raw, amps = fourier_transform(CHI_CONV, cf_combined, CONV)
        f_raw_RWA, amps_RWA = fourier_transform(CHI_CONV, cf_combined_RWA, CONV)

        # Interpolate with zero padding outside f_raw range
        spectra[j, :] = np.interp(freqs, f_raw, amps, left=0, right=0)
        spectra_RWA[j, :] = np.interp(freqs, f_raw_RWA, amps_RWA, left=0, right=0)

    return freqs, spectra, spectra_RWA, cf_combined, cf_combined_RWA


 
#freqs, spectra, spectra_RWA, CF_tot, CF_RWA_tot  = build_chi_truncated_spectra(data, data_RWA, chi_list, CHI_CONV, CONV, n_freqs=len(total_chi_list))


def force_decay(last_col_re, last_col_im, last_col_re_RWA, last_col_im_RWA, total_chi_list, lim_list, xlim_lower, xlim_upper):
    """
    Apply exponential decay to input columns for each limit in lim_list.

    Returns
    -------
    results : dict
        Dictionary keyed by lim, each containing a dict with:
            're', 'im', 're_RWA', 'im_RWA'
    """
    chi_last = total_chi_list[-1]
    results = {}

    for lim in lim_list:
        # Decay rate (reference from last real value)
        if lim ==0:
            decay_rate = 0
        
        else:
            decay_rate = np.log(last_col_re[-1] / lim) / chi_last

        decayed_re_list = []
        decayed_im_list = []
        decayed_re_RWA_list = []
        decayed_im_RWA_list = []

        # Apply exponential rescaling
        for val_re, val_im, val_re_RWA, val_im_RWA, chi in zip(
            last_col_re, last_col_im, last_col_re_RWA, last_col_im_RWA, total_chi_list
        ):
            val_re_decay = np.exp(-decay_rate * chi) * val_re
            val_im_decay = np.exp(-decay_rate * chi) * val_im
            val_re_RWA_decay = np.exp(-decay_rate * chi) * val_re_RWA
            val_im_RWA_decay = np.exp(-decay_rate * chi) * val_im_RWA

            decayed_re_list.append(val_re_decay)
            decayed_im_list.append(val_im_decay)
            decayed_re_RWA_list.append(val_re_RWA_decay)
            decayed_im_RWA_list.append(val_im_RWA_decay)

        decayed_re_list = np.array(decayed_re_list)
        decayed_im_list = np.array(decayed_im_list)
        decayed_re_RWA_list = np.array(decayed_re_RWA_list)
        decayed_im_RWA_list = np.array(decayed_im_RWA_list)

        total_decayed_re_list = np.concatenate([decayed_re_list[::-1], decayed_re_list])
        total_decayed_im_list = np.concatenate([-decayed_im_list[::-1], decayed_im_list])
        total_decayed_re_RWA_list = np.concatenate([decayed_re_RWA_list[::-1], decayed_re_RWA_list])
        total_decayed_im_RWA_list = np.concatenate([-decayed_im_RWA_list[::-1], decayed_im_RWA_list])

        total_decayed_list = total_decayed_re_list + 1j*total_decayed_im_list
        total_decayed_RWA_list = total_decayed_re_RWA_list + 1j*total_decayed_im_RWA_list

        freqs, amps = fourier_transform(CHI_CONV, total_decayed_list, CONV)
        freqs_RWA, amps_RWA = fourier_transform(CHI_CONV, total_decayed_RWA_list, CONV)

        plot_FT(amps, freqs, amps_RWA, freqs_RWA, xlim_lower, xlim_upper)
        plot_CF(total_decayed_re_list, total_decayed_im_list, total_decayed_re_RWA_list, total_decayed_im_RWA_list, total_chi_list, xlim_lower, xlim_upper)


        results[lim] = {
            "re": np.array(decayed_re_list),
            "im": np.array(decayed_im_list),
            "re_RWA": np.array(decayed_re_RWA_list),
            "im_RWA": np.array(decayed_im_RWA_list),
        }

    return results

def animate_chi(freqs, spectra, spectra_RWA, total_chi_list, interval=50, step=100):
    """
    Animate the chi-truncated spectra but only update every `step` frames.
    """
    fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    line_RWA, = axs[0].plot([], [], '-', label="RWA", lw=1.8)
    line_WC,  = axs[0].plot([], [], '-', label="WC",  lw=1.8)
    line_diff, = axs[1].plot([], [], '-', label="difference", lw=1.8)

    axs[0].set_xlabel("Frequency (scaled)")
    axs[0].set_ylabel("Amplitude")
    axs[0].grid(True)
    axs[0].set_xlim(-250, 250)

    axs[1].set_xlabel("Frequency (scaled)")
    axs[1].set_ylabel("Amplitude Difference")
    axs[1].grid(True)
    axs[1].set_xlim(-250, 250)

    # --- slicing helpers ---
    n_freqs, n_chi = spectra.shape
    assert spectra_RWA.shape == spectra.shape

    def get_slice(j):
        return spectra[j, :], spectra_RWA[j, :]

    # frames to animate (every `step`)
    frames_to_show = range(0, min(n_chi, len(total_chi_list)), step)

    # --- set axes limits ---
    axs[0].set_ylim(0, 200)
    axs[1].set_ylim(0, 10)

    def update(j):
        y_wc, y_rwa = get_slice(j)
        line_WC.set_data(freqs, y_wc)
        line_RWA.set_data(freqs, y_rwa)
        line_diff.set_data(freqs, np.abs(y_wc - y_rwa))
        axs[0].set_title(f"Fourier Transform (up to χ = {chi_list[j]:.4f})")
        return line_WC, line_RWA, line_diff

    anim = FuncAnimation(fig, update, frames=frames_to_show, interval=interval, blit=False)
    plt.show()
    return anim


#animate_chi(freqs, spectra, spectra_RWA, total_chi_list, interval=50, step=100)


def animate_time_evolution(freqs, spectra, spectra_RWA, chi_list, interval=50):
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


# take small slice to see what chi_step can be i.e the max increment that means that the CF is still well resolved 
# chi_list = np.arange(0, CHI_MAX * CHI_CONV + CHI_CONV, CHI_CONV)


# slice_chi_list = total_chi_list[row_slice]
# plot_CF(mid_vals_re, mid_vals_im, mid_vals_re_RWA, mid_vals_im_RWA, slice_chi_list)

# print(len(total_chi_list))
# print(len(last_col_im))




#=============


# def mean_work(total_CF, total_CF_RWA, total_chi_list, amps, freqs, amps_RWA, freqs_RWA):

#     # arg for work we want to take the value of the CF at chi = chi_delta, so at a small value of chi, so here we take the first val of chi and the last val of time
#     # i want to get the mean work for the final val of time and for 
#     mean = []
#     mean_RWA = []

#     n_rows = total_CF.shape[0]
#     small_chi = n_rows//2 +1
#     chi_step = total_chi_list[small_chi]

#     for j, chi in enumerate(total_chi_list):
#         amp = amps[j]
#         amp_RWA = amps_RWA[j]
#         area = np.trapz(np.abs(amps), freqs, axis=0)   # shape (N_chi,)
#         area_RWA = np.trapz(np.abs(amps_RWA), freqs_RWA, axis=0)   # shape (N_chi,)

#         prob = amp/area
#         prob_RWA = amp_RWA/area_RWA
#         mean_val = prob*(total_CF[small_chi] / chi_step) # taking small val of chi at final time () is the work val , but i want to take the val that corresponds to the jth val of amps
#         mean_RWA_val= prob_RWA*(total_CF_RWA[small_chi] / chi_step)

#         mean.append(mean_val)
#         mean_RWA.append(mean_RWA_val)

#     return mean, mean_RWA

# mean, mean_RWA = mean_work(total_CF[row_slice], total_CF_RWA[row_slice], total_chi_list[row_slice], amps[row_slice], freqs[row_slice], amps_RWA[row_slice], freqs_RWA[row_slice])
# # this is still calculating the first moment to get mean work, what we need to do is to maybe use the tr(rho*M) to get work then mulitply by prob? also this needs to be done with time and not chi
# plt.figure(figsize=(16,4))   # wider figure
# plt.plot(total_chi_list[row_slice], mean, '-', label="mean work", color='red')
# plt.plot(total_chi_list[row_slice], mean_RWA, '-', label="mean work RWA", color='orange')
# plt.xlabel("chi")
# plt.ylabel("Mean Work")
# plt.title("Mean Work")
# plt.grid(True)
# plt.legend()
# plt.tight_layout()
# plt.show()

# def animate_chi(freqs, spectra, spectra_RWA, chi_list, interval=50):
#     """
#     Animate the time evolution of chi-truncated spectra.
#     At each frame (time step), plot all chi-truncated spectra up to chi_max.
    
#     Parameters
#     ----------
#     freqs : 1D array
#         Frequency grid.
#     spectra : 3D array (n_time, n_chi, n_freqs)
#         WC spectra.
#     spectra_RWA : 3D array (n_time, n_chi, n_freqs)
#         RWA spectra.
#     chi_list : 1D array
#         List of chi values.
#     interval : int
#         Animation frame interval in ms.
#     """
#     # Use constrained_layout for cleaner spacing
 
#     fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
#     line_RWA, = axs[0].plot([], [], '-', label="RWA", lw=1.8)
#     line_WC,  = axs[0].plot([], [], '-', label="WC",  lw=1.8)
#     line_diff, = axs[1].plot([], [], '-', label="difference", lw=1.8)
#     axs[0].set_xlabel("Frequency (scaled)")
#     axs[0].set_ylabel("Amplitude")
#     axs[0].grid(True)
#     axs[0].set_xlim(-250, 250)

#     axs[1].set_xlabel("Frequency (scaled)")
#     axs[1].set_ylabel("Amplitude Difference")
#     axs[1].grid(True)
#     axs[1].set_xlim(-250, 250)
#     print('axes made')

#     # --- slicing helpers depending on dimensionality---
#     n_chi, n_freqs = spectra.shape
#     assert spectra_RWA.shape == spectra.shape
#     def get_slice(j):
#         return spectra[j, :], spectra_RWA[j, :]
#     n_frames = min(n_chi, len(chi_list))
#     y_max = max(np.nanmax(spectra), np.nanmax(spectra_RWA))

#     # # --- set axes ---
#     axs[0].set_ylim(0, 200)
#     axs[1].set_ylim(0, 10)
#     # leg = axs[0].legend()

#     # --- animator---
#     def update(j):
#         y_wc, y_rwa = get_slice(j)
#         line_WC.set_data(freqs,  y_wc)
#         line_RWA.set_data(freqs, y_rwa)
#         line_diff.set_data(freqs, np.abs(y_wc - y_rwa))
#         axs[0].set_title(f"Fourier Transform (up to χ = {chi_list[j]:.4f})")
#         return line_WC, line_RWA

#     anim = FuncAnimation(fig, update, frames=n_frames, interval=50, blit=False)
#     plt.show()
#     return anim