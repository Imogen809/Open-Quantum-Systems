import numpy as np 
from WC_functions import * 
import os 
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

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

 

# Path to your folder 
save_dir = r"C:\Users\Imogen Strong\Downloads\Open Quantum systems\--init--.py\WC_RCME\wcf-files-local\wcf-files" 

# Make sure directory exists 
os.makedirs(save_dir, exist_ok=True) 

# # Save full paths 
# np.savetxt(os.path.join(save_dir, "last_cols.txt"), 
#            total_last_cols, delimiter="\t", header="chi\tRe\tIm", comments='') 


# np.savetxt(os.path.join(save_dir, "last_cols_RWA.txt"), 
#            total_last_cols_RWA, delimiter="\t", header="chi\tRe\tIm", comments='') 


def build_chi_truncated_spectra_generator(data_tot, data_tot_RWA, chi_list, CHI_CONV, CONV):
    """
    Generator version: yields one (f_raw, amps, chi) per iteration instead of storing everything.
    """
    data_tf = data_tot[:, -2] + 1j * data_tot[:, -1]
    data_tf_RWA = data_tot_RWA[:, -2] + 1j * data_tot_RWA[:, -1]

    for j, chi in enumerate(chi_list):
        cf_trunc = data_tf[:j+1]
        cf_trunc_RWA = data_tf_RWA[:j+1]

        cf_combined = flip_and_combine_col(cf_trunc)
        cf_combined_RWA = flip_and_combine_col(cf_trunc_RWA)

        f_raw, amps = fourier_transform(CHI_CONV, cf_combined, CONV)
        f_raw_RWA, amps_RWA = fourier_transform(CHI_CONV, cf_combined_RWA, CONV)

        yield f_raw, amps, f_raw_RWA, amps_RWA, chi

def prob_dist_trunc(data, data_RWA, chi_list, CHI_CONV, CONV, frame=100):
    data_tf = data[:, -2] + 1j * data[:, -1]
    data_tf_RWA = data_RWA[:, -2] + 1j * data_RWA[:, -1]

    data_trunc = data_tf[frame]
    data_trunc_RWA = data_tf_RWA[frame]

    f_raw, amps = fourier_transform(CHI_CONV, data_trunc, CONV)
    f_raw_RWA, amps_RWA = fourier_transform(CHI_CONV, data_trunc_RWA, CONV)

    plot_FT(f_raw, amps)
    plot_FT(f_raw_RWA, amps_RWA)

prob_dist_trunc(data, data_RWA, chi_list, CHI_CONV, CONV, frame=100)

def animate_FT(data, data_RWA, chi_list, CHI_CONV, CONV, save_path="FT_animation.gif"):
    """
    Create an animation of Fourier transforms evolving with χ using a generator.
    No large arrays are stored in memory.
    Saves as a GIF (no ffmpeg required).
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    line, = ax.plot([], [], lw=1.5)

    # Predefine frequency limits based on first FT
    gen = build_chi_truncated_spectra_generator(data, data_RWA, chi_list, CHI_CONV, CONV)
    f_raw, amps, _, _, chi0 = next(gen)

    ax.set_xlim(min(f_raw), max(f_raw))
    ax.set_ylim(0, max(amps) * 1.1)
    ax.set_xlabel("Frequency [scaled]")
    ax.set_ylabel("Amplitude")
    ax.grid(True)

    # Rebuild generator (since one frame was consumed above)
    gen = build_chi_truncated_spectra_generator(data, data_RWA, chi_list, CHI_CONV, CONV)

    def update(frame):
        f_raw, amps, _, _, chi = next(gen)
        line.set_data(f_raw, amps)
        ax.set_title(f"FT at χ = {chi:.4f}")
        return line,

    # Build animation
    anim = FuncAnimation(fig, update, frames=len(chi_list), interval=50, blit=True)

    # Save as GIF using Pillow
    writer = PillowWriter(fps=20)
    anim.save(save_path, writer=writer)
    print(f"GIF animation saved to {save_path}")

    plt.close(fig)
    return anim

animate_FT(data[::100], data_RWA[::100], chi_list[::100], CHI_CONV, CONV)
 
def force_decay(last_col_re, last_col_im, last_col_re_RWA, last_col_im_RWA, total_chi_list, lim_list):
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

        plot_FT(freqs, amps)
        plot_FT(freqs_RWA, amps_RWA)


        results[lim] = {
            "re": np.array(decayed_re_list),
            "im": np.array(decayed_im_list),
            "re_RWA": np.array(decayed_re_RWA_list),
            "im_RWA": np.array(decayed_im_RWA_list),
        }

    return results

lims = [1e-2, 1e-3, 1e-4]

decayed_results = force_decay(
    last_col_re, last_col_im, last_col_re_RWA, last_col_im_RWA, total_chi_list, lims
)

last_cols = np.column_stack([last_col_re, last_col_im])
last_cols_RWA = np.column_stack([last_col_re_RWA, last_col_im_RWA])

def animate_chi(freqs, spectra, spectra_RWA, chi_list, interval=50): 

    # Use constrained_layout for cleaner spacing 
    fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True) 
    line_RWA, = axs[0].plot([], [], '-', label="RWA", lw=1.8) 
    line_WC,  = axs[0].plot([], [], '-', label="WC",  lw=1.8) 
    line_diff, = axs[1].plot([], [], '-', label="difference", lw=1.8) 

    axs[0].set_xlabel("Frequency (scaled)") 
    axs[0].set_ylabel("Amplitude") 
    axs[0].grid(True)
    axs[0].set_xlim(-300, 300) 
    axs[1].set_xlabel("Frequency (scaled)") 
    axs[1].set_ylabel("Amplitude Difference") 
    axs[1].grid(True) 
    axs[1].set_xlim(-300, 300) 
    print('axes made') 

 

    # --- slicing helpers depending on dimensionality--- 

    n_chi, n_freqs = spectra.shape 
    assert spectra_RWA.shape == spectra.shape 

    def get_slice(j): 
        return spectra[j, :], spectra_RWA[j, :] 
    
    n_frames = min(n_chi, len(chi_list)) 
    y_max = max(np.nanmax(spectra), np.nanmax(spectra_RWA)) 

    # # --- set axes --- 
    axs[0].set_ylim(0, 100) 
    axs[1].set_ylim(0, 100) 
    # leg = axs[0].legend() 

    # --- animator--- 
    def update(j): 
        y_wc, y_rwa = get_slice(j) 
        line_WC.set_data(freqs,  y_wc) 
        line_RWA.set_data(freqs, y_rwa) 
        line_diff.set_data(freqs, np.abs(y_wc - y_rwa)) 
        axs[0].set_title(f"Fourier Transform (up to χ = {chi_list[j]:.4f})") 
        return line_WC, line_RWA 

    anim = FuncAnimation(fig, update, frames=n_frames, interval=50, blit=False) 
    plt.show() 
    return anim 

 

#animate_chi(freqs, spectra, spectra_RWA, total_chi_list, interval=50) 

 
def animate_chi_generator(data, data_RWA, chi_list, CHI_CONV, CONV, save_path="chi_animation.mp4", interval=50):
    """
    Memory-efficient animation of WC vs RWA Fourier spectra and their difference.
    Uses a generator, so no giant arrays are stored.

    Parameters
    ----------
    data : ndarray
        WC data array.
    data_RWA : ndarray
        RWA data array.
    chi_list : 1D array
        χ values.
    CHI_CONV, CONV : float
        Fourier transform scaling factors.
    save_path : str
        Path for saving the mp4.
    interval : int
        Delay between frames in ms.
    """
    fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Plot placeholders
    line_RWA, = axs[0].plot([], [], '-', label="RWA", lw=1.8)
    line_WC,  = axs[0].plot([], [], '-', label="WC",  lw=1.8)
    line_diff, = axs[1].plot([], [], '-', label="difference", lw=1.8)

    # Set axis labels and grids
    axs[0].set_ylabel("Amplitude")
    axs[0].grid(True)
    axs[1].set_xlabel("Frequency (scaled)")
    axs[1].set_ylabel("Amplitude Difference")
    axs[1].grid(True)

    # --- Peek at first spectrum to fix x/y limits ---
    gen = build_chi_truncated_spectra_generator(data, data_RWA, chi_list, CHI_CONV, CONV)
    f_raw, amps, f_raw_RWA, amps_RWA, chi0 = next(gen)

    axs[0].set_xlim(min(f_raw), max(f_raw))
    ymax = max(np.max(np.abs(amps)), np.max(np.abs(amps_RWA)))
    axs[0].set_ylim(0, ymax * 1.1)
    axs[1].set_xlim(min(f_raw), max(f_raw))
    axs[1].set_ylim(0, ymax * 1.1)

    # Rebuild generator (since we consumed one frame above)
    gen = build_chi_truncated_spectra_generator(data, data_RWA, chi_list, CHI_CONV, CONV)

    # --- Frame update function ---
    def update(frame):
        f_raw, amps, f_raw_RWA, amps_RWA, chi = next(gen)
        line_WC.set_data(f_raw, amps)
        line_RWA.set_data(f_raw_RWA, amps_RWA)
        line_diff.set_data(f_raw, np.abs(amps - amps_RWA))
        axs[0].set_title(f"Fourier Transform (up to χ = {chi:.4f})")
        return line_WC, line_RWA, line_diff

    # --- Build animation ---
    anim = FuncAnimation(fig, update, frames=len(chi_list), interval=interval, blit=False)

    # Save as MP4
    writer = FFMpegWriter(fps=20, bitrate=1800)
    anim.save(save_path, writer=writer)
    print(f"Animation saved to {save_path}")

    plt.close(fig)
    return anim

#animate_chi_generator(data, data_RWA, chi_list, CHI_CONV, CONV, save_path="chi_animation.mp4", interval=50) 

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

    lines_WC = [ax.plot([], [], '-', lw=1.2, alpha=0.6, color='blue')[0] for _ in chi_list] 

    lines_RWA = [ax.plot([], [], '-', lw=1.2, alpha=0.6, color='red')[0] for _ in chi_list] 

 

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