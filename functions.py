 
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


def build_chi_truncated_spectra_generator(data_tot, data_tot_RWA, chi_list, CHI_CONV, CONV, interval):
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



def prob_dist_trunc(data, data_RWA, chi_list, CHI_CONV, CONV, xlim_lower, xlim_upper, frame_index):
    """
    Plot the χ-truncated spectrum for a single frame (row).

    Parameters
    ----------
    data, data_RWA : ndarray
        WC and RWA data arrays.
    chi_list : 1D array
        List of χ values.
    CHI_CONV, CONV : floats
        Scaling factors for χ and Fourier transform.
    frame_index : int
        Index of the χ-truncated row to plot.
    """
    data_tf = data[:, -2] + 1j * data[:, -1]
    data_tf_RWA = data_RWA[:, -2] + 1j * data_RWA[:, -1]

    # Extract truncated CF up to this frame
    data_trunc = data_tf[:frame_index + 1]
    data_trunc_RWA = data_tf_RWA[:frame_index + 1]

    # Flip & combine along χ
    cf_combined = flip_and_combine_col(data_trunc)
    cf_combined_RWA = flip_and_combine_col(data_trunc_RWA)

    # Fourier transform
    f_raw, amps = fourier_transform(CHI_CONV, cf_combined, CONV)
    f_raw_RWA, amps_RWA = fourier_transform(CHI_CONV, cf_combined_RWA, CONV)

    # Plot
    print(f"Plotting χ-truncated spectrum for χ = {chi_list[frame_index]:.2f}")
    
    plot_FT(amps, f_raw, amps_RWA, f_raw_RWA, xlim_lower, xlim_upper)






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

    ax.set_xlim(min(freqs_list[0]), max(freqs_list[0]))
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
    return anim




def force_decay(last_col_re, last_col_im, last_col_re_RWA, last_col_im_RWA, total_chi_list, decay_vals, xlim_lower, xlim_upper):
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

    for decay_rate in decay_vals:
        # Decay rate (reference from last real value)
        
        decayed_re_list = []
        decayed_im_list = []
        decayed_re_RWA_list = []
        decayed_im_RWA_list = []
        decay_line_list = []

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
            decay_line_list.append(np.exp(-decay_rate * chi))

        decayed_re_list = np.array(decayed_re_list)
        decayed_im_list = np.array(decayed_im_list)
        decayed_re_RWA_list = np.array(decayed_re_RWA_list)
        decayed_im_RWA_list = np.array(decayed_im_RWA_list)

        total_decayed_re_list = np.concatenate([decayed_re_list[::-1], decayed_re_list])
        total_decayed_im_list = np.concatenate([-decayed_im_list[::-1], decayed_im_list])
        total_decayed_re_RWA_list = np.concatenate([decayed_re_RWA_list[::-1], decayed_re_RWA_list])
        total_decayed_im_RWA_list = np.concatenate([-decayed_im_RWA_list[::-1], decayed_im_RWA_list])
        total_decay_line_list = np.concatenate([decay_line_list[::-1], decay_line_list])

        total_decayed_list = total_decayed_re_list + 1j*total_decayed_im_list
        total_decayed_RWA_list = total_decayed_re_RWA_list + 1j*total_decayed_im_RWA_list

        freqs, amps = fourier_transform(CHI_CONV, total_decayed_list, CONV)
        freqs_RWA, amps_RWA = fourier_transform(CHI_CONV, total_decayed_RWA_list, CONV)

        #plot_FT(amps, freqs, amps_RWA, freqs_RWA, xlim_lower, xlim_upper)
        
        # plot CF
        mask = (total_chi_list >= xlim_lower) & (total_chi_list <= xlim_upper)
        chi_filtered = np.array(total_chi_list)[mask]
        real_filtered = np.array(total_decayed_re_RWA_list)[mask]
        real_t_filtered = np.array(total_decayed_re_list)[mask]
        imag_filtered = np.array(total_decayed_im_RWA_list)[mask]
        imag_t_filtered = np.array(total_decayed_im_list)[mask]
        decay_line = np.array(total_decay_line_list)[mask]

        # plt.figure(figsize=(16,4))
        # plt.plot(chi_filtered, real_filtered, '-', label="RWA", color='blue')
        # plt.plot(chi_filtered, real_t_filtered, '-', label="R(t)", color='orange')
        # plt.plot(chi_filtered, decay_line, label=f"decay:{decay_rate}")
        # plt.xlabel("chi")
        # plt.ylabel("CF real")
        # plt.title("CF using the WC-RCME")
        # plt.grid(True)
        # plt.legend()
        # plt.tight_layout()
        # plt.show()

        # plt.figure(figsize=(16,4))
        # plt.plot(chi_filtered, imag_filtered, '-', label="RWA", color='red')
        # plt.plot(chi_filtered, imag_t_filtered, '-', label="R(t)", color='orange')
        # plt.plot(chi_filtered, decay_line, label=f"decay:{decay_rate}")
        # plt.xlabel("chi")
        # plt.ylabel("CF imaginary")
        # plt.title("CF using WC-RCME")
        # plt.grid(True)
        # plt.legend()
        # plt.tight_layout()
        # plt.show()

        results[decay_rate] = {
            "re": np.array(decayed_re_list),
            "im": np.array(decayed_im_list),
            "re_RWA": np.array(decayed_re_RWA_list),
            "im_RWA": np.array(decayed_im_RWA_list),
            "freqs": np.array(freqs),
            "amps": np.array(amps)}

    return results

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



def animate_time_evolution(freqs, spectra, spectra_RWA, chi_list, interval=50): 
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

 