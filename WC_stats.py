import numpy as np
import os
from WC_functions import *
# Initialize an empty list to store individual DataFrames

##### ----------------------- extract parameters from BASH ----------------------- #####

DCHI = float(os.environ['DCHI']) # counting field step size
CHI = int(os.environ['CHI'])
M = int(os.environ['M']) # Hilbert space dimension of RC

# time list for master equation
DT = float(os.environ['DT']) # time step
T0 = float(os.environ['T0']) # initial time
TF = float(os.environ['TF']) # final time

tlist = np.arange(T0, TF + DT, step=DT) # time list for master equation

# system Hamiltonian parameters
EPS = float(os.environ['EPS']) # energy splitting
DELTA = float(os.environ['DELTA']) # driving amplitude
OMEGA = float(os.environ['OMEGA']) # driving frequency

# bath parameters
ALPHA = float(os.environ['ALPHA']) # coupling strength
TEMPRATURE = float(os.environ['TEMPRATURE']) # temperature [K]
GAMMA = float(os.environ['GAMMA']) # spectral density width
W0 = float(os.environ['W0']) # speectral density location

# conversion factor for units
CONV = float(os.environ['CONV']) 

# initial state integer
# 1 for |g>, 2 for |e>, 3 for |+>, 4 for |->
INIT_STATE = int(os.environ['INIT_STATE']) # initial system state

CHI_MAX = int(os.environ['CHI_MAX']) # maximum counting field value


####---------------- main --------------------#####

### Do we want to do chi *= 0.01 to make the chi values small and non-integer?
Omega, llambda, gamma = map_param(ALPHA * CONV, W0* CONV, GAMMA* CONV)
e, g, plus, minus, X, Z, a, adag, A, I_S, I_RC, I_ES, X_ES, Z_ES, a_ES, adag_ES, A_ES = WC_variables(M)

if INIT_STATE==1:
    rho_S_0=g
elif INIT_STATE==2:
    rho_S_0=e
elif INIT_STATE==3:
    rho_S_0=plus
elif INIT_STATE==4:
    rho_S_0=minus

H_ES_t, e_val, e_vec = time_dependent_hamil(EPS, Omega, DELTA* CONV, OMEGA* CONV, llambda, M, t=0)
H_RC, H_rc, H_ES_mu, H_ES_eps = WC_Hamiltonians(Omega, llambda, EPS* CONV, OMEGA* CONV, DELTA* CONV, M)
rho_ES = generalised_initial_state(rho_S_0, 7.638 /TEMPRATURE, H_rc, e_val, e_vec, CHI)

L = WC_RCME(A_ES, gamma, H_ES_mu, 7.638 /TEMPRATURE, CHI) # Input eigenvalues into the master equation
result = mesolve(L, rho_ES, tlist, e_ops = [],
            options=qt.Options(atol=1e-9, rtol=1e-9, 
                                nsteps=10000000, 
                                progress_bar=True, store_states = True))


rho_chi_tf = result.states[-1] # choosing state at a particular time to add to the chi list, values of chi are evaluated at the same time
rho_t_list = result.states

CF_lists = []
CF_lists_RWA = []

for t, rho_t in zip(tlist, rho_t_list):
    H_ES_t, e_val, e_vec = time_dependent_hamil(EPS, Omega, DELTA* CONV, OMEGA* CONV, llambda, M, t)
    arg_t = (1j*CHI*H_ES_t).expm()@rho_t
    CF_t = arg_t.tr()
    CF_lists.append(CF_t)

    arg = (1j*CHI*H_ES_eps).expm()@rho_t
    CF = arg.tr()
    CF_lists_RWA.append(CF)


###################-------------------- save WCF-----------------------------####
folder = f"wcf-files/WCF_M{M}_E{EPS}_D{DELTA}_w{OMEGA}_a{ALPHA}_G{GAMMA}_WO{W0}_T{TEMPRATURE}_R{INIT_STATE}_t0{T0}_tf{TF}_dt{DT}"
file_name = f"{folder}/wcf_x{CHI}.npy"
# Ensure the folder exists
if not os.path.exists(folder):
    os.makedirs(folder)
# Save as .npy
np.save(file_name, CF)


####-------------------------------- save WCF RWA -------------------------------------####
folder = f"wcf-files/WCF-RWA_M{M}_E{EPS}_D{DELTA}_w{OMEGA}_a{ALPHA}_G{GAMMA}_WO{W0}_T{TEMPRATURE}_R{INIT_STATE}_t0{T0}_tf{TF}_dt{DT}"
file_name = f"{folder}/wcf_x{CHI}.npy"
# Ensure the folder exists
if not os.path.exists(folder):
    os.makedirs(folder)
# Save as .npy
np.save(file_name, CF_t)

 
print(f"WCFs saved to {file_name}")


##### ----------------------- combine for WCF ----------------------- #####

# Define folder name to grab files from
folder = f"wcf-files/WCF_M{M}_E{EPS}_D{DELTA}_w{OMEGA}_a{ALPHA}_G{GAMMA}_WO{W0}_T{TEMPRATURE}_R{INIT_STATE}_t0{T0}_tf{TF}_dt{DT}"
# List of file names to extract data from
file_names = [f"{folder}/wcf_x{m}.npy" for m in range(0, CHI_MAX)]

# Output file where the combines data 
output_file = f"wcf-files/ALL-WCF_M{M}_E{EPS}_D{DELTA}_w{OMEGA}_a{ALPHA}_G{GAMMA}_WO{W0}_T{TEMPRATURE}_R{INIT_STATE}_t0{T0}_tf{TF}_dt{DT}_Xf{CHI_MAX}.txt"

# Open the output file in write mode
with open(output_file, 'w') as f_out:
    print('file opened')
    # Loop through each file
    for file_name in file_names:
        if os.path.exists(file_name):
            # Load the complex number from the .npy file
            complex_number = np.load(file_name)  # Assumes the file contains a single complex number

            # Check if it's indeed a complex number (optional but useful for error handling)
            if np.iscomplexobj(complex_number):
                real, imag = complex_number.real, complex_number.imag  # Extract real and imaginary parts
                print(file_name, real, imag)
                f_out.write(f"{real}\t{imag}\n")  # Write the complex number parts to the output file
        else:
            print(f"File {file_name} does not exist. Skipping.")
print(f"All data has been successfully combined into {output_file}.")



##### ----------------------- combine for WCF-RWA ----------------------- #####

# Define folder name to grab files from
folder = f"wcf-files/WCF-RWA_M{M}_E{EPS}_D{DELTA}_w{OMEGA}_a{ALPHA}_G{GAMMA}_WO{W0}_T{TEMPRATURE}_R{INIT_STATE}_t0{T0}_tf{TF}_dt{DT}"
# List of file names to extract data from
file_names = [f"{folder}/wcf_x{m}.npy" for m in range(0, CHI_MAX)]

# Output file where the combines data 
output_file = f"wcf-files/ALL-WCF-RWA_M{M}_E{EPS}_D{DELTA}_w{OMEGA}_a{ALPHA}_G{GAMMA}_WO{W0}_T{TEMPRATURE}_R{INIT_STATE}_t0{T0}_tf{TF}_dt{DT}_Xf{CHI_MAX}.txt"


# Open the output file in write mode
with open(output_file, 'w') as f_out:
    print('file opened')
    # Loop through each file
    for file_name in file_names:
        if os.path.exists(file_name):
            # Load the complex number from the .npy file
            complex_number = np.load(file_name)  # Assumes the file contains a single complex number

            # Check if it's indeed a complex number (optional but useful for error handling)
            if np.iscomplexobj(complex_number):
                real, imag = complex_number.real, complex_number.imag  # Extract real and imaginary parts
                print(file_name, real, imag)
                f_out.write(f"{real}\t{imag}\n")  # Write the complex number parts to the output file
        else:
            print(f"File {file_name} does not exist. Skipping.")
print(f"All data has been successfully combined into {output_file}.")



