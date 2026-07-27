import pathlib
import sys
from scipy.stats import norm
import numpy as np
import itertools as it
import pickle
import math

sys.path.insert(1, "lattice-estimator")
from math import log
from estimator import *

from estimator import *
from estimator.lwe_parameters import LWEParameters
from estimator.nd import NoiseDistribution


class Parameter:
    def __init__(self, N, k, n, l_bsk, beta_bsk, l_ksk, beta_ksk, lwe_std, glwe_std, operations_to_be_performed_before_bootstrap, max_noise_var, ms_compensated, ks_compensated, br_compensated, lookups, q, max_p_power):
        self.q = q
        self.N = N
        self.n = n
        self.k = k
        self.l_bsk = l_bsk
        self.l_ksk = l_ksk
        self.beta_bsk = beta_bsk
        self.beta_ksk = beta_ksk
        self.lwe_std = lwe_std
        self.glwe_std = glwe_std
        self.ms_compensated = ms_compensated
        self.ks_compensated = ks_compensated
        self.br_compensated = br_compensated
        self.lookups = lookups
        self.operations_to_be_performed_before_bootstrap = operations_to_be_performed_before_bootstrap
        self.max_noise_var = max_noise_var
        self.cost = est_cost(N = N, n = n, k = k, l = l_bsk, lookups = lookups)/10**6
        self.noise_ms = get_ms_noise(polynomial_size = N, lwe_dimension = n, ms_compensated = ms_compensated, lookups = lookups)
        self.noise_ksk = get_ksk_noise(polynomial_size = N, glwe_dimension = k, ksk_level = l_ksk, ksk_base = beta_ksk, e_lwe = lwe_std, ks_compensated = ks_compensated)
        self.noise_bsk = get_bsk_noise(polynomial_size = N, lwe_dimension = n, glwe_dimension = k, pbs_level = l_bsk, pbs_base = beta_bsk, e_glwe = glwe_std, br_compensated = br_compensated)
        self.security = min(get_security(N = N, k = k, q = q, sigma_e = glwe_std), get_security(1, n, q, lwe_std))
        self.max_c_agg = np.floor((self.max_noise_var - self.noise_ms - self.noise_ksk)/(self.noise_bsk))
        self.max_p_power = max_p_power
        self.library_print = f"// Custom Parameter sets for LWE\r\npub const CUSTOM_LWE_{self.operations_to_be_performed_before_bootstrap}_CAGG_{self.l_ksk}_LKSK_2_CARRY_2_MESSAGE_2M64: ClassicPBSParameters = \r\n    ClassicPBSParameters {'{'}\r\n        lwe_dimension: LweDimension({self.n}),\r\n        glwe_dimension: GlweDimension({self.k}),\r\n        polynomial_size: PolynomialSize({self.N}),\r\n        lwe_noise_distribution: DynamicDistribution::new_gaussian_from_std_dev(StandardDev({self.lwe_std})),\r\n        glwe_noise_distribution: DynamicDistribution::new_gaussian_from_std_dev(StandardDev({self.glwe_std})),\r\n        pbs_base_log: DecompositionBaseLog({round(np.log2(self.beta_bsk))}),\r\n        pbs_level: DecompositionLevelCount({self.l_bsk}),\r\n        ks_base_log: DecompositionBaseLog({round(np.log2(self.beta_ksk))}),\r\n        ks_level: DecompositionLevelCount({self.l_ksk}),\r\n        message_modulus: MessageModulus(4),\r\n        carry_modulus: CarryModulus(4),\r\n        max_noise_level: MaxNoiseLevel::new({round(self.max_c_agg)}),\r\n        log2_p_fail: {self.max_p_power},\r\n        ciphertext_modulus: CiphertextModulus::new_native(),\r\n        encryption_key_choice: EncryptionKeyChoice::Big,\r\n        modulus_switch_noise_reduction_params: None,\r\n    {'}'}; "


    def __str__(self):
        return f"Compensated: {self.ms_compensated, self.ks_compensated, self.br_compensated}, lookups: {self.lookups}, N: {self.N}, k: {self.k}, n: {self.n}, l: {self.l_bsk}, beta_log: {np.log2(self.beta_bsk)}, l_ksk: {self.l_ksk}, beta_log_ksk: {np.log2(self.beta_ksk)}, e_lwe {np.log2(self.lwe_std)}. e_glwe {np.log2(self.glwe_std)} \n    cost {self.cost}M, Noise ms: {np.log2(self.noise_ms)}, noise bsk: {np.log2(self.noise_bsk)}, noise ksk: {np.log2(self.noise_ksk)}"
        
class NoParameterFound:
    def __init__(self, ms_compensated, ks_compensated, br_compensated, lookups):
        self.ms_compensated = ms_compensated
        self.ks_compensated = ks_compensated
        self.br_compensated = br_compensated
        self.lookups = lookups
        self.cost = 10000
        self.max_c_agg = None

    def __str__(self):
        return f"Compensated: {self.ms_compensated, self.ks_compensated, self.br_compensated}, lookups: {self.lookups}, NOT FOUND"

### security function
dictpath = "security_cache.pkl"
try:
    with open(dictpath, 'rb') as f:
        SECURITY_CACHE = pickle.load(f)
except:
    SECURITY_CACHE = {}

def get_security(N, k, q, sigma_e):
    label = f"{N} - {k} - {q} - {sigma_e}"

    # for speed reasons, cache calculations
    if label in SECURITY_CACHE:
        return SECURITY_CACHE[label]
    
    # Albrecht approach
    param = LWEParameters(
        n=N*k,
        q=q,
        Xs=NoiseDistribution.UniformMod(2),
        Xe=NoiseDistribution.DiscreteGaussian(sigma_e*q),
        # m=k,
        tag="Parameters",
    )

    model = RC.MATZOV

    usvp_level = LWE.primal_usvp(param, red_cost_model=model)
    dual_level = LWE.dual_hybrid(param, red_cost_model=model)

    estimator_level = log(min(usvp_level["rop"], dual_level["rop"]), 2)

    SECURITY_CACHE[label] = estimator_level

    with open(dictpath, 'wb') as f:
        pickle.dump(SECURITY_CACHE, f)

    return estimator_level

## cost estimation
def est_cost(N, n, k, l, lookups=1):
    return N * math.log2(N) * (k+1) * (l+1) * n / lookups


### noise functions
def get_ms_noise(polynomial_size, lwe_dimension, ms_compensated = False, lookups = 1):
    mean_s = 0 if ms_compensated else 1/2
    var_th_ms = (1 / (2 * polynomial_size) ** 2) / 12 * (lwe_dimension * (1/4 + mean_s**2) + 1) * lookups ** 2 
    return var_th_ms

def get_bsk_noise(polynomial_size, lwe_dimension, glwe_dimension, pbs_level, pbs_base, e_glwe, br_compensated = False):
    mean_s = 0 if br_compensated else 1/2
    mean_m = 1/2
    var_th_ggsw = lwe_dimension * (glwe_dimension + 1) * pbs_level * polynomial_size * (pbs_base**2 + 2) / 12 * e_glwe**2 
    var_th_decomp = lwe_dimension * (1 + glwe_dimension * polynomial_size * (1/4 + mean_s**2)) * (1/4 + mean_m**2) * (1 / pbs_base ** (2 * pbs_level)) / 12
    return var_th_ggsw + var_th_decomp

def get_ksk_noise(polynomial_size, glwe_dimension, ksk_level, ksk_base, e_lwe, ks_compensated = False):
    mean_s = 0 if ks_compensated else 1/2
    var_th_ks = polynomial_size * glwe_dimension * ksk_level * (ksk_base**2 + 1) / 12 * e_lwe**2
    var_th_ksk_decomp = polynomial_size * glwe_dimension * (1/4 + mean_s**2) * (1 / ksk_base ** (2 * ksk_level)) / 12
    correction_noise = polynomial_size * glwe_dimension * ksk_level * (ksk_base**2 + 1) / 12 * 2**(-100)
    return var_th_ks*1 + var_th_ksk_decomp

### here we start with the real deal
def find_parameters(min_security, max_p_of, message_bits, q, operations_to_be_performed_before_bootstrap, ms_compensated, ks_compensated, br_compensated, lookups, prnt=False):
    max_noise_std = 2**-(message_bits+2) / norm.isf(max_p_of / 2)
    max_p_power = math.log2(max_p_of)
    max_noise_var = max_noise_std**2

    lwe_precision = 7 #determines the step size between options for lwe_std
    glwe_precision = 7
    lower_bound_n = 250
    upper_bound_n = 1200
    lower_bound_lbsk = 1
    upper_bound_lbsk = 4

    if prnt == True: print(f"Max noise: 2^{round(np.log2(max_noise_var),2)}")

    solutions = []
    for N, k in it.product([2048], [1]):
        if prnt == True: print("-----------------------------------------")
        # do the calculation for a given N, k
        # early check whether the current N, k works for noise purposes
        ms_noise_var_min = get_ms_noise(polynomial_size = N, lwe_dimension = lower_bound_n, ms_compensated=ms_compensated, lookups=lookups)
        if ms_noise_var_min > max_noise_var:
            if prnt == True: print(f"We skip searching: N={N} - k={k} - comp={ms_compensated} - lookups={lookups}: ms noise too large")
            continue
        if prnt == True: print(f"We are searching: N={N} - k={k} - comp={ms_compensated} - lookups={lookups} and the ms noise is at least: 2^{round(np.log2(ms_noise_var_min),2)}")

        # security estimate
        glwe_std = None
        if prnt == True: print("    Searching for glwe_std")
        glwe_std_options = range(-80*glwe_precision,-10*glwe_precision,1)
        glwe_std_options = [elem/glwe_precision for elem in glwe_std_options]
        while len(glwe_std_options) > 1: #searching for the first value that archieves security with binary search
            current_glwe_index = (len(glwe_std_options)-1)//2
            current_glwe_option = glwe_std_options[current_glwe_index]
            try:
                current_sec = get_security(N, k, q, 2**current_glwe_option)
            except:
                print("    [ERROR] created error at line 152")
                current_sec = 0
            if current_sec > min_security:
                glwe_std_options = glwe_std_options[:current_glwe_index+1]
            else:
                glwe_std_options = glwe_std_options[current_glwe_index+1:]
        if len(glwe_std_options) == 0 or get_security(N, k, q, 2**glwe_std_options[0]) <= min_security:
            if prnt == True: print("    Unable to find glwe_std")
            continue
        else:
            glwe_std = 2**(glwe_std_options[0])
            if prnt == True: print(f"    Found glwe_std: {glwe_std} = 2^({glwe_std_options[0]})")

        # loop over l_bsk values and try to find lowest l value that fullfills all requirements;
        # break if relevant l is found
        found_result_for_lower_l_bsk = False
        for l_bsk in range(lower_bound_lbsk, upper_bound_lbsk+1):
            if found_result_for_lower_l_bsk == True:
                break
            if prnt == True: print(f"        Trying l_bsk = {l_bsk}")
            # loop over n values and try to find lowest n value that fullfills all requirements;
            # break if relevant n is found
            min_n = upper_bound_n # value that is later set to the lowest n value that already created a valid parameter set for a previous l_ksk value
            for l_ksk in range(1, 8):
                if prnt == True: print(f"            Trying l_ksk = {l_ksk}")
                n_options = range(lower_bound_n, min_n)
                last_valid_lwe_std = None

                while len(n_options) > 1: #searching for the first value that archieves security with binary search
                    current_n_index = (len(n_options)-1)//2
                    current_n_option = n_options[current_n_index]
                    if prnt == True: print(f"                Trying n = {current_n_option}")

                    # get ms noise
                    ms_noise_var = get_ms_noise(polynomial_size = N, lwe_dimension = current_n_option, ms_compensated=ms_compensated, lookups=lookups)
                    
                    # find optimal beta_bsk and resulting noise
                    max_beta_bsk = 35
                    beta_bsk_list = [2**i for i in range(1,max_beta_bsk+1)]
                    noise_ifo_beta_bsk = [get_bsk_noise(polynomial_size = N, lwe_dimension = current_n_option, glwe_dimension = k, pbs_level = l_bsk, pbs_base = beta_bsk, e_glwe = glwe_std, br_compensated = br_compensated) for beta_bsk in beta_bsk_list]
                    pos = np.argmin(noise_ifo_beta_bsk)
                    if pos == max_beta_bsk-1:
                        print("[WARNING] chose largest beta_bsk value available")
                    beta_bsk = beta_bsk_list[pos]
                    noise_bsk = noise_ifo_beta_bsk[pos]
                    if (ms_noise_var + noise_bsk*operations_to_be_performed_before_bootstrap) > max_noise_var:
                        if prnt == True: print(f"                Value n = {current_n_option} unvalid as ms noise: 2^{round(np.log2(ms_noise_var),2)} + bsk noise*ops: 2^{round(np.log2(noise_bsk*operations_to_be_performed_before_bootstrap),2)} exceeds max noise 2^{round(np.log2(max_noise_var),2)}")
                        n_options = n_options[:current_n_index+1]
                        continue
                    
                    # security estimate to optimize lwe_std
                    if prnt == True: print(f"                    Searching for lwe_std")
                    lwe_std = None
                    lwe_std_options = range(-64*lwe_precision,-10*lwe_precision,1)
                    lwe_std_options = [elem/lwe_precision for elem in lwe_std_options]
                    while len(lwe_std_options) > 1: #searching for the first value that archieves security with binary search
                        current_lwe_index = (len(lwe_std_options)-1)//2
                        current_lwe_option = lwe_std_options[current_lwe_index]
                        try:
                            current_sec = get_security(1, current_n_option, q, 2**current_lwe_option)
                        except:
                            print("                    [ERROR] created error at line 189")
                            current_sec = 0
                        if current_sec > min_security:
                            lwe_std_options = lwe_std_options[:current_lwe_index+1]
                        else:
                            lwe_std_options = lwe_std_options[current_lwe_index+1:]
                    if len(lwe_std_options) == 0 or get_security(1, current_n_option, q, 2**lwe_std_options[0]) <= min_security:
                        if prnt == True: print(f"                    Unable to find lwe_std for n = {current_n_option}")
                        n_options = n_options[current_n_index+1:]
                    else:
                        lwe_std = 2**(lwe_std_options[0])
                        if prnt == True: print(f"                    Found lwe_std: {lwe_std} = 2^({lwe_std_options[0]}) for n = {current_n_option}")

                        #compute optimal ksk noise
                        max_beta_ksk = 35
                        beta_list_ksk = [2**i for i in range(1,max_beta_ksk+1)]
                        noise_ifo_beta_ksk = [get_ksk_noise(polynomial_size = N, glwe_dimension = k, ksk_level = l_ksk, ksk_base = beta_ksk, e_lwe = lwe_std, ks_compensated = ks_compensated) for beta_ksk in beta_list_ksk]
                        pos = np.argmin(noise_ifo_beta_ksk)
                        if pos == max_beta_ksk-1:
                            print("[WARNING] chose largest beta_ksk value available")
                        beta_ksk = beta_list_ksk[pos]
                        noise_ksk = noise_ifo_beta_ksk[pos]

                        #check if noise grew too big because of ksk noise
                        if (ms_noise_var + noise_ksk + noise_bsk*operations_to_be_performed_before_bootstrap) > max_noise_var:
                            if prnt == True: print(f"                Value n = {current_n_option} unvalid as ksk noise: 2^{round(np.log2(noise_ksk),2)} + ms noise: 2^{round(np.log2(ms_noise_var),2)} + bsk noise*ops: 2^{round(np.log2(noise_bsk*operations_to_be_performed_before_bootstrap),2)} exceeds max noise 2^{round(np.log2(max_noise_var),2)}")
                            n_options = n_options[current_n_index+1:]
                        else:
                            #valid n value, so cut off all higher values
                            if prnt == True: print(f"                Value n = {current_n_option} valid as ksk noise: 2^{round(np.log2(noise_ksk),2)} + ms noise: 2^{round(np.log2(ms_noise_var),2)} + bsk noise*ops: 2^{round(np.log2(noise_bsk*operations_to_be_performed_before_bootstrap),2)} is lower than max noise 2^{round(np.log2(max_noise_var),2)}")
                            n_options = n_options[:current_n_index+1]
                            last_valid_lwe_std = lwe_std
                        
                lwe_std = last_valid_lwe_std

                
                if (len(n_options) == 0 or lwe_std == None or
                            (get_ms_noise(polynomial_size = N, lwe_dimension = n_options[0], ms_compensated=ms_compensated, lookups=lookups) +
                            get_ksk_noise(polynomial_size = N, glwe_dimension = k, ksk_level = l_ksk, ksk_base = beta_ksk, e_lwe = lwe_std, ks_compensated = ks_compensated) +
                            get_bsk_noise(polynomial_size = N, lwe_dimension = n_options[0], glwe_dimension = k, pbs_level = l_bsk, pbs_base = beta_bsk, e_glwe = glwe_std, br_compensated=br_compensated)*operations_to_be_performed_before_bootstrap
                            ) > max_noise_var):
                    if prnt == True: print(f"            Unable to find n for l_ksk = {l_ksk}")
                else:
                    n = n_options[0]
                    min_n = n #later iterations should not look for n larger than this value as this parameter set will always be better
                    new_parameter = Parameter(N=N, n=n, k=k, l_bsk=l_bsk, beta_bsk=beta_bsk, l_ksk=l_ksk, beta_ksk=beta_ksk, lwe_std=lwe_std, glwe_std=glwe_std, ms_compensated=ms_compensated, ks_compensated=ks_compensated, br_compensated=br_compensated, lookups=lookups, operations_to_be_performed_before_bootstrap=operations_to_be_performed_before_bootstrap, max_noise_var=max_noise_var, q=q, max_p_power=max_p_power)
                    solutions.append(new_parameter)
                    found_result_for_lower_l_bsk = True
                    if prnt == True: print(new_parameter)


    if len(solutions)==0:
        solutions = [NoParameterFound(ms_compensated=ms_compensated, ks_compensated=ks_compensated, br_compensated=br_compensated, lookups=lookups)]
    return solutions


if __name__ == "__main__":
    min_security = 128
    max_p_of = 2**-128
    message_bits = 4 #not including padding
    q = 2**64
    prnt = False

    ms_compensated = True
    ks_compensated = False
    br_compensated = False

    operations_to_be_performed_before_bootstrap = 25    #baseline        5^2 = 25
    # operations_to_be_performed_before_bootstrap = 900   #double_extract  (3+1+1+1)^2 * 5^2 = 900
    # operations_to_be_performed_before_bootstrap = 14400 #double_extract  (4*(3+1+1+1))^2 * 5^2 = 14400
    # operations_to_be_performed_before_bootstrap = 169   #altered_LUT     (9+3+1)^2 = 169

    solutions = find_parameters(min_security=min_security, max_p_of=max_p_of, message_bits=message_bits, q=q, operations_to_be_performed_before_bootstrap=operations_to_be_performed_before_bootstrap, ms_compensated=ms_compensated, ks_compensated=ks_compensated, br_compensated=br_compensated, lookups=1, prnt=prnt)
    for i in solutions:
        print("c_agg", i.max_c_agg, i)
    for i in solutions:
        print(i.library_print)

