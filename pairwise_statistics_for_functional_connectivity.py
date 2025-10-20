from pathlib import Path
import argparse
import sys
import json
from pyspi.calculator import Calculator
import numpy as np
import nibabel as nib
import pandas as pd
import time

SPI_dict = {
    # Personal SPI implementations
    "Leon" : ["pearson_correlation", "pearson_correlation_sq", "covariance", "covariance_sq", "precision", "precision_sq", "partial_correlation", "mutual_information", "joint_differential_entropy", "conditional_entropy"],
    # Basic
    "Covariance" : ["cov_EmpiricalCovariance", "cov_EllipticEnvelope", "cov_GraphicalLasso", "cov_GraphicalLassoCV", "cov_LedoitWolf", "cov_MinCovDet", "cov_OAS", "cov_ShrunkCovariance"],
    "Covariance squared" : ["cov-sq_EmpiricalCovariance", "cov-sq_EllipticEnvelope", "cov-sq_GraphicalLasso", "cov-sq_GraphicalLassoCV", "cov-sq_LedoitWolf", "cov-sq_MinCovDet", "cov-sq_OAS", "cov-sq_ShrunkCovariance"],
    "Precision" : ["prec_EmpiricalCovariance", "prec_EllipticEnvelope", "prec_GraphicalLasso", "prec_GraphicalLassoCV", "prec_LedoitWolf", "prec_MinCovDet", "prec_OAS", "prec_ShrunkCovariance"],
    "Precision squared" : ["prec-sq_EmpiricalCovariance", "prec-sq_EllipticEnvelope", "prec-sq_GraphicalLasso", "prec-sq_GraphicalLassoCV", "prec-sq_LedoitWolf", "prec-sq_MinCovDet", "prec-sq_OAS", "prec-sq_ShrunkCovariance"],
    "Spearman's rank correlation coefficient" : ["spearmanr-sq", "spearmanr"],
    "Kendall's rank correlation coefficient" : ["kendalltau-sq", "kendalltau"],
    "Cross-correlation" : [ "xcorr_max_sig-True", "xcorr-sq_max_sig-True", "xcorr_mean_sig-True", "xcorr-sq_mean_sig-True", "xcorr_mean_sig-False", "xcorr-sq_mean_sig-False"],
    # Distance
    "Pairwise distance" : ["pdist_euclidean", "pdist_cityblock", "pdist_cosine", "pdist_chebyshev", "pdist_canberra", "pdist_braycurtis"],
    "Distance correlation" : ["dcorr", "dcorr_biased"],
    "Hilbert-Schmidt indepedence criterion" : ["hsic", "hsic_biased"],
    "Heller-Heller-Gorfine independence criterion" : ["hhg"],
    "Cross-multiscale graph correlation" : ["mgcx_maxlag-1", "mgcx_maxlag-10"],
    "Cross-distance correlation" : ["dcorrx_maxlag-1", "dcorrx_maxlag-10"],
    "Dynamic time warping" : ["dtw", "dtw_constraint-itakura", "dtw_constraint-sakoe-chiba"],
    "Soft dynamic time warping" : ["softdtw", "softdtw_constraint-itakura", "softdtw_constraint-sakoe-chiba"],
    "Longest common subsequence" : ["lcss", "lcss_constraint-itakura", "lcss_constraint-sakoe-chiba"],
    "Barycenter" : ["bary_euclidean_mean", "bary_euclidean_max", "bary_dtw_mean", "bary_dtw_max", "bary_sgddtw_mean", "bary_sgddtw_max", "bary_softdtw_mean", "bary_softdtw_max"],
    "Barycenter squared" : ["bary-sq_euclidean_mean", "bary-sq_euclidean_max", "bary-sq_dtw_mean", "bary-sq_dtw_max", "bary-sq_sgddtw_mean", "bary-sq_sgddtw_max", "bary-sq_softdtw_mean", "bary-sq_softdtw_max"],
    "Gromov-Wasserstein distance" : ["gwtau"],
    # Causal
    "Additive noise model" : ["anm"],
    "Conditional distribution similarity fit" : ["cds"],
    "Regression error-based causal inference" : ["reci"],
    "Information-geometric causal inference" : ["igci"],
    "Convergent cross-mapping" : ["ccm_E-None_mean", "ccm_E-None_max", "ccm_E-None_diff", "ccm_E-1_mean", "ccm_E-1_max", "ccm_E-1_diff", "ccm_E-10_mean", "ccm_E-10_max", "ccm_E-10_diff"],
    # Information theory
    "Joint entropy" : ["je_gaussian", "je_kozachenko", "je_kernel_W-0.5"],
    "Conditional entropy" : ["ce_gaussian", "ce_kozachenko", "ce_kernel_W-0.5"],
    "Causally conditioned entropy" : ["cce_gaussian", "cce_kozachenko", "cce_kernel_W-0.5"],
    "Cross-map entropy" : ["xme_gaussian_k1", "xme_kozachenko_k1", "xme_kernel_W-0.5_k1", "xme_gaussian_k10", "xme_kozachenko_k10", "xme_kernel_W-0.5_k10"],
    "Directed information" : ["di_gaussian", "di_kozachenko", "di_kernel_W-0.5"],
    "Stochastic interaction" : ["si_gaussian_k-1", "si_kozachenko_k-1", "si_kernel_W-0.5_k-1"],
    "Mutual information" : ["mi_gaussian", "mi_kraskov_NN-4", "mi_kraskov_NN-4_DCE", "mi_kernel_W-0.25"],
    "Time-lagged mutual information" : ["tlmi_gaussian", "tlmi_kraskov_NN-4", "tlmi_kraskov_NN-4_DCE", "tlmi_kernel_W-0.25"],
    "Transfer entropy" : ["te_kraskov_NN-4_k-max-10_tau-max-4", "te_kraskov_NN-4_DCE_k-max-10_tau-max-4", "te_kraskov_NN-4_DCE_k-2_kt-1_l-1_lt-1", "te_kraskov_NN-4_DCE_k-1_kt-1_l-1_lt-1", "te_kraskov_NN-4_k-1_kt-1_l-1_lt-1", "te_kernel_W-0.25_k-1"],
    "Integrated information" : ["phi_star_t-1_norm-0", "phi_star_t-1_norm-1", "phi_Geo_t-1_norm-0", "phi_Geo_t-1_norm-1"],
    # Spectral
    "Coherence phase" : ["phase_multitaper_mean_fs-1_fmin-0_fmax-0-5", "phase_multitaper_mean_fs-1_fmin-0_fmax-0-25", "phase_multitaper_mean_fs-1_fmin-0-25_fmax-0-5", "phase_multitaper_max_fs-1_fmin-0_fmax-0-5", "phase_multitaper_max_fs-1_fmin-0_fmax-0-25", "phase_multitaper_max_fs-1_fmin-0-25_fmax-0-5"],
    "Coherence magnitude" : ["cohmag_multitaper_mean_fs-1_fmin-0_fmax-0-5", "cohmag_multitaper_mean_fs-1_fmin-0_fmax-0-25", "cohmag_multitaper_mean_fs-1_fmin-0-25_fmax-0-5", "cohmag_multitaper_max_fs-1_fmin-0_fmax-0-5", "cohmag_multitaper_max_fs-1_fmin-0_fmax-0-25", "cohmag_multitaper_max_fs-1_fmin-0-25_fmax-0-5"],
    "Imaginary coherence" : ["icoh_multitaper_mean_fs-1_fmin-0_fmax-0-5", "icoh_multitaper_mean_fs-1_fmin-0_fmax-0-25", "icoh_multitaper_mean_fs-1_fmin-0-25_fmax-0-5", "icoh_multitaper_max_fs-1_fmin-0_fmax-0-5", "icoh_multitaper_max_fs-1_fmin-0_fmax-0-25", "icoh_multitaper_max_fs-1_fmin-0-25_fmax-0-5"],
    "Phase slope index" : ["psi_multitaper_mean_fs-1_fmin-0_fmax-0-5", "psi_multitaper_mean_fs-1_fmin-0_fmax-0-25", "psi_multitaper_mean_fs-1_fmin-0-25_fmax-0-5"],
    "Phase locking value" : ["plv_multitaper_mean_fs-1_fmin-0_fmax-0-5", "plv_multitaper_mean_fs-1_fmin-0_fmax-0-25", "plv_multitaper_mean_fs-1_fmin-0-25_fmax-0-5", "plv_multitaper_max_fs-1_fmin-0_fmax-0-5", "plv_multitaper_max_fs-1_fmin-0_fmax-0-25", "plv_multitaper_max_fs-1_fmin-0-25_fmax-0-5"],
    "Phase lag index" : ["pli_multitaper_mean_fs-1_fmin-0_fmax-0-5", "pli_multitaper_mean_fs-1_fmin-0_fmax-0-25", "pli_multitaper_mean_fs-1_fmin-0-25_fmax-0-5", "pli_multitaper_max_fs-1_fmin-0_fmax-0-5", "pli_multitaper_max_fs-1_fmin-0_fmax-0-25", "pli_multitaper_max_fs-1_fmin-0-25_fmax-0-5"],
    "Weighted phase lag index " : ["wpli_multitaper_mean_fs-1_fmin-0_fmax-0-5", "wpli_multitaper_mean_fs-1_fmin-0_fmax-0-25", "wpli_multitaper_mean_fs-1_fmin-0-25_fmax-0-5", "wpli_multitaper_max_fs-1_fmin-0_fmax-0-5", "wpli_multitaper_max_fs-1_fmin-0_fmax-0-25", "wpli_multitaper_max_fs-1_fmin-0-25_fmax-0-5"],
    "Debiased squared phase lag index" : ["dspli_multitaper_mean_fs-1_fmin-0_fmax-0-5", "dspli_multitaper_mean_fs-1_fmin-0_fmax-0-25", "dspli_multitaper_mean_fs-1_fmin-0-25_fmax-0-5", "dspli_multitaper_max_fs-1_fmin-0_fmax-0-5", "dspli_multitaper_max_fs-1_fmin-0_fmax-0-25", "dspli_multitaper_max_fs-1_fmin-0-25_fmax-0-5"],
    "Debiased squared weighted phase lag index" : ["dswpli_multitaper_mean_fs-1_fmin-0_fmax-0-5", "dswpli_multitaper_mean_fs-1_fmin-0_fmax-0-25", "dswpli_multitaper_mean_fs-1_fmin-0-25_fmax-0-5", "dswpli_multitaper_max_fs-1_fmin-0_fmax-0-5", "dswpli_multitaper_max_fs-1_fmin-0_fmax-0-25", "dswpli_multitaper_max_fs-1_fmin-0-25_fmax-0-5"],
    "Pairwise phase consistency" : ["ppc_multitaper_mean_fs-1_fmin-0_fmax-0-5", "ppc_multitaper_mean_fs-1_fmin-0_fmax-0-25", "ppc_multitaper_mean_fs-1_fmin-0-25_fmax-0-5", "ppc_multitaper_max_fs-1_fmin-0_fmax-0-5", "ppc_multitaper_max_fs-1_fmin-0_fmax-0-25", "ppc_multitaper_max_fs-1_fmin-0-25_fmax-0-5"],
    "Directed transfer function" : ["dtf_multitaper_mean_fs-1_fmin-0_fmax-0-5", "dtf_multitaper_mean_fs-1_fmin-0_fmax-0-25", "dtf_multitaper_mean_fs-1_fmin-0-25_fmax-0-5", "dtf_multitaper_max_fs-1_fmin-0_fmax-0-5", "dtf_multitaper_max_fs-1_fmin-0_fmax-0-25", "dtf_multitaper_max_fs-1_fmin-0-25_fmax-0-5"],
    "Directed coherence" : ["dcoh_multitaper_mean_fs-1_fmin-0_fmax-0-5", "dcoh_multitaper_mean_fs-1_fmin-0_fmax-0-25", "dcoh_multitaper_mean_fs-1_fmin-0-25_fmax-0-5", "dcoh_multitaper_max_fs-1_fmin-0_fmax-0-5", "dcoh_multitaper_max_fs-1_fmin-0_fmax-0-25", "dcoh_multitaper_max_fs-1_fmin-0-25_fmax-0-5"],
    "Partial directed coherence" : ["pdcoh_multitaper_mean_fs-1_fmin-0_fmax-0-5", "pdcoh_multitaper_mean_fs-1_fmin-0_fmax-0-25", "pdcoh_multitaper_mean_fs-1_fmin-0-25_fmax-0-5", "pdcoh_multitaper_max_fs-1_fmin-0_fmax-0-5", "pdcoh_multitaper_max_fs-1_fmin-0_fmax-0-25", "pdcoh_multitaper_max_fs-1_fmin-0-25_fmax-0-5"],
    "Generalised partial directed coherence" : ["gpdcoh_multitaper_mean_fs-1_fmin-0_fmax-0-5", "gpdcoh_multitaper_mean_fs-1_fmin-0_fmax-0-25", "gpdcoh_multitaper_mean_fs-1_fmin-0-25_fmax-0-5", "gpdcoh_multitaper_max_fs-1_fmin-0_fmax-0-5", "gpdcoh_multitaper_max_fs-1_fmin-0_fmax-0-25", "gpdcoh_multitaper_max_fs-1_fmin-0-25_fmax-0-5"],
    "Direct directed transfer function" : ["ddtf_multitaper_mean_fs-1_fmin-0_fmax-0-5", "ddtf_multitaper_mean_fs-1_fmin-0_fmax-0-25", "ddtf_multitaper_mean_fs-1_fmin-0-25_fmax-0-5", "ddtf_multitaper_max_fs-1_fmin-0_fmax-0-5", "ddtf_multitaper_max_fs-1_fmin-0_fmax-0-25", "ddtf_multitaper_max_fs-1_fmin-0-25_fmax-0-5"],
    "Spectral Granger causality" : ["sgc_nonparametric_mean_fs-1_fmin-0_fmax-0-5", "sgc_nonparametric_mean_fs-1_fmin-0_fmax-0-25", "sgc_nonparametric_mean_fs-1_fmin-0-25_fmax-0-5", "sgc_nonparametric_max_fs-1_fmin-0_fmax-0-5", "sgc_nonparametric_max_fs-1_fmin-0_fmax-0-25", "sgc_nonparametric_max_fs-1_fmin-0-25_fmax-0-5", "sgc_parametric_mean_fs-1_fmin-0_fmax-0-5_order-None", "sgc_parametric_mean_fs-1_fmin-0_fmax-0-25_order-None", "sgc_parametric_mean_fs-1_fmin-0-25_fmax-0-5_order-None", "sgc_parametric_mean_fs-1_fmin-1e-05_fmax-0-5_order-1", "sgc_parametric_mean_fs-1_fmin-0_fmax-0-25_order-1", "sgc_parametric_mean_fs-1_fmin-0-25_fmax-0-5_order-1", "sgc_parametric_mean_fs-1_fmin-1e-05_fmax-0-5_order-20", "sgc_parametric_mean_fs-1_fmin-0_fmax-0-25_order-20", "sgc_parametric_mean_fs-1_fmin-0-25_fmax-0-5_order-20", "sgc_parametric_max_fs-1_fmin-1e-05_fmax-0-5_order-None", "sgc_parametric_max_fs-1_fmin-0_fmax-0-25_order-None", "sgc_parametric_max_fs-1_fmin-0-25_fmax-0-5_order-None", "sgc_parametric_max_fs-1_fmin-1e-05_fmax-0-5_order-1", "sgc_parametric_max_fs-1_fmin-0_fmax-0-25_order-1", "sgc_parametric_max_fs-1_fmin-0-25_fmax-0-5_order-1", "sgc_parametric_max_fs-1_fmin-1e-05_fmax-0-5_order-20", "sgc_parametric_max_fs-1_fmin-0_fmax-0-25_order-20", "sgc_parametric_max_fs-1_fmin-0-25_fmax-0-5_order-20"],
    "Phase slope index" : ["psi_wavelet_mean_fs-1_fmin-0_fmax-0-5_mean", "psi_wavelet_mean_fs-1_fmin-0_fmax-0-25_mean", "psi_wavelet_mean_fs-1_fmin-0-25_fmax-0-5_mean", "psi_wavelet_max_fs-1_fmin-0_fmax-0-5_max", "psi_wavelet_max_fs-1_fmin-0_fmax-0-25_max", "psi_wavelet_max_fs-1_fmin-0-25_fmax-0-5_max"],
    # Miscellaneous
    "Linear model fit" : ["lmfit_Ridge", "lmfit_Lasso", "lmfit_SGDRegressor", "lmfit_ElasticNet", "lmfit_BayesianRidge"],
    "Gaussian process model fit" : ["gpfit_DotProduct", "gpfit_RBF"],
    "Cointegration" : ["coint_johansen_max_eig_stat_order-0_ardiff-10", "coint_johansen_trace_stat_order-0_ardiff-10", "coint_johansen_max_eig_stat_order-0_ardiff-1", "coint_johansen_trace_stat_order-0_ardiff-1", "coint_johansen_max_eig_stat_order-1_ardiff-10", "coint_johansen_trace_stat_order-1_ardiff-10", "coint_johansen_max_eig_stat_order-1_ardiff-1", "coint_johansen_trace_stat_order-1_ardiff-1", "coint_aeg_tstat_trend-c_autolag-aic_maxlag-10", "coint_aeg_tstat_trend-ct_autolag-aic_maxlag-10", "coint_aeg_tstat_trend-ct_autolag-bic_maxlag-10"],
    "Power envelope correlation" : ["pec", "pec_orth", "pec_log", "pec_orth_log", "pec_orth_abs", "pec_orth_log_abs"]
}

here = Path(__file__).resolve().parent
gozzi_root = here.parent
default_filepath_bold = gozzi_root / "preprocess" / "sub_01" / "sub_01_preprocessed.nii.gz"
#default_filepath_method_list = here / "method_list.json"
#default_filepath_mask = gozzi_root / "templates" / "ccf_aligned_chd8_template_mask.nii.gz"


# Create the parser
parser = argparse.ArgumentParser(description='Compute functional connectivity of blood-oxygen-level dependent fMRI data using different pairwise interaction ' \
                                            'statistics (SPIs).')

# Add arguments
parser.add_argument('-i', '--input', default=default_filepath_bold, help='Blood-oxygen-level dependent fMRI data.')
parser.add_argument('-o', '--output',
                    help="How the functional connectivity matrix's CSV file should be named. If no argument is passed, it is named '<<method>>.csv'")

method_group = parser.add_mutually_exclusive_group()
method_group.add_argument('-m','--method',
                    help='Identifier of one pairwise statistic (SPI) with which the functional connectivity matrix is to be created. If no argument is passed for '\
                    'this or --method_list, the function is called with --method set to "pearson_correlation".')
method_group.add_argument('-ml', '--method_list',
                    help= 'Path to JSON file describing method groups and selections thereof. If no argument is passed for this or --method, the function is ' \
                    'called with --method set to "pearson_correlation".')

mask_group = parser.add_mutually_exclusive_group()
mask_group.add_argument('--mask', default=None,
                    help='The mask of the file, showing which voxels are part of the brain and which are not. The default value is None in case the input has ' \
                    'no mask. In this instance, a mask is created in the function based on the threshold parameter, which can be either relative or absolute. ' \
                    'If no threshold parameter is passed, a default relative threshold of 0.2 is chosen.')
mask_group.add_argument('-rt', '--rel_threshold', default=None, type=float,
                    help='Relative threshold for mask creation. A number in [0,1] must be entered. Let p be this number as a percentile (so *100). A quantile ' \
                    'q is created for the means of the timeseries of the voxels such that p%% of the means are <= q. These voxels are set to be 0 in the mask. ' \
                    'If neither a relative nor absolute threshold is entered in the event that there is no mask, a relative threshold with default value' \
                    '0.2 is selected.')
mask_group.add_argument('-at', '--abs_threshold', default=None, type=float,
                    help='Absolute threshold for mask creation. The means of the timeseries of the voxels are filtered based on this number, i.e. if ' \
                    'mu > abs_threshold, then mask is set to 1 here, else 0. If neither a relative nor absolute threshold is entered in the event that there ' \
                    'is no mask, a relative threshold with default value 0.2 is selected.')

# Parse the arguments
args = parser.parse_args()

if args.method_list is not None:
    with open(args.method_list) as file:
         method_list = json.load(file)
elif args.method is None:
    args.method = "pearson_correlation"

if args.output is None:
    args.output = args.method

if args.rel_threshold is not None:
    if not (0 <= args.rel_threshold <= 1):
        raise argparse.ArgumentTypeError("The relative threshold must be in [0,1].")

if args.mask is None and args.rel_threshold is None and args.abs_threshold is None:
    args.rel_threshold = 0.2

print(f"Mask: {args.mask}", file=sys.stdout)
print(f"Relative threshold: {args.rel_threshold}", file=sys.stdout)
print(f"Absolute threshold: {args.abs_threshold}", file=sys.stdout)

def fc(filepath_bold, method, filepath_mask, rel_threshold, abs_threshold, output):
    '''For sub_01: print(nib.aff2axcodes(bold.affine)) returns ('L', 'A', 'S'), meaning the x coordinate of a voxel
       corresponds to Left/Right, the y-coordinate to Anterior/Posterior and the z-coordinate to Superior/Inferior.'''
    
    start_time = time.time()
    
    bold = nib.load(filepath_bold)
    bold_array = bold.get_fdata()
    X, Y, Z, T = bold.shape
    
    if filepath_mask is not None:
        mask = nib.load(filepath_mask)
        mask_array = mask.get_fdata(dtype=np.float32) > 0.5
        if mask_array.ndim > 3:
            mask_array = mask_array[(...,) + (0,)*(mask_array.ndim-3)]           # slices off all other dimensions after the 3rd
    else:
        mean_ts_array = np.abs(np.nanmean(bold_array, axis=-1))           # (X,Y,Z)
        if rel_threshold is not None:
            q = np.quantile(mean_ts_array, rel_threshold)
            if rel_threshold < 1:
                mask_array = mean_ts_array > q     # if rel_threshold == 0, all voxels are taken
            else:
                mask_array = mean_ts_array > q     # absolutely no voxels are taken
        else:                                      # abs_threshold is not None
            mask_array = mean_ts_array > abs_threshold

    coord_array = np.argwhere(mask_array).astype(np.int64, copy=False)
    coord_df = pd.DataFrame(coord_array, columns=["x", "y", "z"])
    coord_csv = coord_df.to_csv(f"coordinates.csv", sep=';', index=True, index_label="Index")

    ts_array = bold_array[mask_array]
    # Array of the time series of the voxels. Dimensions are m×t

    valid_rows = np.isfinite(ts_array).all(axis=1) & (ts_array.std(axis=1) > 1e-8)
    valid_idx = np.flatnonzero(valid_rows)
    ts_array = ts_array[valid_rows]
    # Voxels where the time series is either infinite or constant must be excluded in order to z-score

    print(ts_array.shape[1], file=sys.stdout)

    print(f"Number of voxels: {ts_array.shape[0]}", file=sys.stdout)
    
    """
    Testing if different SPIs really terminate (example: mutual information)
    ########################################
    if method == "test":
        ts_array = ts_array[:10,:]
        method = "mi_gaussian"
    ########################################
    """

    if method in ["pearson_correlation", "pearson_correlation_sq", "covariance", "covariance_sq", "precision", "precision_sq", "partial_correlation", "mutual_information", "joint_differential_entropy", "conditional_entropy"]:
        t = ts_array.shape[1]
        mu = np.mean(ts_array, axis=1, keepdims=True)

        if method in ["covariance", "covariance_sq", "precision", "precision_sq", "partial_correlation"]:
            corr_matrix = ts_array - mu
            corr_matrix = (corr_matrix @ corr_matrix.T)/ (t-1)
            if method in ["covariance", "covariance_sq"]:
                if method == "covariance_sq":
                    corr_matrix = corr_matrix**2

                end_time = time.time()
                elapsed_time = end_time - start_time
                print(f"Execution time for method {method}: {elapsed_time:.4f} seconds", file=sys.stdout)

                return to_nifti(corr_matrix, mask_array, valid_idx, coord_array, bold, output), coord_csv
            
            alpha = 1e-2 * np.mean(np.diag(corr_matrix))
            corr_matrix = np.linalg.inv(corr_matrix + alpha*np.eye(corr_matrix.shape[0]))
            # The precision matrix is just the inverse of the covariance matrix. Because there are more voxels than entries in the time series (11129 vs 1870),
            # the covariance matrix is singular and the precision matrix cannot be determined without additional steps. These are regularisation, which was just
            # undertaken above.
            
            if method in ["precision", "precision_sq"]:
                if method == "precision_sq":
                    corr_matrix = corr_matrix**2

                end_time = time.time()
                elapsed_time = end_time - start_time
                print(f"Execution time for method {method}: {elapsed_time:.4f} seconds", file=sys.stdout)

                return to_nifti(corr_matrix, mask_array, valid_idx, coord_array, bold, output), coord_csv
            elif method == "partial_correlation":
                d = np.sqrt(np.diag(corr_matrix))
                corr_matrix = - corr_matrix/ (d[:,None]*d[None,:])
                np.fill_diagonal(corr_matrix, 1.0)
                # The diagonal for partial correlation must by defintion be 1. The other entries are in [-1,1]. d[:,None]*d[None,:] \equiv (M,1) * (1,M) produces
                # an m×m matrix, where matrix[i,j] = d[i] * d[j]

                end_time = time.time()
                elapsed_time = end_time - start_time
                print(f"Execution time for method {method}: {elapsed_time:.4f} seconds", file=sys.stdout)

                return to_nifti(corr_matrix, mask_array, valid_idx, coord_array, bold, output), coord_csv

        sd = np.std(ts_array, axis=1, ddof=1, keepdims=True)
        sd[sd == 0] = np.inf                   # avoid /0 for flat time series
        Z = (ts_array - mu) / sd               # z-scoring/standardising
        corr_matrix = (Z @ Z.T) / (t - 1)      # delivers pearson correlation matrix. Quick
        
        if method in ["pearson_correlation", "pearson_correlation_sq"]:
            if method == "pearson_correlation_sq":
                corr_matrix = corr_matrix**2
            np.fill_diagonal(corr_matrix, 1.0)  # alternatively fill diagonal with NaN: np.fill_diagonal(corr_matrix, np.nan)

            end_time = time.time()
            elapsed_time = end_time - start_time
            print(f"Execution time for method {method}: {elapsed_time:.4f} seconds", file=sys.stdout)

            return to_nifti(corr_matrix, mask_array, valid_idx, coord_array, bold, output), coord_csv

        # Else the method is one of the information theory ones. The determining hereof assumes the time series are bivariately normally distributed (2D Gaussian),
        # allegedly a reasonable assumption after z-scoring. The Pearson correlation matrix determined before allows an easy calculation of each of these statistics.
        
        mask = np.abs(corr_matrix) < 1 - 1e-12  # Compensating for small numerical error eps=1e-12
        corr_matrix_masked = corr_matrix[mask]
        if method == "mutual_information":
            corr_matrix = np.full(corr_matrix.shape, np.inf, float)
            corr_matrix[mask] = -0.5 * np.log1p(-(corr_matrix_masked**2))
        else:
            corr_matrix = np.full(corr_matrix.shape, -np.inf, float)
            if method == "joint_differential_entropy":
                corr_matrix[mask] = np.log(2*np.pi*np.e) + 0.5 * np.log1p(-(corr_matrix_masked**2))
            elif method == "conditional_entropy":
                corr_matrix[mask] = 0.5 * np.log(2*np.pi*np.e * (1 - corr_matrix_masked**2))
        
        # ln(1-x^2) = -infty for |x| = 1. For this reason, all values where abs(corr_matrix) == 1 are set to -infty/infty (depending on the method) to avoid
        # the calculation warning, and for the others the entropy calculation is done. The unit is in nats. Divide by ln(2) if you want bits instead.
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"Execution time for method {method}: {elapsed_time:.4f} seconds", file=sys.stdout)
        return to_nifti(corr_matrix, mask_array, valid_idx, coord_array, bold, output), coord_csv

    else:
        calc = Calculator()
        # If anyone joined the stream recently, calc stands for calculator, I'm just using slang

        spis_attr = "_Calculator__spis" if hasattr(calc, "_Calculator__spis") else "_spis"
        spis = getattr(calc, spis_attr)

        for k in list(spis.keys()):
            if k != method:
                del spis[k]
        # reduces number of SPIs loaded to just the selected method

        calc.load_dataset(ts_array)
        
        calc.compute()

        corr_matrix = calc.table[method].to_numpy()

        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"Execution time for method {method}: {elapsed_time:.4f} seconds", file=sys.stdout)

        return to_nifti(corr_matrix, mask_array, valid_idx, coord_array, bold, output), coord_csv

def to_nifti(corr_matrix, mask_array, valid_idx, coord_array, bold, output):
    M = coord_array.shape[0]
    corr_matrix_full = np.zeros((M, M), dtype=corr_matrix.dtype)
    corr_matrix_full[np.ix_(valid_idx, valid_idx)] = corr_matrix
    # Reinserting voxels with constant standard deviation/time series with infinite values into corr_matrix as rows and columns of 0s

    fc_dim = mask_array.shape + (1, M)
    fc_matrix = np.zeros(fc_dim, dtype=np.float64)

    for i, (x, y, z) in enumerate(coord_array):
        fc_matrix[x, y, z, 0, :] = corr_matrix_full[i, :].astype(np.float32)

    #for i in coord_array.shape[0]:
    #    fc_matrix[coord_array[i,0],coord_array[i,1],coord_array[i,2]] = [corr_matrix[i,:]]

    """
    for i in range(M):
        if np.all(corr_matrix_full[:,i] == 0):
            print(i)
    Confirming that the offending voxels were set as 0 rows and columns correctly
    """

    hdr = bold.header.copy()
    hdr.set_data_dtype(np.float64)  # ensure header agrees with data

    fc = nib.Nifti1Image(fc_matrix, affine=bold.affine, header=hdr)
    return nib.save(fc, f"fc_matrices/{output}.nii.gz")

if args.method == "cov_EmpiricalCovariance":
    args.method = "pearson_correlation"
elif args.method == "cov-sq_EmpiricalCovariance":
    args.method = "pearson_correlation_sq"
elif args.method == "je_gaussian":
    args.method = "joint_differential_entropy"
elif args.method == "ce_gaussian":
    args.method = "conditional_entropy"
elif args.method == "mi_gaussian":
    args.method = "mutual_information"

if args.method is not None:
    fc(args.input, args.method, args.mask, args.rel_threshold, args.abs_threshold, args.output)
else:
    for method in method_list["methods"]:
        assert max(method['estimators']) <= len(SPI_dict[method['method']]), f"Estimator index passed in method {method['method']} exceeds number of estimators for this method."
        
    for method in method_list["methods"]:
        for estimator in method['estimators']:
            print(f"Beginning calculation of method {SPI_dict[method['method']][estimator-1]}", file=sys.stdout)
            fc(args.input, SPI_dict[method['method']][estimator-1], args.mask, args.rel_threshold, args.abs_threshold, SPI_dict[method['method']][estimator-1])