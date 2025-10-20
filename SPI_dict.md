# SPI Dictionary

## Personal SPI implementations
### Leon
- pearson_correlation
- pearson_correlation_sq
- covariance
- covariance_sq
- precision
- precision_sq
- partial_correlation
- mutual_information
- joint_differential_entropy
- conditional_entropy

## Basic
### Covariance
- cov_EmpiricalCovariance
- cov_EllipticEnvelope
- cov_GraphicalLasso
- cov_GraphicalLassoCV
- cov_LedoitWolf
- cov_MinCovDet
- cov_OAS
- cov_ShrunkCovariance

### Covariance squared
- cov-sq_EmpiricalCovariance
- cov-sq_EllipticEnvelope
- cov-sq_GraphicalLasso
- cov-sq_GraphicalLassoCV
- cov-sq_LedoitWolf
- cov-sq_MinCovDet
- cov-sq_OAS
- cov-sq_ShrunkCovariance

### Precision
- prec_EmpiricalCovariance
- prec_EllipticEnvelope
- prec_GraphicalLasso
- prec_GraphicalLassoCV
- prec_LedoitWolf
- prec_MinCovDet
- prec_OAS
- prec_ShrunkCovariance

### Precision squared
- prec-sq_EmpiricalCovariance
- prec-sq_EllipticEnvelope
- prec-sq_GraphicalLasso
- prec-sq_GraphicalLassoCV
- prec-sq_LedoitWolf
- prec-sq_MinCovDet
- prec-sq_OAS
- prec-sq_ShrunkCovariance

### Spearman's rank correlation coefficient
- spearmanr-sq
- spearmanr

### Kendall's rank correlation coefficient
- kendalltau-sq
- kendalltau

### Cross-correlation
- xcorr_max_sig-True
- xcorr-sq_max_sig-True
- xcorr_mean_sig-True
- xcorr-sq_mean_sig-True
- xcorr_mean_sig-False
- xcorr-sq_mean_sig-False

## Distance
### Pairwise distance
- pdist_euclidean
- pdist_cityblock
- pdist_cosine
- pdist_chebyshev
- pdist_canberra
- pdist_braycurtis

### Distance correlation
- dcorr
- dcorr_biased

### Hilbert-Schmidt indepedence criterion
- hsic
- hsic_biased

### Heller-Heller-Gorfine independence criterion
- hhg

### Cross-multiscale graph correlation
- mgcx_maxlag-1
- mgcx_maxlag-10

### Cross-distance correlation
- dcorrx_maxlag-1
- dcorrx_maxlag-10

### Dynamic time warping
- dtw
- dtw_constraint-itakura
- dtw_constraint-sakoe-chiba

### Soft dynamic time warping
- softdtw
- softdtw_constraint-itakura
- softdtw_constraint-sakoe-chiba

### Longest common subsequence
- lcss
- lcss_constraint-itakura
- lcss_constraint-sakoe-chiba

### Barycenter
- bary_euclidean_mean
- bary_euclidean_max
- bary_dtw_mean
- bary_dtw_max
- bary_sgddtw_mean
- bary_sgddtw_max
- bary_softdtw_mean
- bary_softdtw_max

### Barycenter squared
- bary-sq_euclidean_mean
- bary-sq_euclidean_max
- bary-sq_dtw_mean
- bary-sq_dtw_max
- bary-sq_sgddtw_mean
- bary-sq_sgddtw_max
- bary-sq_softdtw_mean
- bary-sq_softdtw_max

### Gromov-Wasserstein distance
- gwtau

## Causal
### Additive noise model
- anm

### Conditional distribution similarity fit
- cds

### Regression error-based causal inference
- reci

### Information-geometric causal inference
- igci

### Convergent cross-mapping
- ccm_E-None_mean
- ccm_E-None_max
- ccm_E-None_diff
- ccm_E-1_mean
- ccm_E-1_max
- ccm_E-1_diff
- ccm_E-10_mean
- ccm_E-10_max
- ccm_E-10_diff

## Information theory
### Joint entropy
- je_gaussian
- je_kozachenko
- je_kernel_W-0.5

### Conditional entropy
- ce_gaussian
- ce_kozachenko
- ce_kernel_W-0.5

### Causally conditioned entropy
- cce_gaussian
- cce_kozachenko
- cce_kernel_W-0.5

### Cross-map entropy
- xme_gaussian_k1
- xme_kozachenko_k1
- xme_kernel_W-0.5_k1
- xme_gaussian_k10
- xme_kozachenko_k10
- xme_kernel_W-0.5_k10

### Directed information
- di_gaussian
- di_kozachenko
- di_kernel_W-0.5

### Stochastic interaction
- si_gaussian_k-1
- si_kozachenko_k-1
- si_kernel_W-0.5_k-1

### Mutual information
- mi_gaussian
- mi_kraskov_NN-4
- mi_kraskov_NN-4_DCE
- mi_kernel_W-0.25

### Time-lagged mutual information
- tlmi_gaussian
- tlmi_kraskov_NN-4
- tlmi_kraskov_NN-4_DCE
- tlmi_kernel_W-0.25

### Transfer entropy
- te_kraskov_NN-4_k-max-10_tau-max-4
- te_kraskov_NN-4_DCE_k-max-10_tau-max-4
- te_kraskov_NN-4_DCE_k-2_kt-1_l-1_lt-1
- te_kraskov_NN-4_DCE_k-1_kt-1_l-1_lt-1
- te_kraskov_NN-4_k-1_kt-1_l-1_lt-1
- te_kernel_W-0.25_k-1

### Integrated information
- phi_star_t-1_norm-0
- phi_star_t-1_norm-1
- phi_Geo_t-1_norm-0
- phi_Geo_t-1_norm-1

## Spectral
### Coherence phase
- phase_multitaper_mean_fs-1_fmin-0_fmax-0-5
- phase_multitaper_mean_fs-1_fmin-0_fmax-0-25
- phase_multitaper_mean_fs-1_fmin-0-25_fmax-0-5
- phase_multitaper_max_fs-1_fmin-0_fmax-0-5
- phase_multitaper_max_fs-1_fmin-0_fmax-0-25
- phase_multitaper_max_fs-1_fmin-0-25_fmax-0-5

### Coherence magnitude
- cohmag_multitaper_mean_fs-1_fmin-0_fmax-0-5
- cohmag_multitaper_mean_fs-1_fmin-0_fmax-0-25
- cohmag_multitaper_mean_fs-1_fmin-0-25_fmax-0-5
- cohmag_multitaper_max_fs-1_fmin-0_fmax-0-5
- cohmag_multitaper_max_fs-1_fmin-0_fmax-0-25
- cohmag_multitaper_max_fs-1_fmin-0-25_fmax-0-5

### Imaginary coherence
- icoh_multitaper_mean_fs-1_fmin-0_fmax-0-5
- icoh_multitaper_mean_fs-1_fmin-0_fmax-0-25
- icoh_multitaper_mean_fs-1_fmin-0-25_fmax-0-5
- icoh_multitaper_max_fs-1_fmin-0_fmax-0-5
- icoh_multitaper_max_fs-1_fmin-0_fmax-0-25
- icoh_multitaper_max_fs-1_fmin-0-25_fmax-0-5

### Phase slope index
- psi_multitaper_mean_fs-1_fmin-0_fmax-0-5
- psi_multitaper_mean_fs-1_fmin-0_fmax-0-25
- psi_multitaper_mean_fs-1_fmin-0-25_fmax-0-5
- psi_wavelet_mean_fs-1_fmin-0_fmax-0-5_mean
- psi_wavelet_mean_fs-1_fmin-0_fmax-0-25_mean
- psi_wavelet_mean_fs-1_fmin-0-25_fmax-0-5_mean
- psi_wavelet_max_fs-1_fmin-0_fmax-0-5_max
- psi_wavelet_max_fs-1_fmin-0_fmax-0-25_max
- psi_wavelet_max_fs-1_fmin-0-25_fmax-0-5_max

### Phase locking value
- plv_multitaper_mean_fs-1_fmin-0_fmax-0-5
- plv_multitaper_mean_fs-1_fmin-0_fmax-0-25
- plv_multitaper_mean_fs-1_fmin-0-25_fmax-0-5
- plv_multitaper_max_fs-1_fmin-0_fmax-0-5
- plv_multitaper_max_fs-1_fmin-0_fmax-0-25
- plv_multitaper_max_fs-1_fmin-0-25_fmax-0-5

### Phase lag index
- pli_multitaper_mean_fs-1_fmin-0_fmax-0-5
- pli_multitaper_mean_fs-1_fmin-0_fmax-0-25
- pli_multitaper_mean_fs-1_fmin-0-25_fmax-0-5
- pli_multitaper_max_fs-1_fmin-0_fmax-0-5
- pli_multitaper_max_fs-1_fmin-0_fmax-0-25
- pli_multitaper_max_fs-1_fmin-0-25_fmax-0-5

### Weighted phase lag index 
- wpli_multitaper_mean_fs-1_fmin-0_fmax-0-5
- wpli_multitaper_mean_fs-1_fmin-0_fmax-0-25
- wpli_multitaper_mean_fs-1_fmin-0-25_fmax-0-5
- wpli_multitaper_max_fs-1_fmin-0_fmax-0-5
- wpli_multitaper_max_fs-1_fmin-0_fmax-0-25
- wpli_multitaper_max_fs-1_fmin-0-25_fmax-0-5

### Debiased squared phase lag index
- dspli_multitaper_mean_fs-1_fmin-0_fmax-0-5
- dspli_multitaper_mean_fs-1_fmin-0_fmax-0-25
- dspli_multitaper_mean_fs-1_fmin-0-25_fmax-0-5
- dspli_multitaper_max_fs-1_fmin-0_fmax-0-5
- dspli_multitaper_max_fs-1_fmin-0_fmax-0-25
- dspli_multitaper_max_fs-1_fmin-0-25_fmax-0-5

### Debiased squared weighted phase lag index
- dswpli_multitaper_mean_fs-1_fmin-0_fmax-0-5
- dswpli_multitaper_mean_fs-1_fmin-0_fmax-0-25
- dswpli_multitaper_mean_fs-1_fmin-0-25_fmax-0-5
- dswpli_multitaper_max_fs-1_fmin-0_fmax-0-5
- dswpli_multitaper_max_fs-1_fmin-0_fmax-0-25
- dswpli_multitaper_max_fs-1_fmin-0-25_fmax-0-5

### Pairwise phase consistency
- ppc_multitaper_mean_fs-1_fmin-0_fmax-0-5
- ppc_multitaper_mean_fs-1_fmin-0_fmax-0-25
- ppc_multitaper_mean_fs-1_fmin-0-25_fmax-0-5
- ppc_multitaper_max_fs-1_fmin-0_fmax-0-5
- ppc_multitaper_max_fs-1_fmin-0_fmax-0-25
- ppc_multitaper_max_fs-1_fmin-0-25_fmax-0-5

### Directed transfer function
- dtf_multitaper_mean_fs-1_fmin-0_fmax-0-5
- dtf_multitaper_mean_fs-1_fmin-0_fmax-0-25
- dtf_multitaper_mean_fs-1_fmin-0-25_fmax-0-5
- dtf_multitaper_max_fs-1_fmin-0_fmax-0-5
- dtf_multitaper_max_fs-1_fmin-0_fmax-0-25
- dtf_multitaper_max_fs-1_fmin-0-25_fmax-0-5

### Directed coherence
- dcoh_multitaper_mean_fs-1_fmin-0_fmax-0-5
- dcoh_multitaper_mean_fs-1_fmin-0_fmax-0-25
- dcoh_multitaper_mean_fs-1_fmin-0-25_fmax-0-5
- dcoh_multitaper_max_fs-1_fmin-0_fmax-0-5
- dcoh_multitaper_max_fs-1_fmin-0_fmax-0-25
- dcoh_multitaper_max_fs-1_fmin-0-25_fmax-0-5

### Partial directed coherence
- pdcoh_multitaper_mean_fs-1_fmin-0_fmax-0-5
- pdcoh_multitaper_mean_fs-1_fmin-0_fmax-0-25
- pdcoh_multitaper_mean_fs-1_fmin-0-25_fmax-0-5
- pdcoh_multitaper_max_fs-1_fmin-0_fmax-0-5
- pdcoh_multitaper_max_fs-1_fmin-0_fmax-0-25
- pdcoh_multitaper_max_fs-1_fmin-0-25_fmax-0-5

### Generalised partial directed coherence
- gpdcoh_multitaper_mean_fs-1_fmin-0_fmax-0-5
- gpdcoh_multitaper_mean_fs-1_fmin-0_fmax-0-25
- gpdcoh_multitaper_mean_fs-1_fmin-0-25_fmax-0-5
- gpdcoh_multitaper_max_fs-1_fmin-0_fmax-0-5
- gpdcoh_multitaper_max_fs-1_fmin-0_fmax-0-25
- gpdcoh_multitaper_max_fs-1_fmin-0-25_fmax-0-5

### Direct directed transfer function
- ddtf_multitaper_mean_fs-1_fmin-0_fmax-0-5
- ddtf_multitaper_mean_fs-1_fmin-0_fmax-0-25
- ddtf_multitaper_mean_fs-1_fmin-0-25_fmax-0-5
- ddtf_multitaper_max_fs-1_fmin-0_fmax-0-5
- ddtf_multitaper_max_fs-1_fmin-0_fmax-0-25
- ddtf_multitaper_max_fs-1_fmin-0-25_fmax-0-5

### Spectral Granger causality
- sgc_nonparametric_mean_fs-1_fmin-0_fmax-0-5
- sgc_nonparametric_mean_fs-1_fmin-0_fmax-0-25
- sgc_nonparametric_mean_fs-1_fmin-0-25_fmax-0-5
- sgc_nonparametric_max_fs-1_fmin-0_fmax-0-5
- sgc_nonparametric_max_fs-1_fmin-0_fmax-0-25
- sgc_nonparametric_max_fs-1_fmin-0-25_fmax-0-5
- sgc_parametric_mean_fs-1_fmin-0_fmax-0-5_order-None
- sgc_parametric_mean_fs-1_fmin-0_fmax-0-25_order-None
- sgc_parametric_mean_fs-1_fmin-0-25_fmax-0-5_order-None
- sgc_parametric_mean_fs-1_fmin-1e-05_fmax-0-5_order-1
- sgc_parametric_mean_fs-1_fmin-0_fmax-0-25_order-1
- sgc_parametric_mean_fs-1_fmin-0-25_fmax-0-5_order-1
- sgc_parametric_mean_fs-1_fmin-1e-05_fmax-0-5_order-20
- sgc_parametric_mean_fs-1_fmin-0_fmax-0-25_order-20
- sgc_parametric_mean_fs-1_fmin-0-25_fmax-0-5_order-20
- sgc_parametric_max_fs-1_fmin-1e-05_fmax-0-5_order-None
- sgc_parametric_max_fs-1_fmin-0_fmax-0-25_order-None
- sgc_parametric_max_fs-1_fmin-0-25_fmax-0-5_order-None
- sgc_parametric_max_fs-1_fmin-1e-05_fmax-0-5_order-1
- sgc_parametric_max_fs-1_fmin-0_fmax-0-25_order-1
- sgc_parametric_max_fs-1_fmin-0-25_fmax-0-5_order-1
- sgc_parametric_max_fs-1_fmin-1e-05_fmax-0-5_order-20
- sgc_parametric_max_fs-1_fmin-0_fmax-0-25_order-20
- sgc_parametric_max_fs-1_fmin-0-25_fmax-0-5_order-20

## Miscellaneous
### Linear model fit
- lmfit_Ridge
- lmfit_Lasso
- lmfit_SGDRegressor
- lmfit_ElasticNet
- lmfit_BayesianRidge

### Gaussian process model fit
- gpfit_DotProduct
- gpfit_RBF

### Cointegration
- coint_johansen_max_eig_stat_order-0_ardiff-10
- coint_johansen_trace_stat_order-0_ardiff-10
- coint_johansen_max_eig_stat_order-0_ardiff-1
- coint_johansen_trace_stat_order-0_ardiff-1
- coint_johansen_max_eig_stat_order-1_ardiff-10
- coint_johansen_trace_stat_order-1_ardiff-10
- coint_johansen_max_eig_stat_order-1_ardiff-1
- coint_johansen_trace_stat_order-1_ardiff-1
- coint_aeg_tstat_trend-c_autolag-aic_maxlag-10
- coint_aeg_tstat_trend-ct_autolag-aic_maxlag-10
- coint_aeg_tstat_trend-ct_autolag-bic_maxlag-10

### Power envelope correlation
- pec
- pec_orth
- pec_log
- pec_orth_log
- pec_orth_abs
- pec_orth_log_abs