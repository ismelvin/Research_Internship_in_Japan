from pathlib import Path
import pandas as pd
import numpy as np

here = Path(__file__).resolve().parent / "fc_matrices"

filepath_cov_EmpiricalCovariance = here / "cov_EmpiricalCovariance.csv"
filepath_pearson_correlation = here / "pearson_correlation.csv"
filepath_cov_sq_EmpiricalCovariance = here / "cov-sq_EmpiricalCovariance.csv"
filepath_pearson_correlation_sq = here / "pearson_correlation_sq.csv"
filepath_je_gaussian = here / "je_gaussian.csv"
filepath_joint_differential_entropy = here / "joint_differential_entropy.csv"
filepath_ce_gaussian = here / "ce_gaussian.csv"
filepath_conditional_entropy = here / "conditional_entropy.csv"
filepath_mi_gaussian = here / "mi_gaussian.csv"
filepath_mutual_information = here / "mutual_information.csv"
filepath_cov_GraphicalLasso = here / "cov_GraphicalLasso.csv"

print(filepath_conditional_entropy)

cov_EmpiricalCovariance = pd.read_csv(filepath_cov_EmpiricalCovariance, sep=';', index_col=0).to_numpy()
pearson_correlation = pd.read_csv(filepath_pearson_correlation, sep=';', index_col=0).to_numpy()
cov_sq_EmpiricalCovariance = pd.read_csv(filepath_cov_sq_EmpiricalCovariance, sep=';', index_col=0).to_numpy()
pearson_correlation_sq = pd.read_csv(filepath_pearson_correlation_sq, sep=';', index_col=0).to_numpy()
mi_gaussian = pd.read_csv(filepath_mi_gaussian, sep=';', index_col=0).to_numpy()
mutual_information = pd.read_csv(filepath_mutual_information, sep=';', index_col=0).to_numpy()
je_gaussian = pd.read_csv(filepath_je_gaussian, sep=';', index_col=0).to_numpy()
joint_differential_entropy = pd.read_csv(filepath_joint_differential_entropy, sep=';', index_col=0).to_numpy()
ce_gaussian = pd.read_csv(filepath_ce_gaussian, sep=';', index_col=0).to_numpy()
conditional_entropy = pd.read_csv(filepath_conditional_entropy, sep=';', index_col=0).to_numpy()
cov_GraphicalLasso = pd.read_csv(filepath_cov_GraphicalLasso, sep=';', index_col=0).to_numpy()

np.fill_diagonal(cov_EmpiricalCovariance, 0)
np.fill_diagonal(pearson_correlation, 0)
np.fill_diagonal(cov_sq_EmpiricalCovariance, 0)
np.fill_diagonal(pearson_correlation_sq, 0)
np.fill_diagonal(mi_gaussian, 0)
np.fill_diagonal(mutual_information, 0)
np.fill_diagonal(je_gaussian, 0)
np.fill_diagonal(joint_differential_entropy, 0)
np.fill_diagonal(ce_gaussian, 0)
np.fill_diagonal(conditional_entropy, 0)
np.fill_diagonal(cov_GraphicalLasso, 0)

print(np.all(abs(cov_EmpiricalCovariance - pearson_correlation) < 0.001))
print(np.all(abs(cov_sq_EmpiricalCovariance - pearson_correlation_sq) < 0.01))
print(np.all(abs(je_gaussian - joint_differential_entropy) < 0.000000000001))
print(np.all(abs(ce_gaussian - conditional_entropy) < 0.000000000001))
print(np.all(abs(mi_gaussian - mutual_information) < 0.000000000001))
print(np.all(abs(cov_GraphicalLasso - pearson_correlation) < 10))