# -*- coding: utf-8 -*-
"""
Created on Mon Aug 11 13:41:17 2025

@author: 20134571
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
#import missingno as msno
from sklearn.datasets import fetch_california_housing, load_iris
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, IterativeImputer
#from statsmodels.stats.missing_detection import LittleMCARTest

# Load dataset
titanic = sns.load_dataset('titanic')

# Mean imputation for MCAR
imputer = SimpleImputer(strategy='mean')
titanic['age_mcar_imputed'] = imputer.fit_transform(titanic[['age_mcar']])

# MICE imputation for MAR
mice_imputer = IterativeImputer(max_iter=10, random_state=42)
titanic_mar_imputed = mice_imputer.fit_transform(titanic[['age_mar', 'fare', 'pclass']])

# Plot missingness matrix (post-imputation)
msno.matrix(titanic[['age_mcar', 'age_mcar_imputed']])
plt.title("MCAR Missingness (After Mean Imputation)")
plt.show()

# Compare distributions
plt.figure(figsize=(10, 4))
sns.histplot(titanic['age'], color='blue', label='Original', kde=True, alpha=0.5)
sns.histplot(titanic['age_mcar_imputed'], color='green', label='Imputed', kde=True, alpha=0.5)
plt.title("Original vs. Imputed Age (MCAR)")
plt.legend()
plt.show()
