# -*- coding: utf-8 -*-
"""
Created on Wed Mar 26 04:51:46 2025

@author: hongf
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

# Intentional mistake: wrong URL for Titanic dataset
DATA_URL = "https://raw.githubusercontent.com/20134571/Titanic/main/titanic_dataset_original.csv"


def load_data():
    # Load the Titanic dataset
    df = pd.read_csv(DATA_URL)
   
    
    # Introduce NaNs intentionally
    df.loc[5:10, 'age'] = np.nan
    
    return df

def preprocess(df):
    # Drop irrelevant columns
    df = df.drop(columns=['name', 'ticket', 'cabin'])  # OK
    df['age'] = df['age'].fillna(df['age'].median()).astype(int)
    df['fare'] = df['fare'].fillna(df['fare'].median()).astype(int)
    df = df.dropna(subset=['survived'])
    
    # Intentional logic error: fill missing 'Age' with median AFTER scaling
    scaler = StandardScaler()
    df['age'] = scaler.fit_transform(df[['age']])  # NaNs still exist here (removed above() with line 32
    # Encoding categorical variables - mistake in column selection
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    
    encoded = encoder.fit_transform(df[['sex', 'embarked']])# do we ned to add missing_values=np.nan
    #encoded_df = pd.DataFrame(encoded)  # No column names, index mismatch
    # Create DataFrame with proper column names and matching index
    encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(['sex', 'embarked']),
                          index=df.index)
    # Combine encoded features with numerical features - misaligned index
    df = pd.concat([df[['survived','age', 'fare', 'pclass']], encoded_df], axis=1)

    # Intentional: label column misnamed
    X = df.drop(columns=['survived'])
    y = df['survived']  # Should be from original df, not the modified one without 'Survived'
    print(X.shape)
    print(y.shape)
    return train_test_split(X, y, test_size=0.3, random_state=1)

def train_and_evaluate(X_train, X_test, y_train, y_test):
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))

    print("\nClassification Report:")
    print(classification_report(y_test, preds))

if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test = preprocess(df)
    train_and_evaluate(X_train, X_test, y_train, y_test)
