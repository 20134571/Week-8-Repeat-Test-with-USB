# -*- coding: utf-8 -*-
"""
Created on Wed Mar 26 04:51:46 2025

@author: hongf
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
confusion_matrix, classification_report, 
accuracy_score,precision_recall_curve, auc
)
from imblearn.over_sampling import SMOTE
# Intentional mistake: wrong URL for Titanic dataset
#DATA_URL = "https://raw.githubusercontent.com/20134571/Titanic/main/titanic_dataset_original.csv"
DATA_URL = "https://raw.githubusercontent.com/20134571/Week-8/main/titanic_age_sorted_clean.csv"

# Step 1: Load dataset
#df = pd.read_csv('titanic_age_sorted_clean')


def load_data():
    # Load the Titanic dataset
    # df = pd.read_csv(DATA_URL)
    df = pd.read_csv(DATA_URL)    
    # Introduce NaNs intentionally
    df.loc[5:10, 'age'] = np.nan
      
    return df

def clean_data(df):
    #Safeguard:Check for required column
    assert 'age' in df.columns,"'age' column is missing!"
    assert not df['age'].isnull().all(),"All age values are NaN!"
    
    assert 'survived' in df.columns, "'survived' column is missing!"
    assert not df['survived'].isnull().all(), "All survived values are NaN!"
    
    assert df['age'].isnull().any(), "Age has a NaN!"
    
    return df.dropna(subset=['age','survived'])


def preprocess(df):
    # Drop irrelevant columns
    #df = df.drop(columns=['name', 'ticket', 'cabin'])  # OK
    df['age'] = df['age'].fillna(df['age'].median()).astype(int)
    df['fare'] = df['fare'].fillna(df['fare'].median()).astype(int)
    #df = df.dropna(subset=['survived'])
  
    # Create a single scaler for both age and fare
    scaler = StandardScaler()
    df[['age', 'fare']] = scaler.fit_transform(df[['age', 'fare']])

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
#    print(X.shape)
#    print(y.shape)
#    return train_test_split(X, y, test_size=0.3, random_state=1)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

    return X_train, X_test, y_train, y_test, encoder, scaler


def train_and_evaluate(X_train, X_test, y_train, y_test):
    # Apply SMOTE for balance
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    model = LogisticRegression(max_iter=2000 , class_weight="balanced")
    model.fit(X_train_res, y_train_res)

    preds = model.predict(X_test)             
    # Store the confusion matrix
    cm = confusion_matrix(y_test, preds)     
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))

    print("\nClassification Report:")
    print(classification_report(y_test, preds))

    # Print Accuracy Score
    acc = accuracy_score(y_test, preds)
    print(f"\nAccuracy Score: {acc:.4f}")

    # Extract values from confusion matrix
    tn, fp, fn, tp = cm.ravel()

    # Plot bar chart
    labels = ['True Negatives', 'False Positives', 'False Negatives', 'True Positives']
    values = [tn, fp, fn, tp]
    colors = ['skyblue', 'orange', 'red', 'green']

    plt.figure(figsize=(8, 5))
    plt.bar(labels, values, color=colors)
    plt.title('Prediction Outcomes')
    plt.ylabel('Number of Cases')
    plt.tight_layout()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()
    # Get predicted probabilities (for class 1)
    y_probs = model.predict_proba(X_test)[:, 1]

    # Compute precision, recall
    precision, recall, thresholds = precision_recall_curve(y_test, y_probs)
    pr_auc = auc(recall, precision) 

    # Plot
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, marker='.', label=f'PR curve (AUC={pr_auc:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Tradeoff')
    plt.legend()
    plt.show()

    return model  # 🔁 return trained model

def ask_user_and_predict(model, encoder, scaler):
    print("\n=== Passenger Survival Prediction ===")
    
    # Ask questions
    age = float(input("Enter passenger Age (years): "))
    fare = float(input("Enter passenger Fare (ticket price): "))
    pclass = int(input("Enter passenger class (1 = 1st, 2 = 2nd, 3 = 3rd): "))
    sex = input("Enter passenger Sex (male/female): ").lower()
    embarked = input("Enter Embarked port (C = Cherbourg, Q = Queenstown, S = Southampton): ").upper()
    
    # Build dataframe
    df = pd.DataFrame([{
        "age": age,
        "fare": fare,
        "pclass": pclass,
        "sex": sex,
        "embarked": embarked
    }])

    # Scale numeric
    df[['age', 'fare']] = scaler.transform(df[['age', 'fare']])

    # Encode categorical
    encoded = encoder.transform(df[['sex', 'embarked']])
    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(['sex', 'embarked']),
        index=df.index
    )

    # Combine
    X_new = pd.concat([df[['age','fare','pclass']], encoded_df], axis=1)

    # Predict
    prob = model.predict_proba(X_new)[0,1]
    pred = int(prob >= 0.5)
    
    
    print(scaler.feature_names_in_)


    # Print result
    print("\nPrediction result:")
    if pred == 1:
        print(f"✅ The passenger is predicted to SURVIVE (probability = {prob:.2f})")
    else:
        print(f"❌ The passenger is predicted NOT to survive (probability = {prob:.2f})")


if __name__ == "__main__":
    df = load_data() # load the raw data
    df = clean_data(df)  #clean the dataset
    X_train, X_test, y_train, y_test, encoder, scaler = preprocess(df)
    model = train_and_evaluate(X_train, X_test, y_train, y_test)

    # Now call the interactive prediction function
    ask_user_and_predict(model, encoder, scaler)
   