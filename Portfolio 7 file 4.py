# -*- coding: utf-8 -*-
"""
Cleaned Titanic Analysis Script
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import math
from functools import reduce
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, IterativeImputer

# ------------------------------------------------
# Load Data
# ------------------------------------------------
file_path = "titanic_dataset_original.csv"
df_original = pd.read_csv(file_path)
df = df_original.copy()

# ------------------------------------------------
# Missing Value Analysis
# ------------------------------------------------
missing_counts = df.isnull().sum()
missing_data = missing_counts[missing_counts > 0]
missing_percentage = ((missing_data / len(df)) * 100).round(1)
missing_dtypes = df[missing_data.index].dtypes

missing_summary = pd.DataFrame({
    "Missing Values": missing_data,
    "Percentage (%)": missing_percentage,
    "Data Type": missing_dtypes
})
print("Detailed Missing Data Summary:\n", missing_summary)

plt.figure(figsize=(12, 6))
missing_counts[missing_counts > 0].plot(kind="bar", color="crimson")
plt.title("Missing Values per Column")
plt.show()

# ------------------------------------------------
# Missing Value Analysis
# ------------------------------------------------
missing_counts = df.isnull().sum()
missing_data = missing_counts[missing_counts > 0]
missing_percentage = ((missing_data / len(df)) * 100).round(1)
missing_dtypes = df[missing_data.index].dtypes

missing_summary = pd.DataFrame({
    "Missing Values": missing_data,
    "Percentage (%)": missing_percentage,
    "Data Type": missing_dtypes
})
print("Detailed Missing Data Summary:\n", missing_summary)

plt.figure(figsize=(12, 6))
missing_counts[missing_counts > 0].plot(kind="bar", color="crimson")
plt.title("Missing Values per Column")
plt.show()

sns.heatmap(df[['age', 'embarked','boat','cabin','boat','body', 'home.dest']].isnull(), cbar=False)
plt.title("MAR Missingness (Before Imputation)")
plt.show()


#Modify Dataset

# Move 'Survived' to be the first column
survived_col = df.pop('survived')
df.insert(0, 'survived', survived_col)

# Create 'Deck' from cabin
df['deck'] = df['cabin'].str.split().str[0].str[0]

# Drop rows where 'age' missing and convert to int
#df = df.dropna(subset=['age'])
df['age'] = df['age'].fillna(df['age'].median()) # can turn this on when dealing with no age data
df['age'] = df['age'].fillna(0).astype(int)

# Drop non useful columns
df.drop(columns=['name','ticket','cabin','body','home.dest'], inplace=True)

# fill missing value for embark
df['embarked']=df['embarked'].fillna('S')
# fill missing fare
df['fare']=df['fare'].fillna(df['fare'].median())

# Create features
df['who'] = df['sex'].map({'male': 'man', 'female': 'woman'})
df['male_test'] = df['sex'].map({'male': '1', 'female': '0'})
df['female_test'] = df['sex'].map({'male': '0', 'female': '1'})
df['adult_male'] = (df['who'] == 'man') & (df['age'] > 18)
df['embarked'] = df['embarked'].str.strip()
df['embark_town'] = df['embarked'].map({'S': 'Southampton','C': 'Cherbourg','Q': 'Queenstown'})
df['alive'] = df['survived'].map({1: 'yes', 0: 'no'})
df['alone'] = (df['sibsp'] == 0) & (df['parch'] == 0)
df['life_boat'] = df['boat'].apply(lambda x: 'yes' if pd.notna(x) else 'no')
df['life_boat_test'] = df['boat'].apply(lambda x: '1' if pd.notna(x) else '0')

# Save revised dataset
df.to_csv("titanic_dataset_revised.csv", index=False)
print("df saved to titanic_dataset_revised.csv")

# ------------------------------------------------
# Missing Value Analysis
# ------------------------------------------------
missing_counts = df.isnull().sum()
missing_data = missing_counts[missing_counts > 0]
missing_percentage = ((missing_data / len(df)) * 100).round(1)
missing_dtypes = df[missing_data.index].dtypes

missing_summary = pd.DataFrame({
    "Missing Values": missing_data,
    "Percentage (%)": missing_percentage,
    "Data Type": missing_dtypes
})
print("Detailed Missing Data Summary:\n", missing_summary)

plt.figure(figsize=(12, 6))
missing_counts[missing_counts > 0].plot(kind="bar", color="crimson")
plt.title("Missing Values per Column")
plt.show()

sns.heatmap(df[['age', 'embarked','boat','deck', 'embark_town']].isnull(), cbar=False)
plt.title("MAR Missingness (Before Imputation)")
plt.show()

# ------------------------------------------------
# Merge Sort Helpers
# ------------------------------------------------
def merge_with_indices(left_arr, right_arr, left_indices, right_indices):
    result = []
    result_indices = []
    i = j = 0
    while i < len(left_arr) and j < len(right_arr):
        if left_arr[i] <= right_arr[j]:
            result.append(left_arr[i])
            result_indices.append(left_indices[i])
            i += 1
        else:
            result.append(right_arr[j])
            result_indices.append(right_indices[j])
            j += 1
    # Append remaining elements
    result.extend(left_arr[i:])
    result_indices.extend(left_indices[i:])
    result.extend(right_arr[j:])
    result_indices.extend(right_indices[j:])
    return result, result_indices

def merge_sort_indices(arr, original_indices=None):
    if original_indices is None:
        original_indices = list(range(len(arr)))  # initialize at top level
    if len(arr) <= 1:
        return arr, original_indices
    mid = len(arr) // 2
    left_arr, left_indices = merge_sort_indices(arr[:mid], original_indices[:mid])
    right_arr, right_indices = merge_sort_indices(arr[mid:], original_indices[mid:])
    return merge_with_indices(left_arr, right_arr, left_indices, right_indices)
# ------------------------------------------------
# Sorted Age-Survival CSV
# ------------------------------------------------
df_filtered = df.dropna(subset=['age', 'survived']).reset_index(drop=True)
age_list = df_filtered['age'].tolist()
sorted_ages, sorted_indices = merge_sort_indices(age_list)
df_sorted_age = df_filtered.iloc[sorted_indices].reset_index(drop=True)

# Drop specified columns to produce a datframe for machine learning
columns_to_drop = ['embarked', 'boat', 'who', 'deck','male_test', 'female_test', 'adult_male', 'life_boat_test']
df_sorted_age_cleaned = df_sorted_age.drop(columns=columns_to_drop)

df_sorted_age_cleaned.to_csv("titanic_age_sorted.csv", index=False)
print("CSV file 'titanic_age_sorted.csv' saved successfully!")
# ------------------------------------------------
# Pie Chart: Overall Survival Percentage
# ------------------------------------------------
plt.figure(figsize=(6, 6))
df['survived'].value_counts().plot.pie(
    autopct="%1.1f%%",
    labels=["Not Survived", "Survived"],
    colors=["pink", "skyblue"],
    shadow=True
)
plt.title("Overall Survival Percentage")
plt.ylabel("")  # Remove y-axis label for cleaner appearance
plt.show()
# ------------------------------------------------
# Age Group Analysis
# ------------------------------------------------
df_age_valid = df.dropna(subset=['age', 'sex', 'survived']).copy()
bins = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
labels = ['0-5', '6-10', '11-20', '21-30', '31-40', '41-50', '51-60', '61-70', '71-80', '81-90']
df_age_valid['age_bin'] = pd.cut(df_age_valid['age'], bins=bins, labels=labels, right=True)
survival_by_age_gender = df_age_valid.groupby(['age_bin', 'sex'])['survived'].mean().reset_index()

plt.figure(figsize=(12, 6))
sns.barplot(data=survival_by_age_gender, x='age_bin', y='survived', hue='sex', palette='Set1')
plt.title('Survival Rate by Age Group and Gender')
plt.ylim(0, 1)
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
plt.show()
#

# ------------------------------------------------
# Violin Plot: Age Distribution among Survived & Not Survived
# ------------------------------------------------
plt.figure(figsize=(10, 6))
sns.violinplot(x="survived", y="age", hue="sex", data=df, palette="coolwarm", inner="quartile")
plt.title("Age Distribution of Survived & Non-Survived Passengers")
plt.xlabel("Survival (0 = No, 1 = Yes)")
plt.ylabel("Age")
plt.legend(title='Sex')
plt.show()
#

# Swarm Plot: Fare vs Survival
sns.swarmplot(x="survived", y="fare",hue="pclass",data=df, palette="coolwarm")
plt.title("Fare vs Survival")
plt.xlabel('Survival')
plt.show()

# # Swarm Plot: Fare vs life boat priority
# sns.swarmplot(x="boat", y="fare",hue="pclass",data=df, palette="coolwarm")
# plt.title("fare vs boat")
# plt.xlabel('boat')
# plt.show()

# ------------------------------------------------
# Summary: People in Lifeboats by Passenger Class
# ------------------------------------------------

# Filter passengers who were in a lifeboat (non-null 'boat')
lifeboat_passengers = df_original[df_original['boat'].notnull()]

# Group by passenger class and count
lifeboat_summary = lifeboat_passengers.groupby('pclass').size().reset_index(name='count')
lifeboat_summary['class_label'] = lifeboat_summary['pclass'].map({
    1: 'First Class',
    2: 'Second Class',
    3: 'Third Class'
})

print("Lifeboat Occupancy by Class:\n", lifeboat_summary)

# Optional: Bar Plot for Visual Summary
plt.figure(figsize=(8, 5))
sns.barplot(data=lifeboat_summary, x='class_label', y='count', palette='Blues')
plt.title("Number of Passengers in Lifeboats by Class")
plt.xlabel("Passenger Class")
plt.ylabel("Count in Lifeboats")
plt.show()

# ------------------------------------------------
# Class-Based Survival
# ------------------------------------------------
df_class = df.dropna(subset=['deck']).reset_index(drop=True)
aggregate_survival_by_class = df_class.groupby('pclass')['survived'].mean().reset_index()
aggregate_survival_by_class['class_label'] = aggregate_survival_by_class['pclass'].map({1:'First Class',2:'Second Class',3:'Third Class'})
print(aggregate_survival_by_class)

plt.figure(figsize=(8, 5))
sns.barplot(data=aggregate_survival_by_class, x='class_label', y='survived', palette='viridis')
plt.title('Survival Rate by Passenger Class')
plt.ylim(0, 1)
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
plt.show()

# ------------------------------------------------
# Fare Analysis
# ------------------------------------------------
def average_fare_per_class(df):
    avg_fare = df.groupby('pclass')['fare'].mean().reset_index()
    avg_fare['class_label'] = avg_fare['pclass'].map({1: 'First Class', 2: 'Second Class', 3: 'Third Class'})
    return avg_fare

avg_fare_per_class = average_fare_per_class(df)
print(avg_fare_per_class)

plt.figure(figsize=(8, 6))
sns.barplot(x='class_label', y='fare', data=avg_fare_per_class, palette='viridis')
plt.title('Average Fare Cost per Passenger Class')
plt.show()
# 
# ------------------------------------------------
# Survival Rate by Passenger Class and Gender
# ------------------------------------------------
survival_rates_gender = df.groupby(['pclass', 'sex'])['survived'].mean().reset_index()
survival_rates_gender['class_label'] = survival_rates_gender['pclass'].map({
    1: 'First Class', 
    2: 'Second Class', 
    3: 'Third Class'
})

plt.figure(figsize=(10, 6))
sns.barplot(data=survival_rates_gender, x='class_label', y='survived', hue='sex', palette='Set2')
plt.title('Survival Rate by Passenger Class and Gender')
plt.xlabel('Passenger Class')
plt.ylabel('Survival Rate')
plt.ylim(0, 1)
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))  
plt.legend(title='Gender')
plt.show()

# ------------------------------------------------
# Family Members Who Lost a Sibling (by Gender)
# ------------------------------------------------
# Filter valid rows
df_valid_sibsp = df.dropna(subset=['sibsp', 'sex', 'survived'])

# Total siblings/spouses per gender
total_siblings = df_valid_sibsp.groupby('sex')['sibsp'].sum().reset_index(name='total_siblings')

# Siblings/spouses lost (where passenger did not survive)
siblings_lost = df_valid_sibsp[df_valid_sibsp['survived'] == 0].groupby('sex')['sibsp'].sum().reset_index(name='siblings_lost')

# Merge
siblings_loss_summary = pd.merge(total_siblings, siblings_lost, on='sex', how='left')
siblings_loss_summary['siblings_lost'] = siblings_loss_summary['siblings_lost'].fillna(0)

print("Siblings lost summary:\n", siblings_loss_summary)

# Plot
plt.figure(figsize=(8,6))
sns.barplot(data=siblings_loss_summary.melt(id_vars='sex', value_vars=['total_siblings','siblings_lost'],
                                            var_name='Relation', value_name='Count'),
            x='Relation', y='Count', hue='sex', palette='Set2')

plt.title('Total number of Siblings who Lost Siblings by Gender')
plt.xlabel('Category')
plt.ylabel('Number of Family Members')
plt.show()

# ------------------------------------------------
# Parents/Children Lost by Gender (using parch + alive)
# ------------------------------------------------
# Filter valid rows
df_valid_parch = df.dropna(subset=['parch', 'sex', 'alive'])

# Total parents/children per gender
total_siblings_parents = df_valid_parch.groupby('sex')['parch'].sum().reset_index(name='total_siblings_parents')

# Parents/children lost (alive == 'no')
parents_siblings_lost = df_valid_parch[df_valid_parch['alive'] == 'no'].groupby('sex')['parch'].sum().reset_index(name='parents_siblings_lost')

# Merge summary1
parents_loss_summary = pd.merge(total_siblings_parents, parents_siblings_lost, on='sex', how='left')
# %%
parents_loss_summary['parents_siblings_lost'] = parents_loss_summary['parents_siblings_lost'].fillna(0)


print("Parents/children lost summary:\n", parents_loss_summary)

# Plot
plt.figure(figsize=(8,6))
sns.barplot(
    data=parents_loss_summary.melt(id_vars='sex', value_vars=['total_siblings_parents','parents_siblings_lost'],
                                   var_name='Relation', value_name='Count'),
    x='Relation', y='Count', hue='sex', palette='Set2'
)
plt.title('Total number of family members who lost a parent or sibling')
plt.xlabel('Category')
plt.ylabel('Number of Family Members')
plt.show()

## Filter all passengers under 18
under_18 = df[df['age'] < 18]

# Total males and females under 18
total_young_males = len(under_18[under_18['sex'] == 'male'])
total_young_females = len(under_18[under_18['sex'] == 'female'])

# Survivors under 18
young_males_survived = under_18[(under_18['sex'] == 'male') & (under_18['survived'] == 1)]
young_females_survived = under_18[(under_18['sex'] == 'female') & (under_18['survived'] == 1)]

num_young_males_survived = len(young_males_survived)
num_young_females_survived = len(young_females_survived)

# Print results
print(f"Total males under 18: {total_young_males}")
print(f"Total females under 18: {total_young_females}")
print(f"Surviving males under 18: {num_young_males_survived}")
print(f"Surviving females under 18: {num_young_females_survived}")

# Prepare data for plot
plot_df = pd.DataFrame({
    'Gender': ['Male', 'Male', 'Female', 'Female'],
    'Status': ['Total', 'Survived', 'Total', 'Survived'],
    'Count': [total_young_males, num_young_males_survived, total_young_females, num_young_females_survived]
})

# Plot
plt.figure(figsize=(8, 6))
sns.barplot(data=plot_df, x='Gender', y='Count', hue='Status', palette={'Total': 'lightgray', 'Survived': 'skyblue'})
plt.title('Under-18 Passengers: Total vs Survived by Gender')
plt.ylabel('Number of Passengers')
plt.show()

# Convert DataFrame to list of dicts for lambda+filter use
records = df.to_dict('records')

# Total males under 18
total_young_males = len(list(filter(lambda row: row['sex'] == 'male' and row['age'] < 18, records)))

# Total females under 18
total_young_females = len(list(filter(lambda row: row['sex'] == 'female' and row['age'] < 18, records)))

# Males under 18 who survived
young_males_survived = len(list(filter(lambda row: row['sex'] == 'male' and row['age'] < 18 and row['survived'] == 1, records)))

# Females under 18 who survived
young_females_survived = len(list(filter(lambda row: row['sex'] == 'female' and row['age'] < 18 and row['survived'] == 1, records)))

# Print results
print(f"Total males under 18: {total_young_males}")
print(f"Total females under 18: {total_young_females}")
print(f"Surviving males under 18: {young_males_survived}")
print(f"Surviving females under 18: {young_females_survived}")

# Prepare data for plot
plot_df = pd.DataFrame({
    'Gender': ['Male', 'Male', 'Female', 'Female'],
    'Status': ['Total', 'Survived', 'Total', 'Survived'],
    'Count': [total_young_males, young_males_survived, total_young_females, young_females_survived]
})

# Plot
plt.figure(figsize=(8, 6))
sns.barplot(data=plot_df, x='Gender', y='Count', hue='Status', palette={'Total': 'lightgray', 'Survived': 'skyblue'})
plt.title('Under-18 Passengers: Total vs Survived by Gender')
plt.ylabel('Number of Passengers')
plt.show()
    


# Convert DataFrame to list of dictionaries
records = df.to_dict('records')

# Reducer function to count survivors under 18 by gender
def survivor_reducer(acc, row):
    if row['age'] < 18 and row['survived'] == 1:
        gender = row['sex']
        acc[gender] = acc.get(gender, 0) + 1
    return acc

# Use reduce to accumulate counts
survivors_under_18_by_gender = reduce(survivor_reducer, records, {})

# Print the result
print("Survivors under 18 by gender:")

print(survivors_under_18_by_gender)
# Convert to DataFrame for plotting
plot_df = pd.DataFrame({
    'Gender': list(survivors_under_18_by_gender.keys()),
    'Survived_U18': list(survivors_under_18_by_gender.values())
})

# Plot
plt.figure(figsize=(6, 4))
sns.barplot(data=plot_df, x='Gender', y='Survived_U18', palette='pastel')
plt.title('Survivors Under 18 by Gender (Using reduce)')
plt.ylabel('Number of Survivors')
plt.show()

#Determine the survival rate for people who were alone vs had a parent and sibling
# Convert DataFrame to list of dicts for reduce()
records = df.to_dict('records')

# Reducer function
def survivor_group_reducer(acc, row):
    has_family = row['parch'] > 0 or row['sibsp'] > 0
    group = 'With Parent/Sibling' if has_family else 'Alone'
    
    # Count total
    acc[group]['total'] += 1
    
    # Count survivors
    if row['survived'] == 1:
        acc[group]['survived'] += 1
    return acc

# Initialize accumulator
initial = {
    'Alone': {'total': 0, 'survived': 0},
    'With Parent/Sibling': {'total': 0, 'survived': 0}
}

# Apply reduce
result = reduce(survivor_group_reducer, records, initial)

# Prepare DataFrame for plotting
plot_df = pd.DataFrame([
    {'Group': 'Alone', 'Status': 'Total', 'Count': result['Alone']['total']},
    {'Group': 'Alone', 'Status': 'Survived', 'Count': result['Alone']['survived']},
    {'Group': 'With Parent/Sibling', 'Status': 'Total', 'Count': result['With Parent/Sibling']['total']},
    {'Group': 'With Parent/Sibling', 'Status': 'Survived', 'Count': result['With Parent/Sibling']['survived']},
])

# Plot
plt.figure(figsize=(8, 6))
sns.barplot(data=plot_df, x='Group', y='Count', hue='Status', palette={'Total': 'lightgray', 'Survived': 'skyblue'})
plt.title('Survival Comparison: Alone vs With Parent/Sibling')
plt.ylabel('Number of Passengers')
plt.show()


# Count of passengers where 'boat' column is not null
num_in_boat = df_original['boat'].notnull().sum()

print(f"Number of people who were in a boat: {num_in_boat}")



# Filter: survived == 1 and boat is null
not_in_boat_survivors = df_original[(df_original['survived'] == 1) & (df_original['boat'].isnull())]

# Count
num_not_in_boat_survivors = len(not_in_boat_survivors)

print(f"Number of survivors not in a boat: {num_not_in_boat_survivors}")
#-------------------------------------------------------------------#
plt.figure(figsize=(8, 6))
sns.violinplot(data=df, x='life_boat', y='fare', palette='coolwarm', inner='quartile')
plt.title('Fare Distribution: In Life Boat vs Not')
plt.xlabel('In Life Boat')
plt.ylabel('Fare Paid')
plt.show()
#--------------------------------------------------------------------#
plt.figure(figsize=(10, 6))
sns.swarmplot(data=df, x='life_boat', y='fare', hue='pclass', palette='Set2')
plt.title('Fare Paid vs Life Boat Allocation by Class')
plt.xlabel('In Life Boat')
plt.ylabel('Fare Paid')
plt.legend(title='Class')
plt.show()

#-------------------------------------------------------------------#

# Heatmap: Correlation of Survival with Other Features
plt.figure(figsize=(8,6))
sns.heatmap(df[["survived", "pclass", "fare","age","male_test","female_test","life_boat_test","alone"]].corr(), annot=True, cmap="flare", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.show()
#-------------------------------------------------------------------#
# Group data: total passengers and total survivors per class
passenger_counts = df.groupby('pclass').size().reset_index(name='total_passengers')
survivor_counts = df[df['survived'] == 1].groupby('pclass').size().reset_index(name='survivors')

# Merge both counts
class_summary = pd.merge(passenger_counts, survivor_counts, on='pclass')
class_summary['class_label'] = class_summary['pclass'].map({1: 'First Class', 2: 'Second Class', 3: 'Third Class'})

# Melt for seaborn compatibility
class_summary_melted = class_summary.melt(id_vars='class_label', 
                                          value_vars=['total_passengers', 'survivors'],
                                          var_name='Status', value_name='Count')

# Plot
plt.figure(figsize=(10, 6))
sns.barplot(data=class_summary_melted, x='class_label', y='Count', hue='Status',
            palette={'total_passengers': 'lightgray', 'survivors': 'skyblue'})
plt.title('Total Passengers vs Survivors by Class')
plt.xlabel('Passenger Class')
plt.ylabel('Number of Passengers')
plt.legend(title='Group')
plt.show()


# ------------------------------------------------