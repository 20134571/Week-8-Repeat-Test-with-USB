# -*- coding: utf-8 -*-
## list codes using python use the melbourne house prices filtered in st kilda, create a linear 
# regression model using price as a response variable and building area and type as independent variables.
# Draw a scatter plot with red line indicating the linear regression .the source file ss Melbourne.csv

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Step 1: Load dataset
df = pd.read_csv('melbourne.csv')

# Step 2: Filter to St Kilda and drop missing values
df_stkilda = df[(df['Suburb'] == 'St Kilda') & df['Price'].notnull() & df['BuildingArea'].notnull() & df['Type'].notnull()]

# Step 3: Define features and target
X = df_stkilda[['BuildingArea', 'Type']]
y = df_stkilda['Price']

# Step 4: Create preprocessing pipeline for 'Type'
preprocessor = ColumnTransformer(
    transformers=[('type_enc', OneHotEncoder(drop='first'), ['Type'])],
    remainder='passthrough'  # Keep 'BuildingArea'
)

# Step 5: Create the model pipeline
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# Step 6: Fit the model
pipeline.fit(X, y)

# Step 7: Generate prediction line for the most common type
most_common_type = df_stkilda['Type'].mode()[0]
area_range = np.linspace(df_stkilda['BuildingArea'].min(), df_stkilda['BuildingArea'].max(), 100)
X_line = pd.DataFrame({'BuildingArea': area_range, 'Type': most_common_type})
y_pred_line = pipeline.predict(X_line)

# Step 8: Plot scatter plot and regression line
plt.figure(figsize=(10, 6))
plt.scatter(df_stkilda['BuildingArea'], df_stkilda['Price'], alpha=0.5, label='Data Points')
plt.plot(area_range, y_pred_line, color='red', linewidth=2, label=f'Regression Line (Type: {most_common_type})')
plt.xlabel('Building Area (m²)')
plt.ylabel('Price (AUD)')
plt.title('St Kilda House Prices: Building Area vs Price')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()