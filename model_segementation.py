import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

# ================================
# Load & Clean Data
# ================================
# Load dataset from Excel file
df = pd.read_excel('premiums.xlsx')
print(df.head())

df_young=df[df.Age<=25]
df_rest=df[df.Age>25]
print(df_young.shape,df_rest.shape)

df_young.to_excel('premiums_young.xlsx',index=False)
df_rest.to_excel('premiums_rest.xlsx',index=False)
