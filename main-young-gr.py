# ================================
# Import Necessary Libraries
# ================================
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
df = pd.read_excel('premiums_young_with_gr.xlsx')

# Clean column names: replace spaces with underscores and convert to lowercase
df.columns = df.columns.str.replace(" ", "_").str.lower()

# Handle missing values
print(df.isna().sum())          # Check missing
df.dropna(inplace=True)         # Drop missing rows
print(df.isna().sum())          # Verify

# Handle duplicate rows
print(df.duplicated().sum())    # Count duplicates
df.drop_duplicates(inplace=True)
print(df.duplicated().sum())    # Verify

# Display numeric statistics
print(df.describe())

# ================================
# Data Quality Fixes
# ================================
# Fix negative dependants (data entry errors)
df['number_of_dependants'] = abs(df['number_of_dependants'])

# Remove unrealistic ages (>100)
df1 = df[df.age <= 100].copy()

# Remove extreme income outliers (top 0.1%)
quantile_threshold = df1.income_lakhs.quantile(0.999)
df2 = df1[df1.income_lakhs <= quantile_threshold].copy()

# ================================
# Feature Engineering
# ================================
# Clean inconsistent smoking status values
df2['smoking_status'].replace({
    'Smoking=0': 'No Smoking',
    'Does Not Smoke': 'No Smoking',
    'Not Smoking': 'No Smoking'
}, inplace=True)

# Convert medical history → risk score
risk_scores = {
    'diabetes': 6, 'heart disease': 8,
    'high blood pressure': 6, 'thyroid': 5,
    'no disease': 0, 'none': 0
}
df2[['disease1','disease2']] = df2['medical_history'].str.split(" & ", expand=True).apply(lambda x: x.str.lower())
df2.fillna({'disease1': 'none', 'disease2': 'none'}, inplace=True)
df2['total_risk_score'] = df2['disease1'].map(risk_scores) + df2['disease2'].map(risk_scores)

# Normalize risk score (0–1)
df2['normalized_score'] = (df2['total_risk_score'] - df2['total_risk_score'].min()) / \
                          (df2['total_risk_score'].max() - df2['total_risk_score'].min())

# Encode ordinal categorical features
df2['insurance_plan'] = df2['insurance_plan'].map({'Bronze':1, 'Silver':2, 'Gold':3})
df2['income_level']   = df2['income_level'].map({'10L':1, '10L-25L':2, '25L-40L':3, '>40L':4})

# One-hot encode nominal categorical variables
nominal_cols = ['gender','region','marital_status','bmi_category','smoking_status','employment_status']
df3 = pd.get_dummies(df2, columns=nominal_cols, drop_first=True, dtype=int)

# Drop unnecessary intermediate columns
df4 = df3.drop(['medical_history','disease1','disease2','total_risk_score'], axis=1)

# ================================
# Features & Target
# ================================
X = df4.drop('annual_premium_amount', axis=1)
y = df4['annual_premium_amount']

# Scale selected numeric features
cols_to_scale = ['age','number_of_dependants','income_level','income_lakhs','insurance_plan','genetical_risk']
scaler = MinMaxScaler()
X[cols_to_scale] = scaler.fit_transform(X[cols_to_scale])
X_full = X.copy()
# Drop collinear feature (based on VIF check)
X_reduced = X.drop('income_level', axis=1)

# ================================
# Train-Test Split
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X_reduced, y, test_size=0.3, random_state=10
)

print("X_train:", X_train.shape, " | X_test:", X_test.shape)
print("y_train:", y_train.shape, " | y_test:", y_test.shape)

# ================================
# Linear Regression
# ================================
model_lr = LinearRegression()
model_lr.fit(X_train, y_train)

print("\nLinear Regression R² (Train/Test):", 
      model_lr.score(X_train, y_train), "|", model_lr.score(X_test, y_test))

# Coefficient importance
coef_df = pd.DataFrame(model_lr.coef_, index=X_test.columns, columns=['Coefficients'])
coef_df = coef_df.sort_values(by='Coefficients', ascending=True)

# ================================
# Ridge Regression
# ================================
model_rg = Ridge(alpha=10)
model_rg.fit(X_train, y_train)
print("\nRidge R² (Train/Test):", 
      model_rg.score(X_train, y_train), "|", model_rg.score(X_test, y_test))

# ================================
# XGBoost
# ================================
model_xgb = XGBRegressor()
model_xgb.fit(X_train, y_train)

print("\nXGBoost R² (Train/Test):", 
      model_xgb.score(X_train, y_train), "|", model_xgb.score(X_test, y_test))

# Evaluate performance
y_pred = model_xgb.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
print("XGBoost MSE:", mse)
print("XGBoost RMSE:", rmse)

# ================================
# Hyperparameter Tuning (RandomizedSearchCV)
# ================================
param_grid = {
    'n_estimators': [20, 40, 50],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 4, 5]
}
random_search = RandomizedSearchCV(
    model_xgb, param_grid, n_iter=10, cv=3, scoring='r2', random_state=10
)
random_search.fit(X_train, y_train)

print("\nBest CV R²:", random_search.best_score_)
print("Best Params:", random_search.best_params_)

# Best tuned model
best_model = random_search.best_estimator_

# ================================
# Feature Importance (XGBoost)
# ================================
feature_importance = best_model.feature_importances_
coef_df = pd.DataFrame(feature_importance, index=X_test.columns, columns=['Importance'])
coef_df = coef_df.sort_values(by='Importance', ascending=True)

# Plot feature importance
# plt.figure(figsize=(10, 8))
# plt.barh(coef_df.index, coef_df['Importance'])
# plt.xlabel("Feature Importance")
# plt.title("Feature Contribution to Premium Prediction (XGBoost)")
# plt.show()

# ================================
# Error Analysis
# ================================
y_pred = best_model.predict(X_test)
residuals = y_pred - y_test
residuals_pct = residuals * 100 / y_test

# Collect actual vs predicted
results_df = pd.DataFrame({
    'actual': y_test,
    'predicted': y_pred,
    'diff': residuals,
    'diff_pct': residuals_pct
})
print(results_df.head())

# Distribution of % errors
# sns.histplot(results_df['diff_pct'], kde=True)
# plt.title("Residual % Error Distribution")
# plt.show()

# Identify extreme errors (e.g., >10% difference)
extreme_error_threshold = 10
extreme_results_df = results_df[np.abs(results_df.diff_pct) > extreme_error_threshold]
print("Extreme errors:", extreme_results_df.shape, "| Total:", results_df.shape)

# % of extreme errors
extreme_errors_pct = (extreme_results_df.shape[0] * 100) / results_df.shape[0]
print("Extreme error percentage:", extreme_errors_pct, "%")

# Inspect top worst errors (>50%)
worst_cases = results_df[np.abs(results_df.diff_pct) > 50].sort_values('diff_pct', ascending=False)
print(worst_cases.head())

# Compare distribution of extreme error features
extreme_error_df = X_test.loc[extreme_results_df.index]

# Example: check income_lakhs
sns.histplot(extreme_error_df['income_lakhs'], kde=True)
plt.title("Income distribution (Extreme Errors)")
plt.show()

# Compare distributions feature by feature
# Compare distributions feature by feature
# for feature in X_reduced.columns:   # use X_reduced, not X
#     plt.figure()
#     sns.histplot(X_test[feature], alpha=0.5, kde=True, label="All Test")
#     sns.histplot(extreme_error_df[feature], kde=True, label="Extreme Errors")
#     plt.legend()
#     plt.title(f"Feature Distribution: {feature}")
#     plt.show()


# Reset income_level to placeholder
extreme_error_df = extreme_error_df.copy()
extreme_error_df['income_level'] = -1


# Reverse scaling for interpretation
df_reversed = pd.DataFrame()
df_reversed[cols_to_scale] = scaler.inverse_transform(extreme_error_df[cols_to_scale])
print(df_reversed.head())

# Example plot: Age distribution (extreme errors, unscaled)
# sns.histplot(df_reversed['age'], kde=True)
# plt.title("Age distribution of Extreme Errors (unscaled)")
# plt.show()

# List of numeric features you want to compare
numeric_features = ['age', 'income_lakhs', 'number_of_dependants','genetical_risk']

# Create subplots
fig, axes = plt.subplots(1, len(numeric_features), figsize=(15, 5))

# Plot each numeric feature against annual premium
# for i, column in enumerate(numeric_features):
#     axes[i].scatter(df4[column], df4['annual_premium_amount'], alpha=0.5)
#     axes[i].set_xlabel(column)
#     axes[i].set_ylabel('Annual Premium Amount')
#     axes[i].set_title(f'{column} vs. Premium')

# Adjust layout and show
plt.tight_layout()
plt.show()

# export the model
from joblib import dump
dump(best_model,'artifacts/model_young.joblib')

scaler_with_cols={
    'scaler':scaler,
    'cols_to_scale':cols_to_scale
}
dump(scaler_with_cols,'artifacts/scaler_young.joblib')