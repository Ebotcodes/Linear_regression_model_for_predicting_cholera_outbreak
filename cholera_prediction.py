# ============================================================
# LINEAR REGRESSION MODEL FOR PREDICTING CHOLERA OUTBREAK
# Kano State, Nigeria (2010–2019)
# Babatunde Elijah Olukunle | 22CD009310/2200405
# Landmark University — B.Sc. Computer Science
# ============================================================

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Step 2: Load Dataset
data = pd.read_csv("kano_state_cholera_dataset.csv")
print("First 5 rows:")
print(data.head())

# Step 3: Exploratory Data Analysis
print("\nDataset Info:")
print(data.info())
print("\nStatistical Summary:")
print(data.describe())

# Step 4: Check for Missing Values
print("\nMissing Values:")
print(data.isnull().sum())
data = data.fillna(data.mean(numeric_only=True))

# Step 5: Handle Outlier
# 2019 precipitation = 222 inches — extreme outlier vs median
# of 41 inches for all other years. Replaced with median to
# prevent distortion of regression coefficients.
median_precip = data.loc[data['Year'] != 2019, 'precipitation'].median()
data.loc[data['Year'] == 2019, 'precipitation'] = median_precip
print(f"\nOutlier Treatment: 2019 precipitation replaced with median = {median_precip} inches")

# Step 6: Feature Selection
X = data[['population', 'temperature', 'precipitation']]
y = data['cholera_cases']

# Step 7: Leave-One-Out Cross Validation
# With only 9 records, LOO-CV is the correct evaluation method.
# It trains on 8 years and predicts the 1 left-out year,
# repeating for every year — giving honest predictions for all
# years in the dataset without data leakage.
loo   = LeaveOneOut()
model = LinearRegression()

y_true_all = []
y_pred_all = []

for train_idx, test_idx in loo.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    model.fit(X_train, y_train)
    y_pred_all.append(float(model.predict(X_test)[0]))
    y_true_all.append(float(y_test.values[0]))

y_true = np.array(y_true_all)
y_pred = np.clip(np.array(y_pred_all), 0, None)

# Step 8: Final model on full data for coefficients
model.fit(X, y)
print("\nModel Coefficients:")
for feat, coef in zip(X.columns, model.coef_):
    print(f"  {feat}: {coef:.4f}")
print("Intercept:", round(model.intercept_, 4))

# Step 9: Prediction Table — Actual vs Predicted
print("\nActual vs Predicted Cholera Cases (LOO-CV):")
results = pd.DataFrame({
    'Year':      data['Year'].values,
    'Actual':    y_true.astype(int),
    'Predicted': y_pred.round(0).astype(int),
    'Error':     np.round(y_true - y_pred, 1)
})
print(results.to_string(index=False))

# Step 10: Evaluation Metrics
r2   = r2_score(y_true, y_pred)
mse  = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)

print("\nModel Evaluation:")
print(f"  R² Score : {r2:.4f}")
print(f"  MSE      : {mse:.2f}")
print(f"  RMSE     : {rmse:.2f}")

# Step 11: Risk Classification Function
def classify_risk(cases):
    if cases < 500:
        return "Low Risk"
    elif cases < 1500:
        return "Moderate Risk"
    else:
        return "High Risk"

results['Risk Level'] = results['Predicted'].apply(classify_risk)
print("\nPredictions with Risk Classification:")
print(results.to_string(index=False))

# Step 12: Visualizations
years = data['Year'].values

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(
    "Linear Regression Model — Cholera Outbreak Prediction\n"
    "Kano State, Nigeria (2010–2019)",
    fontsize=13, fontweight='bold'
)

# ── Plot 1: Actual vs Predicted bar chart ──────────────────
ax1 = axes[0]
x_pos = np.arange(len(years))
w = 0.35
bars1 = ax1.bar(x_pos - w/2, y_true, w,
                label='Actual Cases',
                color='steelblue', alpha=0.85)
bars2 = ax1.bar(x_pos + w/2, y_pred, w,
                label='Predicted Cases',
                color='darkorange', alpha=0.85)
ax1.plot(x_pos, y_true, 'o-', color='steelblue',
         linewidth=1.8, markersize=5)
ax1.plot(x_pos, y_pred, 's--', color='darkorange',
         linewidth=1.8, markersize=5)
for bar in bars1:
    ax1.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 50,
             f'{int(bar.get_height())}',
             ha='center', fontsize=7, color='steelblue')
for bar in bars2:
    ax1.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 50,
             f'{int(bar.get_height())}',
             ha='center', fontsize=7, color='darkorange')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(years, rotation=45, fontsize=8)
ax1.set_xlabel("Year")
ax1.set_ylabel("Cholera Cases")
ax1.set_title("Actual vs Predicted Cases\n(LOO-CV)",
              fontweight='bold')
ax1.legend(fontsize=9)
ax1.grid(axis='y', alpha=0.3)
metrics_txt = f"R² = {r2:.4f}  |  RMSE = {rmse:.2f}"
ax1.text(0.5, 1.01, metrics_txt, transform=ax1.transAxes,
         ha='center', fontsize=9,
         bbox=dict(boxstyle='round,pad=0.3',
                   facecolor='#E8F0FE', edgecolor='steelblue'))

# ── Plot 2: Scatter ─────────────────────────────────────────
ax2 = axes[1]
lim = max(y_true.max(), y_pred.max()) * 1.1
ax2.plot([0, lim], [0, lim], '--', color='grey',
         linewidth=1.5, label='Perfect Fit')
sc = ax2.scatter(y_true, y_pred, c=years, cmap='RdYlGn',
                 s=90, zorder=3, edgecolors='white')
for i, yr in enumerate(years):
    ax2.annotate(str(yr), (y_true[i], y_pred[i]),
                 textcoords='offset points',
                 xytext=(5, 3), fontsize=8)
plt.colorbar(sc, ax=ax2).set_label('Year', fontsize=9)
ax2.set_xlabel("Actual Cases")
ax2.set_ylabel("Predicted Cases")
ax2.set_title(f"Scatter: Actual vs Predicted\n(R² = {r2:.4f})",
              fontweight='bold')
ax2.legend(fontsize=9)
ax2.grid(alpha=0.3)

# ── Plot 3: Residuals ───────────────────────────────────────
ax3 = axes[2]
residuals  = y_true - y_pred
bar_colors = ['#2E7D32' if r >= 0 else '#C62828' for r in residuals]
ax3.bar(years, residuals, color=bar_colors, alpha=0.82)
ax3.axhline(0, color='black', linewidth=1.2, linestyle='--')
ax3.set_xlabel("Year")
ax3.set_ylabel("Residual (Actual − Predicted)")
ax3.set_title("Residual Plot\n(Full-Data Model)", fontweight='bold')
ax3.grid(axis='y', alpha=0.3)
for yr, res in zip(years, residuals):
    ax3.text(yr, res + (80 if res >= 0 else -200),
             f'{res:.0f}', ha='center', fontsize=7.5)

plt.tight_layout()
plt.savefig('cholera_prediction_results.png',
            dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Chart saved as cholera_prediction_results.png")

# Step 13: Predict new/unseen data point
print("\n--- New Data Prediction ---")
new_data = pd.DataFrame({
    'population':    [12500000],
    'temperature':   [78],
    'precipitation': [42]
})
new_pred  = model.predict(new_data)
new_cases = max(0, int(round(float(new_pred[0]))))
new_risk  = classify_risk(new_cases)
print(f"Input  : Population=12,500,000 | Temp=78°F | Precipitation=42in")
print(f"Predicted Cases : {new_cases}")
print(f"Risk Level      : {new_risk}")
