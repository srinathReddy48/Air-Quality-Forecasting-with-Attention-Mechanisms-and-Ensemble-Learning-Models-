
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import load_model

# 1️⃣ Load Data + Models
df = pd.read_csv("air_quality_balanced.csv")
cnn_lstm = load_model("air_quality_cnn_lstm.h5")
xgb = XGBRegressor()
xgb.load_model("air_quality_xgb.json")

# 2️⃣ Prepare Test Data (same as before)
features = ['PM2.5','PM10','NO','NO2','NOx','NH3','CO','SO2','O3',
            'Benzene','Toluene','Xylene']
X = df[features].fillna(0)
y = df['AQI']
X_train, X_test, y_train, y_test = X[:int(0.8*len(X))], X[int(0.8*len(X)):], y[:int(0.8*len(y))], y[int(0.8*len(y)):]

# 3️⃣ Predictions
y_pred_dl = cnn_lstm.predict(np.expand_dims(X_test, axis=1)).flatten()
y_pred_xgb = xgb.predict(X_test)
final_pred = (y_pred_dl + y_pred_xgb) / 2

# 4️⃣ Evaluate
mae = mean_absolute_error(y_test, final_pred)
rmse = np.sqrt(mean_squared_error(y_test, final_pred))
r2 = r2_score(y_test, final_pred)

print("\n✅ FINAL EVALUATION RESULTS")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.3f}")

# 5️⃣ Plot Actual vs Predicted AQI
plt.figure(figsize=(7,5))
plt.scatter(y_test, final_pred, alpha=0.4, color='dodgerblue', edgecolor='k')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title('Actual vs Predicted AQI')
plt.xlabel('Actual AQI')
plt.ylabel('Predicted AQI')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=300)
plt.show()

# 6️⃣ Feature Importance from XGBoost
importance = xgb.get_booster().get_score(importance_type='gain')
imp_df = pd.DataFrame({'Feature': list(importance.keys()), 'Importance': list(importance.values())})
imp_df = imp_df.sort_values(by='Importance', ascending=False)

plt.figure(figsize=(8,5))
sns.barplot(x='Importance', y='Feature', data=imp_df, palette='viridis')
plt.title('Feature Importance (XGBoost)')
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.show()

print("\n📊 Charts saved:")
print(" - actual_vs_predicted.png")
print(" - feature_importance.png")
