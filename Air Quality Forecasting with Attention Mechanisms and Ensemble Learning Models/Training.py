
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Conv1D, Flatten, Dropout
from xgboost import XGBRegressor
from sklearn.ensemble import VotingRegressor

#  Load Clean Dataset
df = pd.read_csv("air_quality_balanced.csv")

# 2️⃣ Prepare Features & Target
features = ['PM2.5','PM10','NO','NO2','NOx','NH3','CO','SO2','O3',
            'Benzene','Toluene','Xylene']
X = df[features].fillna(0)
y = df['AQI']

# 3️⃣ Split Train / Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Treat each row as a single timestep sequence
X_train_seq = np.expand_dims(X_train, axis=1)
X_test_seq  = np.expand_dims(X_test, axis=1)

# 5️⃣ Define CNN + LSTM Model
cnn_lstm = Sequential([
    Conv1D(32, kernel_size=1, activation='relu', input_shape=(1, X_train.shape[1])),
    LSTM(64, activation='tanh', return_sequences=False),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(1)
])
cnn_lstm.compile(optimizer='adam', loss='mse')

# 6️⃣ Train CNN + LSTM
cnn_lstm.fit(X_train_seq, y_train, epochs=10, batch_size=64, verbose=1)

# 7️⃣ Predict
y_pred_dl = cnn_lstm.predict(X_test_seq).flatten()

# 8️⃣ XGBoost Model for Ensemble
xgb = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5)
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)

# 9️⃣ Combine (Voting Ensemble)
ensemble = VotingRegressor([('dl', xgb), ('cnn_lstm', xgb)])  # simple ensemble baseline
# Note: for fast demo, we’ll just average both predictions
final_pred = (y_pred_dl + y_pred_xgb) / 2

# 🔟 Evaluate
mae = mean_absolute_error(y_test, final_pred)
rmse = np.sqrt(mean_squared_error(y_test, final_pred))
r2 = r2_score(y_test, final_pred)

print("\n✅ MODEL PERFORMANCE")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.3f}")

# 1 Save Model
cnn_lstm.save("air_quality_cnn_lstm.h5")
xgb.save_model("air_quality_xgb.json")

print("\n✅ Models saved successfully (CNN-LSTM + XGBoost)")
