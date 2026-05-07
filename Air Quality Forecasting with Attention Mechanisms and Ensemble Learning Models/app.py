from flask import Flask, render_template, request
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

app = Flask(__name__)

# Load model
model = XGBRegressor()
model.load_model("air_quality_xgb.json")

# Define features in the same order as training
FEATURES = ['PM2.5','PM10','NO','NO2','NOx','NH3','CO','SO2','O3','Benzene','Toluene','Xylene']

def classify_aqi(aqi):
    if aqi <= 50: return "Good 😊"
    elif aqi <= 100: return "Satisfactory 🙂"
    elif aqi <= 200: return "Moderate 😐"
    elif aqi <= 300: return "Poor 😷"
    elif aqi <= 400: return "Very Poor 😫"
    else: return "Severe ☠️"

@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    if request.method == 'POST':
        # 🐞 Print the raw form data Flask gets
        print("📥 Raw form data:", request.form)

        # Convert inputs to floats
        values = [float(request.form.get(f, 0)) for f in FEATURES]

        # 🐞 Print the parsed numeric list
        print("🔢 Parsed values list:", values)

        # Optional: show mapping for clarity
        print("🧩 Feature mapping:", dict(zip(FEATURES, values)))

        # Make prediction
        data = np.array(values).reshape(1, -1)
        prediction = model.predict(data)[0]
        category = classify_aqi(prediction)
        result = f"Predicted AQI: {prediction:.2f} → {category}"

    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)



# | Scenario  | PM2.5 | PM10 | NO2 | CO  | Expected AQI          |
# | --------- | ----- | ---- | --- | --- | --------------------- |
# | Clean air | 15    | 30   | 8   | 0.4 | ~60 (Satisfactory 🙂) |
# | Moderate  | 80    | 110  | 40  | 1.0 | ~160 (Moderate 😐)    |
# | Poor      | 120   | 180  | 55  | 1.5 | ~250–300 (Poor 😷)    |
# | Severe    | 250   | 350  | 90  | 3.5 | ~420–480 (Severe ☠️)  |
