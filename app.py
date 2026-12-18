from flask import Flask, render_template, request
from tensorflow import keras
import pandas as pd
import joblib
import math

app = Flask(__name__)

model = keras.models.load_model("model.keras", compile=False)
imputer = joblib.load("imputer.pkl")
scaler = joblib.load("scaler.pkl")

features = ["tau1", "tau2", "tau3", "tau4",
            "p2", "p3", "p4", "g1", "g2", "g3", "g4"]
ranges = [(0.5, 10)] * 4 + [(-2, -0.5)] * 3 + [(0.05, 1)] * 4
example = dict(zip(features, [3, 3.1, 8.4, 9.8, -0.8, -1.3,
                              -1.7, 0.65, 0.86, 0.89, 0.96]))

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None
    values = example if request.args.get("example") == "1" else {}

    if request.method == "POST":
        values = request.form.to_dict()
        try:
            inputs = [float(values.get(name, "")) for name in features]
            for name, value, (low, high) in zip(features, inputs, ranges):
                if not math.isfinite(value) or not low <= value <= high:
                    raise ValueError(f"{name} must be between {low} and {high}.")

            data = pd.DataFrame([inputs], columns=features)
            data = imputer.transform(data)
            data = scaler.transform(data)
            prediction = float(model(data, training=False).numpy()[0, 0])
        except ValueError as e:
            error = f"Please enter valid numeric inputs. {e}"

    return render_template("index.html", features=features, ranges=ranges,
                           values=values, prediction=prediction, error=error)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
