from flask import Flask, render_template, request
from pathlib import Path
import numpy as np

app = Flask(__name__)

ann = np.load(Path(__file__).with_name("ann_model.npz"))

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
                if not np.isfinite(value) or not low <= value <= high:
                    raise ValueError(f"{name} must be between {low} and {high}.")

            # Same preprocessing as Lab Task 4
            x = np.array([inputs])
            x = np.where(np.isnan(x), ann["median"], x)
            x = ((x - ann["mean"]) / ann["scale"]).astype(np.float32)

            # ANN forward propagation
            h1 = np.maximum(0, x @ ann["w1"] + ann["b1"])
            h2 = np.maximum(0, h1 @ ann["w2"] + ann["b2"])
            prediction = float((h2 @ ann["w3"] + ann["b3"])[0, 0])

        except ValueError:
            error = "Please enter valid numeric inputs within the specified ranges."

    return render_template("index.html", features=features,
                           ranges=ranges, values=values,
                           prediction=prediction, error=error)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
