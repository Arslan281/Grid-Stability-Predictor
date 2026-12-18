
from flask import Flask, render_template_string, request
from pathlib import Path
import numpy as np

app = Flask(__name__)
ann = np.load(Path(__file__).with_name("ann_model.npz"))

features = ["tau1", "tau2", "tau3", "tau4",
            "p2", "p3", "p4", "g1", "g2", "g3", "g4"]

ranges = [(0.5, 10)] * 4 + [(-2, -0.5)] * 3 + [(0.05, 1)] * 4

example = dict(zip(features, [3, 3.1, 8.4, 9.8, -0.8, -1.3,
                              -1.7, 0.65, 0.86, 0.89, 0.96]))

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Grid Stability Predictor</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        * { box-sizing: border-box; }
        body { font-family: Arial; background: #eef2f7; color: #19334b; padding: 25px; }
        main { max-width: 760px; margin: auto; background: white;
               padding: 26px; border-radius: 12px; }
        .inputs { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
        input { display: block; width: 100%; padding: 10px;
                margin-top: 6px; border: 1px solid #aaa; border-radius: 6px; }
        button { background: #176e65; color: white; padding: 12px 20px;
                 border: none; border-radius: 6px; margin-top: 20px; cursor: pointer; }
        a { color: #176e65; }
        .result { background: #e0f3ee; padding: 15px; margin-top: 20px; }
        .error { color: red; }
    </style>
</head>
<body>
<main>
    <h1>Electrical Grid Stability Predictor</h1>
    <p>Artificial Neural Network — Regression</p>

    <p><a href="/?example=1">Use example values</a> | <a href="/">Clear</a></p>

    {% if error %}
        <p class="error">{{ error }}</p>
    {% endif %}

    <form method="POST" action="/">
        <div class="inputs">
        {% for name in features %}
            <label>{{ name }}
                <input type="number" step="any" name="{{ name }}"
                       value="{{ values.get(name, '') }}" required>
            </label>
        {% endfor %}
        </div>
        <button type="submit">Predict Stability</button>
    </form>

    {% if prediction is not none %}
        <div class="result">
            <h2>Predicted stability: {{ "%.6f"|format(prediction) }}</h2>
        </div>
    {% endif %}

    <p><small>UCI Electrical Grid Stability Dataset | Educational demonstration</small></p>
</main>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None
    values = example if request.args.get("example") == "1" else {}

    if request.method == "POST":
        values = request.form.to_dict()

        try:
            inputs = [float(values.get(name, "")) for name in features]

            for value, (low, high) in zip(inputs, ranges):
                if not np.isfinite(value) or not low <= value <= high:
                    raise ValueError

            x = np.array([inputs])
            x = np.where(np.isnan(x), ann["median"], x)
            x = ((x - ann["mean"]) / ann["scale"]).astype(np.float32)

            h1 = np.maximum(0, x @ ann["w1"] + ann["b1"])
            h2 = np.maximum(0, h1 @ ann["w2"] + ann["b2"])
            prediction = float((h2 @ ann["w3"] + ann["b3"])[0, 0])

        except ValueError:
            error = "Please enter valid numerical values within the dataset ranges."

    return render_template_string(
        HTML, features=features, values=values,
        prediction=prediction, error=error
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
