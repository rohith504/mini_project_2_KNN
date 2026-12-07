import pickle
import pandas as pd
import numpy as np

from flask import Flask, render_template, request

app = Flask(__name__)

# Load Trained KNN Model
with open("mini_project_2.pkl", "rb") as f:
    model = pickle.load(f)


# Input Features (Without Id Column)
features = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol"
]


# Home Page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction
@app.route("/predict", methods=["POST"])
def predict():

    try:

        input_data = [
            float(request.form["fixed_acidity"]),
            float(request.form["volatile_acidity"]),
            float(request.form["citric_acid"]),
            float(request.form["residual_sugar"]),
            float(request.form["chlorides"]),
            float(request.form["free_sulfur_dioxide"]),
            float(request.form["total_sulfur_dioxide"]),
            float(request.form["density"]),
            float(request.form["ph"]),
            float(request.form["sulphates"]),
            float(request.form["alcohol"])
        ]

        # Convert Input into DataFrame
        input_df = pd.DataFrame(
            [input_data],
            columns=features
        )

        # Predict Wine Quality
        prediction = model.predict(input_df)

        result = int(prediction[0])

        return render_template(
            "index.html",
            prediction_text=f"Predicted Wine Quality: {result}"
        )

    except Exception as e:

        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )


# Run Flask Application
if __name__ == "__main__":
    app.run(debug=True)
