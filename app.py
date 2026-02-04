from flask import Flask, request, jsonify
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    features = np.array([
        data["gender"],
        data["age"],
        data["smoking"],
        data["yellow_fingers"],
        data["anxiety"],
        data["peer_pressure"],
        data["chronic_disease"],
        data["fatigue"],
        data["allergy"],
        data["wheezing"],
        data["alcohol"],
        data["coughing"],
        data["shortness_of_breath"],
        data["swallowing_difficulty"],
        data["chest_pain"]
    ]).reshape(1, -1)

    features = scaler.transform(features)
    prediction = model.predict(features)

    result = "Lung Cancer Detected" if prediction[0] == 1 else "No Lung Cancer"

    return jsonify({"prediction": result})

if __name__ == "__main__":
    app.run()
