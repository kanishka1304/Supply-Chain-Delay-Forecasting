import numpy as np
import pandas as pd

from flask import Flask, render_template, request

from sklearn.preprocessing import (
    MinMaxScaler,
    LabelEncoder
)

from tensorflow.keras.models import load_model


data = pd.read_csv(r"C:\dl project\docs\dataset\smart_logistics_dataset.csv")

data = data[[

    "Traffic_Status",

    "Humidity",

    "Temperature",

    "Waiting_Time",

    "Inventory_Level",

    "User_Transaction_Amount",

    "Demand_Forecast",

    "User_Purchase_Frequency",

    "Logistics_Delay"
]]


le = LabelEncoder()

data["Traffic_Status"] = le.fit_transform(
    data["Traffic_Status"]
)



X = data.drop(
    columns=["Logistics_Delay"]
)

scaler = MinMaxScaler()

scaler.fit(X)



model = load_model(
    "delay_model.keras"
)



app = Flask(__name__)

@app.route("/")
def home():

    return render_template(
        "index.html"
    )



@app.route("/predict", methods=["POST"])
def predict():

    traffic = request.form["traffic"]

    humidity = float(
        request.form["humidity"]
    )

    temperature = float(
        request.form["temperature"]
    )

    waiting = float(
        request.form["waiting"]
    )

    inventory = float(
        request.form["inventory"]
    )

    transactions = float(
        request.form["transactions"]
    )

    demand = float(
        request.form["demand"]
    )

    purchase = float(
        request.form["purchase"]
    )

  

    traffic_encoded = le.transform(
        [traffic]
    )[0]


    sample = np.array([[

        traffic_encoded,

        humidity,

        temperature,

        waiting,

        inventory,

        transactions,

        demand,

        purchase

    ]])

    sample_scaled = scaler.transform(
        sample
    )



    sample_scaled = sample_scaled.reshape(
        (1, 1, sample_scaled.shape[1])
    )

   
    prob = model.predict(
        sample_scaled
    )[0][0]

   

    if prob > 0.5:

        result = "⚠ Delay Expected"

    else:

        result = "No Delay"

    

    if prob > 0.7:

        risk = "HIGH"

    elif prob > 0.4:

        risk = "MEDIUM"

    else:

        risk = "LOW"

    return render_template(

        "index.html",

        prediction=result,

        probability=round(
            float(prob) * 100,
            2
        ),

        risk=risk
    )


if __name__ == "__main__":

    app.run(debug=True)