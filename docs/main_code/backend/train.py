import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import (
    MinMaxScaler,
    LabelEncoder
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout,
    BatchNormalization,
    Bidirectional
)

from tensorflow.keras.callbacks import EarlyStopping


data = pd.read_csv(r"C:\dl project\docs\dataset\smart_logistics_dataset.csv")
print("Dataset Shape :", data.shape)

print("Rows          :", data.shape[0])

print("Columns       :", data.shape[1])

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

y = data["Logistics_Delay"]


scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X)


X_scaled = X_scaled.reshape(
    (X_scaled.shape[0], 1, X_scaled.shape[1])
)


X_train, X_test, y_train, y_test = train_test_split(

    X_scaled,

    y,

    test_size=0.2,

    random_state=42
)

model = Sequential()

model.add(

    Bidirectional(

        LSTM(

            128,

            return_sequences=True,

            activation='tanh'

        ),

        input_shape=(
            1,
            X_scaled.shape[2]
        )
    )
)

model.add(
    BatchNormalization()
)

model.add(
    Dropout(0.3)
)

model.add(

    LSTM(

        64,

        activation='tanh'
    )
)

model.add(
    BatchNormalization()
)

model.add(
    Dropout(0.3)
)

model.add(
    Dense(
        32,
        activation='relu'
    )
)

model.add(
    Dropout(0.2)
)

model.add(
    Dense(
        1,
        activation='sigmoid'
    )
)

model.compile(

    optimizer='adam',

    loss='binary_crossentropy',

    metrics=['accuracy']
)



early_stop = EarlyStopping(

    monitor='val_loss',

    patience=10,

    restore_best_weights=True
)

history = model.fit(

    X_train,

    y_train,

    validation_split=0.2,

    epochs=100,

    batch_size=16,

    callbacks=[early_stop]
)



y_pred = model.predict(X_test)

y_pred = (
    y_pred > 0.5
).astype(int)


accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy :", accuracy)

print("Precision:", precision)

print("Recall   :", recall)

print("F1 Score :", f1)


model.save(
    "delay_model.keras"
)

print("\nModel saved successfully!")