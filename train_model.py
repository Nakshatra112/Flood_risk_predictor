import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

# Create synthetic dataset
np.random.seed(42)
data_size = 500

rainfall = np.random.randint(0, 300, data_size)
temperature = np.random.randint(20, 40, data_size)
humidity = np.random.randint(40, 100, data_size)
water_level = np.random.uniform(0, 10, data_size)

# Flood condition rule
flood = (rainfall > 180) | (water_level > 7)

df = pd.DataFrame({
    "Rainfall": rainfall,
    "Temperature": temperature,
    "Humidity": humidity,
    "Water_Level": water_level,
    "Flood": flood.astype(int)
})

X = df[["Rainfall", "Temperature", "Humidity", "Water_Level"]]
y = df["Flood"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

# Save model
pickle.dump(model, open("flood_model.pkl", "wb"))

print("Model saved successfully!")