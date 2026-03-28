from fastapi import FastAPI
import joblib
from pydantic import BaseModel
from typing import List

app = FastAPI()

# Load model
model = joblib.load("model.pkl")

# Define input format
class InputData(BaseModel):
    data: List[float]

@app.get("/")
def home():
    return {"message": "ML API is running"}

@app.post("/predict")
def predict(input_data: InputData):
    prediction = model.predict([input_data.data])
    return {"prediction": int(prediction[0])}