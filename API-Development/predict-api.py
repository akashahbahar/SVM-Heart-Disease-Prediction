from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import numpy as np
from svm import svmPredict;

print("Creating API...");

app = FastAPI()

class InputData(BaseModel):
    X: list

@app.post("/predict")
async def predict(data: InputData):
    # Load the model
    with open('svm_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    # Preprocess the input data
    X = np.array(data.X)
    # Convert the input data to a suitable format for the model
    X = X.reshape(-1, X.shape[1])
    # Normalize the input data
    X = (X - np.min(X)) / (np.max(X) - np.min(X))
    
    # Make the prediction
    p = svmPredict(model, X)
    
    # Return the result
    return {"prediction": int(p[0])}


print("API created. You can now send POST requests to /predict endpoint.");