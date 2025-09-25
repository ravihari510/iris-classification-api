from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
from typing import Dict
import os

# Initialize FastAPI app
app = FastAPI(
    title="Iris Classification API", 
    description="API for predicting Iris flower species",
    version="1.0.0"
)

# Global variables for model and info
model = None
model_info = None

# Load model when app starts
@app.on_event("startup")
def load_model():
    global model, model_info
    try:
        if os.path.exists("iris_model.pkl"):
            model = joblib.load("iris_model.pkl")
            print("✓ Model loaded successfully!")
        else:
            print("❌ Model file not found!")
            
        if os.path.exists("model_info.pkl"):
            model_info = joblib.load("model_info.pkl")
            print("✓ Model info loaded successfully!")
        else:
            print("❌ Model info file not found!")
    except Exception as e:
        print(f"❌ Error loading files: {e}")

# Input schema
class IrisInput(BaseModel):
    sepal_length: float = Field(..., description="Sepal length in cm", ge=0, le=15)
    sepal_width: float = Field(..., description="Sepal width in cm", ge=0, le=15)
    petal_length: float = Field(..., description="Petal length in cm", ge=0, le=15)
    petal_width: float = Field(..., description="Petal width in cm", ge=0, le=15)

# Output schema
class PredictionOutput(BaseModel):
    prediction: str
    confidence: float
    probabilities: Dict[str, float]

# Health check endpoint
@app.get("/")
def health_check():
    return {
        "status": "healthy", 
        "message": "Iris Classification API is running",
        "model_loaded": model is not None
    }

# Prediction endpoint
@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: IrisInput):
    global model, model_info
    
    try:
        if model is None:
            raise HTTPException(status_code=500, detail="Model not loaded")
        
        # Convert input to numpy array
        features = np.array([[
            input_data.sepal_length,
            input_data.sepal_width,
            input_data.petal_length,
            input_data.petal_width
        ]])
        
        # Make prediction
        prediction_idx = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        
        # Get results
        class_names = model_info['class_names'] if model_info else ['setosa', 'versicolor', 'virginica']
        predicted_class = class_names[prediction_idx]
        confidence = float(max(probabilities))
        
        # Create probability dictionary
        prob_dict = {}
        for i, prob in enumerate(probabilities):
            prob_dict[class_names[i]] = float(prob)
        
        return PredictionOutput(
            prediction=predicted_class,
            confidence=confidence,
            probabilities=prob_dict
        )
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error: {str(e)}")

# Model info endpoint
@app.get("/model-info")
def get_model_info():
    if model_info is None:
        return {
            "model_type": "RandomForestClassifier",
            "problem_type": "classification",
            "features": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
            "classes": ["setosa", "versicolor", "virginica"],
            "status": "Model info not fully loaded"
        }
    
    return {
        "model_type": model_info['model_type'],
        "problem_type": "classification",
        "features": model_info['feature_names'],
        "classes": model_info['class_names'],
        "accuracy": model_info.get('accuracy', 'Not available'),
        "n_features": 4
    }
