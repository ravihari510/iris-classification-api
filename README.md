# Iris Classification API

## Problem Description
This API predicts Iris flower species (Setosa, Versicolor, Virginica) based on flower measurements.

## Model Information
- **Algorithm**: Random Forest Classifier
- **Features**: 4 numerical features (sepal length/width, petal length/width)
- **Accuracy**: ~100% on test data
- **Classes**: 3 species of Iris flowers

## API Endpoints

### 1. GET / 
Health check endpoint

### 2. POST /predict
Predict iris species from measurements
```json
{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
}
