---
title: Grid Stability Predictor
emoji: ⚡
sdk: docker
app_port: 7860
---

# Electrical Grid Stability Predictor

A Flask web application that uses an Artificial Neural Network (ANN) to predict electrical grid stability.

## Dataset
Electrical Grid Stability Simulated Data — UCI Machine Learning Repository.

Source: https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data

Dataset creator: Vadim Arzamasov (2018), CC BY 4.0.

## Technologies Used
- Python
- TensorFlow/Keras
- Flask
- Pandas
- Scikit-learn
- HTML/CSS

## ANN Configuration
- Hidden layers: 32 and 16 neurons
- Activation: ReLU
- Loss: MAE
- Optimizer: Adam
- Problem type: Regression

## How to Run
1. Install dependencies using `pip install -r requirements.txt`.
2. Run `python app.py`.
3. Open http://localhost:7860.
4. Enter the feature values and click Predict Stability.

## Acknowledgment
AI assistance was used during project development.
