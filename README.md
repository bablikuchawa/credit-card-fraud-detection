# 💳 Credit Card Fraud Detection

A machine learning-based web application that predicts whether a credit card transaction is **legitimate or potentially fraudulent**.

## 🌐 Live Demo

👉 [Open the Credit Card Fraud Detection App](https://credit-card-fraud-detection-tjxpkedq6ibvfgqfd4m5ci.streamlit.app/)

## 📌 Project Overview

Credit card fraud is a major problem in digital transactions. This project uses **Machine Learning** to identify suspicious credit card transactions.

The trained model analyzes transaction features and classifies each transaction into two categories:

- ✅ Legitimate Transaction
- 🚨 Fraudulent Transaction

The machine learning model is integrated into a **Streamlit web application** that provides a simple and interactive interface for prediction.

## 🎯 Objectives

- Detect potentially fraudulent credit card transactions.
- Apply machine learning to a real-world financial problem.
- Build an interactive web application using Streamlit.
- Demonstrate how a trained ML model can be deployed online.
- Provide an easy-to-use interface for transaction prediction.

## 📊 Dataset

The project is based on a credit card transaction dataset containing:

- **284,807 transactions**
- **30 input features**
- **1 target variable — Class**

The input features include:

- Time
- V1 to V28
- Amount

The target variable `Class` represents:

- `0` → Legitimate
- `1` → Fraudulent

## 🧠 Machine Learning Model

The project uses a **Random Forest Classifier** for fraud detection.

Before prediction, the transaction features are processed using **StandardScaler**.

### Prediction Process

```text
Transaction Data
       ↓
Feature Selection
       ↓
Standard Scaling
       ↓
Random Forest Classifier
       ↓
Prediction
       ↓
Legitimate / Fraudulent
