# 🚗 Ford Used Car Price Predictor (ANN)

A Deep Learning project that predicts the market value of Ford used cars in the UK with **90.11% accuracy**. This project utilizes an Artificial Neural Network (ANN) optimized with KerasTuner and features a live web interface built with Streamlit.



## 📊 Project Overview
Predicting used car prices is a complex regression task. This project analyzes various features such as mileage, year, engine size, and fuel type to provide an estimated valuation.

* **Dataset:** 17,000+ records of Ford used car sales.
* **Model:** Artificial Neural Network (Multi-Layer Perceptron).
* **Performance:** $R^2$ Score of **0.9011** and Mean Absolute Error (MAE) of **£1,038**.

## 🛠️ Features
- **Hyperparameter Tuning:** Automated search for the best architecture using `KerasTuner`.
- **Data Pipeline:** Comprehensive preprocessing including One-Hot Encoding and Standard Scaling.
- **Interactive UI:** A Streamlit web app allowing users to input car specs and get instant quotes.
- **Visualization:** Analysis of residuals and actual vs. predicted price distributions.

## 🚀 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/SorbieuRnk/ford-price-predictor.git](https://github.com/SorbieuRnk/ford-price-predictor.git)
   cd ford-price-predictor