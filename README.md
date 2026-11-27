# India PM2.5 Prediction Dashboard 🇮🇳

An interactive Machine Learning dashboard that predicts PM2.5 levels across multiple Indian cities using a Random Forest Regressor.

## Project Overview

This project uses air-quality and weather data from multiple Indian cities to build a PM2.5 prediction system. Users can select a city, explore visualizations, and view predicted PM2.5 levels through an interactive dashboard.

## Features

- Multi-city PM2.5 prediction across India
- Interactive city selection
- Geographical map visualization
- PM2.5 prediction and graphical analysis
- City-specific information
- Random Forest Regression model

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Pickle

## Machine Learning Model

**Algorithm:** Random Forest Regressor

**Evaluation Metrics:**
- MAE: 11.39
- RMSE: 17.23
- R² Score: 0.463

## Project Structure

```text
India_PM25_Dashboard/
│
├── app.py
├── city_info.pkl
├── feature_columns.pkl
├── india_pm25_model.pkl
├── requirements.txt
└── README.md
```

## Dataset

The project uses the India Daily Weather & Air Quality Dataset covering multiple Indian cities.

**Data limitation:** Air-quality values are CAMS atmospheric model estimates, not direct CPCB station measurements.

## Run Locally

1. Clone the repository:

```bash
git clone https://github.com/anjali4593/India-PM25-Prediction-Dashboard.git
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Ensure the trained model file `india_pm25_model.pkl` is available locally.

4. Run the dashboard:

```bash
streamlit run app.py
```

## Future Improvements

- Improve prediction accuracy
- Evaluate using chronological train-test splitting
- Integrate reliable real-time air-quality data
- Deploy the dashboard publicly

## Author

**Anjali Gupta**

GitHub: [anjali4593](https://github.com/anjali4593)
