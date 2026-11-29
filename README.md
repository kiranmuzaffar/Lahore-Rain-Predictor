# 🌧️ Lahore Rain Predictor

My [Weather App](https://github.com/kiranmuzaffar/Weather-App) shows the weather right now. This project tries to answer the next question: will it rain tomorrow?

It uses 12 years of daily weather for Lahore (2014 to 2025) to train a model that looks at today's weather and predicts rain for the next day. A small Streamlit app keeps the Weather App idea: type a city, press Enter, and it fetches today's weather and gives the prediction.

![Rainy days by month](images/rain_by_month.png)

About one day in five is rainy in Lahore, but in July and August it rains on about half the days.

## Results

I trained on 2014 to 2022 and tested on 2023 to 2025, so the model is always tested on days that come after the ones it learned from. A day counts as rainy if it gets at least 1 mm of rain.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Always say "no rain" | 0.79 | 0.00 | 0.00 | 0.00 |
| Same as today | 0.81 | 0.53 | 0.53 | 0.53 |
| Logistic Regression | 0.75 | 0.45 | 0.81 | 0.58 |
| Random Forest (Grid Search, time-series CV) | 0.81 | 0.52 | 0.75 | 0.61 |

The first row is why I didn't judge the models on accuracy. Saying "no rain" every day scores 79% and never predicts a single rainy day. F1 balances how many rainy days the model catches with how many false alarms it gives.

The Random Forest caught 169 of the 225 rainy days in the test years and gave 156 false alarms.

![Confusion matrix](images/confusion_matrix.png)

## How it works

The data comes from the [Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api): daily max and min temperature, humidity, air pressure, cloud cover, wind, rain and hours of rain.

On top of that I added the temperature range for the day, the change in pressure and humidity since yesterday, and the month. The notebook has the charts, the two simple rules the models have to beat, and the feature importance.

## How to run it

```bash
git clone https://github.com/kiranmuzaffar/Lahore-Rain-Predictor.git
cd Lahore-Rain-Predictor
pip install -r requirements.txt
streamlit run app.py
```

The data and the trained model are already in the repo. To retrain, run `rain_prediction.ipynb` from top to bottom.

## Project structure

```text
Lahore-Rain-Predictor/
├── rain_prediction.ipynb          # exploration, models, results
├── app.py                         # Streamlit app with a city search
├── data/
│   └── lahore_weather_2014_2025.csv
├── models/
│   └── rain_model.joblib          # trained Random Forest
├── images/                        # charts used in this README
└── requirements.txt
```

## Limitations

- About half of the model's rain warnings are false alarms. Real forecasts use satellite, radar and physics models, so treat this as a learning project.
- The model only learned from Lahore. You can search for other cities in the app, but the answer there is a rough guess.

## Tech used

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit, Open-Meteo API

## Credits

- Weather data: [Open-Meteo](https://open-meteo.com/), licensed under CC BY 4.0.
- The app idea started from the [Weather App](https://github.com/florinpop17/app-ideas/blob/master/Projects/1-Beginner/Weather-App.md) in florinpop17's app-ideas list.

## Author

**Kiran Shehzadi**

GitHub: [@kiranmuzaffar](https://github.com/kiranmuzaffar)
