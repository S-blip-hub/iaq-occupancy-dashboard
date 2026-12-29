# Occupancy detection from room sensors (machine learning)
The raw logs belong to a course at IIT Kharagpur and are not included. The scripts read them from this folder as `indoor.xlsx`, `outdoor.xlsx` and `energy.xlsx`.

    pip install pandas numpy scikit-learn openpyxl torch xgboost shap mlflow
    python train.py          # the simple CO2 rule and the first models
    python neural_net.py     # neural networks
    python track_models.py   # every model again under one method, with each run logged to MLflow
    mlflow ui --backend-store-uri sqlite:///mlflow.db

- 101,231 raw rows: 38,945 indoor + 31,012 outdoor + 31,274 energy, every 15 minutes.
- Dates in the energy file have day and month swapped in places. `fix_energy` repairs them by choosing the reading that continues the sequence.
- Label ("room in use"): the light+fan or AC meter is drawing power. It is a proxy for people being present, not a head count.
- Features: 17, all from the air sensors and the clock. No energy reading is given to the model.
- Split by time: train until 25 Sep 2023, test from 26 Sep 2023 (9,393 readings, 98 days).

| Model | ROC-AUC | Average precision | F1 | Precision | Recall |
|---|---|---|---|---|---|
| CO2 rule (60 ppm above outdoor, or rising fast) | 0.81 | | 0.30 | 0.18 | 0.78 |
| Logistic regression | 0.89 | 0.56 | 0.55 | 0.46 | 0.69 |
| Random forest | 0.90 | 0.66 | 0.61 | 0.70 | 0.54 |
| Gradient boosting | 0.90 | 0.65 | 0.60 | 0.80 | 0.48 |
| XGBoost | **0.92** | **0.67** | 0.60 | 0.74 | 0.51 |
| **Neural network in PyTorch (mean of five runs)** | 0.91 | 0.64 | **0.62** | 0.63 | 0.61 |

The four classical models are from `track_models.py` ([numbers](tracked_metrics.json)). The first script, `train.py`, picks thresholds a little differently, so its gradient boosting score is 0.58 instead of 0.60 ([numbers](metrics.json)).

**Which one to use.** They are close. XGBoost ranks readings best and the neural network finds the most occupied ones. For switching off an empty room's AC, a missed person is the costly mistake, so I would start with the neural network.

## What the model looks at

SHAP splits each XGBoost prediction into the push from every feature. Over the test months the largest shares were:

| Feature | Share |
|---|---|
| Time of day (two features) | 35% |
| CO2 change over 2 hours | 8% |
| Temperature | 8% |
| Weekend or not | 8% |
| All other features | 42% |

So the model leans on the timetable first and the air second. If the room's timetable changes, it should be trained again.

## Neural networks

`neural_net.py` tries three designs on the same features and the same split: a plain network that sees the current reading, and an LSTM and a 1D CNN that read the last 4 or 8 hours. The design is chosen by time-series cross-validation inside the training period, and the test months are scored after that.

| Design | Average precision in cross-validation |
|---|---|
| Plain network, two layers of 32 (chosen) | 0.74 |
| LSTM, last 4 hours | 0.71 |
| LSTM, last 8 hours | 0.66 |
| CNN, last 4 hours | 0.64 |
| CNN, last 8 hours | 0.59 |

- A likely reason the plain network won: the 17 features already carry the recent past (CO2 change over 15 minutes to 2 hours), so a longer window had little to add. I did not test this separately.
- Against gradient boosting it finds more of the occupied readings (recall 61% against 48%) and raises more false alarms (precision 63% against 80%).
- Its lead over the random forest is small. F1 was between 0.60 and 0.63 over the five runs, against 0.61. The random forest has the better average precision, 0.66 against 0.64.

Weak point: even the best model misses about four in ten occupied readings. The room is in use only 6% of the test period.

`train.py` also tries a CO2 forecast. It did not clearly beat "same as now" (lower RMSE, higher MAE), so it is not reported as a result.
The K-means occupancy states and the Random Forest energy model with R2 0.79 are from the four-person course project (April 2025), not from this script.
