# Occupancy detection from room sensors (machine learning)
The raw logs belong to a course at IIT Kharagpur and are not included. The scripts read them from this folder as `indoor.xlsx`, `outdoor.xlsx` and `energy.xlsx`.

    pip install pandas numpy scikit-learn openpyxl torch
    python train.py          # rule, logistic regression, random forest, gradient boosting
    python neural_net.py     # neural networks

- 101,231 raw rows: 38,945 indoor + 31,012 outdoor + 31,274 energy, every 15 minutes.
- Dates in the energy file have day and month swapped in places. `fix_energy` repairs them by choosing the reading that continues the sequence.
- Label ("room in use"): the light+fan or AC meter is drawing power. It is a proxy for people being present, not a head count.
- Features: 17, all from the air sensors and the clock. No energy reading is given to the model.
- Split by time: train until 25 Sep 2023, test from 26 Sep 2023 (9,393 readings, 98 days).

| Model | ROC-AUC | F1 | Precision | Recall |
|---|---|---|---|---|
| CO2 rule (60 ppm above outdoor, or rising fast) | 0.81 | 0.30 | 0.18 | 0.78 |
| Logistic regression | 0.90 | 0.56 | 0.46 | 0.69 |
| Random forest | 0.90 | 0.61 | 0.70 | 0.54 |
| Gradient boosting | 0.90 | 0.58 | 0.82 | 0.44 |
| **Neural network in PyTorch (mean of five runs)** | **0.91** | **0.62** | 0.63 | 0.61 |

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
- Against gradient boosting it finds more of the occupied readings (recall 61% against 44%) and raises more false alarms (precision 63% against 82%).
- Its lead over the random forest is small. F1 was between 0.60 and 0.63 over the five runs, against 0.61. The random forest has the better average precision, 0.66 against 0.64.

Weak point: even the best model misses about four in ten occupied readings. The room is in use only 6% of the test period.

`train.py` also tries a CO2 forecast. It did not clearly beat "same as now" (lower RMSE, higher MAE), so it is not reported as a result.
The K-means occupancy states and the Random Forest energy model with R2 0.79 are from the four-person course project (April 2025), not from this script.
