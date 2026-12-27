# Occupancy detection from room sensors (machine learning)
The raw logs belong to a course at IIT Kharagpur and are not included. The scripts read them from this folder as `indoor.xlsx`, `outdoor.xlsx` and `energy.xlsx`.

    pip install pandas numpy scikit-learn openpyxl
    python train.py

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
| Gradient boosting (chosen: best score in time-series cross-validation) | 0.90 | 0.58 | 0.82 | 0.44 |

Weak point: recall is 44%, so it misses more than half of the occupied readings. The room is in use only 6% of the test period.
The script also tries a CO2 forecast. It did not clearly beat "same as now" (lower RMSE, higher MAE), so it is not reported as a result.
The K-means occupancy states and the Random Forest energy model with R2 0.79 are from the four-person course project (April 2025), not from this script.
