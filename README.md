# V-Detect - Vessel Energy Consumption Prediction

V-Detect is a machine learning project for estimating vessel energy consumption using historical vessel data, IMO information, average consumption statistics, and a continuously improving Random Forest model.

## Project Structure

```text
V-Detect/
├── ml_models/
│   └── energy_model_20-06-19.json
    └── latest_model.json
├── scripts/
│   ├── trainEnergyModel.js
│   └── calculateDailyEnergyEstimates.js
└── README.md
```

## Components

### 1. Random Forest Model

`latest_model.json`

Contains the trained Random Forest model used for energy consumption prediction.

### 2. Training Script

`trainEnergyModel.js`

Responsible for:

- Loading training data
- Feature engineering
- Training the Random Forest model
- Evaluating model performance
- Saving the trained model

### 3. Consumption Prediction Script

`calculateDailyEnergyEstimates.js`

Responsible for:

- Retrieving vessel information using IMO data
- Calculating estimated consumption (`est_consumption`) from the `avg_consumption` dataset
- Running predictions using the trained Random Forest model
- Accepting user-provided `real_consumption`
- Continuously updating the training dataset for future model improvements

## Workflow

1. User provides vessel information.
2. Vessel IMO data is retrieved.
3. Average consumption statistics are used to calculate an initial estimated consumption.
4. The trained Random Forest model generates a refined consumption prediction.
5. The user provides the actual observed consumption (`real_consumption`).
6. The new observation can be stored and used for future model retraining.

## Features

- IMO-based vessel lookup
- Estimated energy consumption calculation
- Random Forest prediction engine
- Continuous learning workflow
- Historical consumption analysis
- Model retraining support


## Author

Sammyacht Technologies
