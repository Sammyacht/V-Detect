const fs = require('fs');
const path = require('path');
const db = require('./AmazonDB');

const { RandomForestRegression } = require('ml-random-forest');

/*
|--------------------------------------------------------------------------
| Model Storage Paths
|--------------------------------------------------------------------------
| MODEL_PATH:
| Stores a dated version of each trained model.
|
| LATEST_MODEL_PATH:
| Always points to the most recent trained model and is used by
| calculateDailyEnergyEstimates.js when generating ML predictions.
|--------------------------------------------------------------------------
*/

const MODEL_DIR = path.join(__dirname, 'ml_models');

const timestamp = new Date()
    .toISOString()
    .split('T')[0];

const MODEL_PATH = path.join(
    MODEL_DIR,
    `energy_model_${timestamp}.json`
);

const LATEST_MODEL_PATH = path.join(
    MODEL_DIR,
    'latest_model.json'
);


const VESSEL_TYPE_MAP = {
    Container: 1,
    Tanker: 2,
    Cargo: 3,
    'Port Service Vessel': 4,
    Pilot: 5,
    Other: 6
};


function numberOrZero(value) {
    return value === null || value === undefined ? 0 : Number(value);
}


function encodeVesselType(type) {
    return VESSEL_TYPE_MAP[type] || VESSEL_TYPE_MAP.Other;
}

/*
|--------------------------------------------------------------------------
| Feature Engineering
|--------------------------------------------------------------------------
| Creates the feature vector used during training and prediction.
|
| Features:
| 1. Vessel type
| 2. Vessel length
| 3. Vessel beam
| 4. Port stay duration (minutes)
| 5. Rule-based estimated consumption
|
| Target:
| real_consumption
|--------------------------------------------------------------------------
*/

function buildFeatures(row) {
    return [
        encodeVesselType(row.vessel_type),
        numberOrZero(row.length),
        numberOrZero(row.beam),
        numberOrZero(row.gt),
        numberOrZero(row.dw),
        numberOrZero(row.estimated_teu),
        numberOrZero(row.duration_time),
        numberOrZero(row.est_consumption)
    ];
}

async function main() {
    try {
        console.log('Starting ML energy model training...');

        const [trainingRows] = await db.query(`
            SELECT
                dee.id,
                dee.port_call_id,
                dee.duration_time,
                dee.est_consumption,
                dee.real_consumption,

                v.vessel_type,
                v.length,
                v.beam,
                v.gt,
                v.dw,
                v.estimated_teu

            FROM daily_energy_estimates dee
            LEFT JOIN port_calls pc
                ON pc.id = dee.port_call_id
            LEFT JOIN vessels v
                ON v.mmsi = pc.mmsi
            WHERE dee.real_consumption IS NOT NULL
            AND dee.est_consumption IS NOT NULL
        `);

        if (trainingRows.length < 3) {
            console.log('Not enough real consumption data to train model.');
            console.log(`Current training samples: ${trainingRows.length}`);
            process.exit(0);
        }

        const xTrain = trainingRows.map(buildFeatures);

        const yTrain = trainingRows.map(
            row => Number(row.real_consumption)
        );

        /*
        ------------------------------------------------------------------
        | Create Random Forest Regression model
        |
        | nEstimators:
        | Number of decision trees.
        |
        | maxFeatures:
        | Percentage of features randomly selected per tree.
        |
        | replacement:
        | Enables bootstrap sampling.
        |
        | seed:
        | Ensures reproducible results.
        ------------------------------------------------------------------
        */

        const model = new RandomForestRegression({
            nEstimators: 100,
            maxFeatures: 0.8,
            replacement: true,
            seed: 42
        });

        model.train(xTrain, yTrain);

        /*
        ------------------------------------------------------------------
        | Save trained model to disk.
        |
        | A dated copy is stored for version history.
        | latest_model.json is used by prediction scripts.
        ------------------------------------------------------------------
        */

        if (!fs.existsSync(MODEL_DIR)) {
            fs.mkdirSync(MODEL_DIR, { recursive: true });
        }

        fs.writeFileSync(
            MODEL_PATH,
            JSON.stringify(model.toJSON(), null, 2),
            'utf8'
        );

        fs.writeFileSync(
            LATEST_MODEL_PATH,
            JSON.stringify(model.toJSON(), null, 2),
            'utf8'
        );

        console.log(`Model trained with ${trainingRows.length} samples`);
        console.log(`Model saved to ${MODEL_PATH}`);


        const [predictionRows] = await db.query(`
            SELECT
                dee.id,
                dee.port_call_id,
                dee.duration_time,
                dee.est_consumption,

                v.vessel_type,
                v.length,
                v.beam,
                v.gt,
                v.dw,
                v.estimated_teu

            FROM daily_energy_estimates dee
            LEFT JOIN port_calls pc
                ON pc.id = dee.port_call_id
            LEFT JOIN vessels v
                ON v.mmsi = pc.mmsi
            WHERE dee.est_consumption IS NOT NULL
            AND dee.real_consumption IS NULL
        `);

        for (const row of predictionRows) {

            const features = buildFeatures(row);

            const prediction =
                model.predict([features])[0];

            await db.query(`
                UPDATE daily_energy_estimates
                SET ml_est_consumption = ?
                WHERE id = ?
            `, [
                Number(prediction).toFixed(2),
                row.id
            ]);

            console.log(
                `Estimate ${row.id} | ` +
                `Port call ${row.port_call_id} | ` +
                `ML: ${Number(prediction).toFixed(2)} kWh`
            );
        }


        console.log('ML energy prediction completed.');

        process.exit(0);

    } catch (error) {

        console.error(
            'ML training failed:',
            error.message
        );

        process.exit(1);

    } finally {

        await db.end();
    }
}

main();
