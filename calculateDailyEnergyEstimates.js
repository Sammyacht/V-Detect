const fs = require('fs');
const path = require('path');

const db = require('./AmazonDB');

const { RandomForestRegression } = require('ml-random-forest');

/*
|--------------------------------------------------------------------------
| Model Storage
|--------------------------------------------------------------------------
| latest_model.json contains the most recently trained model.
|
| This script does NOT train the model.
| It only loads the latest model and uses it to generate
| ML-based energy consumption predictions.
|--------------------------------------------------------------------------
*/

const MODEL_PATH = path.join(__dirname, 'ml_models', 'latest_model.json');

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

function diffMinutes(start, end) {
    const diffMs = new Date(end) - new Date(start);
    return Math.max(diffMs / (1000 * 60), 0);
}

function endOfToday() {
    const end = new Date();
    end.setHours(23, 59, 59, 999);
    return end;
}

function loadEnergyModel() {
    if (!fs.existsSync(MODEL_PATH)) {
        console.log('No ML model found. ml_est_consumption will be NULL.');
        return null;
    }

    const modelJson = JSON.parse(
        fs.readFileSync(MODEL_PATH, 'utf8')
    );

    console.log(`Loaded ML model from: ${MODEL_PATH}`);

    return RandomForestRegression.load(modelJson);
}

/*
|--------------------------------------------------------------------------
| Feature Engineering
|--------------------------------------------------------------------------
| Creates the feature vector used by the ML model.
|
| Features:
| 1. Vessel type
| 2. Vessel length
| 3. Vessel beam
| 4. Duration in port (minutes)
| 5. Rule-based estimated consumption
|
| These values are used both during training and prediction.
|--------------------------------------------------------------------------
*/

function buildFeatures(row, durationMinutes, estConsumption) {
    return [
        encodeVesselType(row.vessel_type),
        numberOrZero(row.length),
        numberOrZero(row.beam),
        numberOrZero(row.gt),
        numberOrZero(row.dw),
        numberOrZero(row.estimated_teu),
        numberOrZero(durationMinutes),
        numberOrZero(estConsumption)
    ];
}

async function main() {
    try {
        console.log('Starting daily energy estimation...');

        const model = loadEnergyModel();

        const [rows] = await db.query(`
            SELECT
                pc.id AS port_call_id,

                pc.term,
                pc.port,
                pc.berth,
                pc.eta,
                pc.etd,

                v.mmsi,
                v.imo,
                v.vessel_name,
                v.vessel_type,
                v.vessel_subtype,
                v.length,
                v.beam,
                v.gt,
                v.dw,
                v.estimated_teu,

                ac.kw
            FROM port_calls pc
            LEFT JOIN vessels v
                ON v.mmsi = pc.mmsi
            LEFT JOIN avg_consumption ac
                ON ac.type = v.vessel_type
                AND ac.subtype IS NULL
                AND (
                    (
                        v.vessel_type = 'Container'
                        AND ac.classification = 'teu'
                        AND v.estimated_teu >= ac.min_class
                        AND v.estimated_teu <= ac.max_class
                    )
                    OR
                    (
                        v.vessel_type IN ('Tanker', 'Cargo')
                        AND ac.classification = 'dw'
                        AND v.dw >= ac.min_class
                        AND v.dw <= ac.max_class
                    )
                    OR
                    (
                        v.vessel_type IN ('Port Service Vessel', 'Pilot', 'Other')
                        AND ac.classification = 'gt'
                        AND v.gt >= ac.min_class
                        AND v.gt <= ac.max_class
                    )
                )
            WHERE DATE(pc.eta) = CURDATE()
        `);

        console.log(`Found ${rows.length} port calls for today`);

        for (const row of rows) {
            if (!row.eta || row.kw === null || row.kw === undefined) continue;

            const startTime = row.eta;
            const endTime = row.etd || endOfToday();

            const durationMinutes =
                Math.round(diffMinutes(startTime, endTime));

            if (durationMinutes <= 0) continue;

            const durationHours = durationMinutes / 60;

            const estConsumption =
                durationHours * Number(row.kw);

            const energyMwh =
                estConsumption / 1000;

            const co2 =
                energyMwh * 0.69;

            let mlEstConsumption = null;

            if (model) {
                const features = buildFeatures(
                    row,
                    durationMinutes,
                    estConsumption
                );

                const prediction = model.predict([features])[0];

                mlEstConsumption = Number(prediction);
            }

            await db.query(`
                INSERT INTO daily_energy_estimates (
                    port_call_id,

                    mmsi,
                    imo,

                    term,
                    port,
                    berth,
                    eta,
                    etd,

                    vessel_name,
                    vessel_type,
                    vessel_subtype,
                    length,
                    beam,
                    gt,
                    dw,
                    estimated_teu,

                    date,
                    duration_time,
                    est_consumption,
                    ml_est_consumption,
                    real_consumption,
                    co2
                )
                VALUES (
                    ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?,
                    CURDATE(), ?, ?, ?, NULL, ?
                )
                ON DUPLICATE KEY UPDATE
                    mmsi = VALUES(mmsi),
                    imo = VALUES(imo),

                    term = VALUES(term),
                    port = VALUES(port),
                    berth = VALUES(berth),
                    eta = VALUES(eta),
                    etd = VALUES(etd),

                    vessel_name = VALUES(vessel_name),
                    vessel_type = VALUES(vessel_type),
                    vessel_subtype = VALUES(vessel_subtype),
                    length = VALUES(length),
                    beam = VALUES(beam),
                    gt = VALUES(gt),
                    dw = VALUES(dw),
                    estimated_teu = VALUES(estimated_teu),

                    duration_time = VALUES(duration_time),
                    est_consumption = VALUES(est_consumption),

                    ml_est_consumption = IF(
                        real_consumption IS NULL,
                        VALUES(ml_est_consumption),
                        ml_est_consumption
                    ),

                    co2 = VALUES(co2)
            `, [
                row.port_call_id,

                row.mmsi ?? null,
                row.imo ?? null,

                row.term ?? null,
                row.port ?? null,
                row.berth ?? null,
                row.eta ?? null,
                row.etd ?? null,

                row.vessel_name ?? null,
                row.vessel_type ?? null,
                row.vessel_subtype ?? null,
                row.length ?? null,
                row.beam ?? null,
                row.gt ?? null,
                row.dw ?? null,
                row.estimated_teu ?? null,

                durationMinutes,
                estConsumption.toFixed(2),

                mlEstConsumption !== null
                    ? mlEstConsumption.toFixed(2)
                    : null,

                co2.toFixed(2)
            ]);

            console.log(
                `Port call ${row.port_call_id} | ` +
                `${row.vessel_name || row.mmsi} | ` +
                `${row.vessel_type} | ` +
                `${durationMinutes} min | ` +
                `EST: ${estConsumption.toFixed(2)} kWh | ` +
                `ML: ${mlEstConsumption !== null
                    ? mlEstConsumption.toFixed(2) + ' kWh'
                    : 'NULL'
                } | ` +
                `${co2.toFixed(2)} tons CO2`
            );
        }

        console.log('Daily energy estimation completed.');
        process.exit(0);

    } catch (error) {
        console.error('Energy estimation failed:', error);
        process.exit(1);
    } finally {
        await db.end();
    }
}

main();