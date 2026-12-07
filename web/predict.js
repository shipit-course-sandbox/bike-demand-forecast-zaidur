// predict.js: forecast the bike rentals of one hour in the browser (or in Node, for the parity test).
//
// This file must reproduce src/features.py and the scikit-learn model EXACTLY.
// tests/test_parity.py runs it with Node and compares its forecasts with Python's.
//
// Steps (same as Python):
//   1. turn the hour into features, group by group (the groups listed in model.json)
//   2. scale each feature: (value − mean) / scale
//   3. score = Σ scaled × coef + intercept;  forecast = e^score  (Poisson regression)

const HOURS = [...Array(24).keys()]; // 0 (midnight) to 23
const MONTHS = [...Array(12).keys()].map((i) => i + 1);
const WEATHER_TYPES = [1, 2, 3, 4]; // 1 clear, 2 mist or clouds, 3 light rain or snow, 4 heavy rain or storm

const pad = (n) => String(n).padStart(2, "0");
const flag = (condition) => (condition ? 1 : 0);

// One function per feature group, in the same order and with the same names as src/features.py.
export const GROUPS = {
  hour_x_daytype(row) {
    const features = {};
    for (const h of HOURS) {
      features[`hour_${pad(h)}_working`] = flag(row.hour === h && row.working_day === 1);
      features[`hour_${pad(h)}_off`] = flag(row.hour === h && row.working_day === 0);
    }
    return features;
  },
  hour: (row) => Object.fromEntries(HOURS.map((h) => [`hour_${pad(h)}`, flag(row.hour === h)])),
  month: (row) => Object.fromEntries(MONTHS.map((m) => [`month_${pad(m)}`, flag(row.month === m)])),
  year: (row) => ({ year: row.year }),
  holiday: (row) => ({ holiday: row.holiday }),
  weather(row) {
    const features = Object.fromEntries(WEATHER_TYPES.map((w) => [`weather_${w}`, flag(row.weather === w)]));
    features.temp_c = row.temp_c;
    features.humidity = row.humidity;
    features.wind = row.wind;
    return features;
  },
  too_hot: (row) => ({ temp_c_squared: row.temp_c ** 2 }),
};

/** All the features of one hour, for the given groups, in a fixed order. */
export function featuresOf(row, groups) {
  const features = {};
  for (const name of groups) {
    if (!(name in GROUPS)) throw new Error(`predict.js doesn't know the feature group "${name}"`);
    Object.assign(features, GROUPS[name](row));
  }
  return features;
}

/** Check the raw model.json object and return it ready to use. */
export function prepareModel(raw) {
  if (raw.format !== 1) throw new Error(`Unsupported model.json format: ${raw.format}`);
  return raw;
}

/** Fetch and prepare model.json (browser). */
export async function loadModel(url = "model.json") {
  const response = await fetch(url, { cache: "no-cache" });
  if (!response.ok) throw new Error(`Could not load ${url} (HTTP ${response.status})`);
  return prepareModel(await response.json());
}

/** Forecast one hour: the expected number of bikes rented (not rounded). */
export function predict(model, row) {
  const features = featuresOf(row, model.groups);
  const names = Object.keys(features);
  if (names.join() !== model.names.join()) {
    throw new Error("The features in predict.js don't match model.json; update predict.js like src/features.py");
  }
  let score = model.intercept;
  names.forEach((name, i) => {
    score += ((features[name] - model.mean[i]) / model.scale[i]) * model.coef[i];
  });
  return Math.exp(score);
}
