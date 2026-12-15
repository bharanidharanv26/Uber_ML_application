import { useEffect, useState } from "react";
import {
  Activity,
  CarFront,
  History,
  MapPin,
  RefreshCw,
} from "lucide-react";
import { getHistory, getOptions, predictCluster, predictFare, predictStatus } from "./api";
import "./App.css";

const FIELD_DEFS = {
  distance_km: {
    label: "Distance",
    unit: "km",
    placeholder: "7.5",
    min: 0.01,
    max: 1000,
  },
  trip_duration: {
    label: "Trip duration",
    unit: "minutes",
    placeholder: "22",
    min: 0.1,
    max: 1440,
  },
  pickup_hour: {
    label: "Pickup hour",
    unit: "hour of day",
    placeholder: "11",
    min: 0,
    max: 23,
    integer: true,
  },
  pickup_lat: {
    label: "Pickup latitude",
    unit: "decimal degrees",
    placeholder: "41.88",
    min: -90,
    max: 90,
  },
  pickup_lng: {
    label: "Pickup longitude",
    unit: "decimal degrees",
    placeholder: "-87.63",
    min: -180,
    max: 180,
  },
  drop_lat: {
    label: "Drop latitude",
    unit: "decimal degrees",
    placeholder: "41.95",
    min: -90,
    max: 90,
  },
  drop_lng: {
    label: "Drop longitude",
    unit: "decimal degrees",
    placeholder: "-87.65",
    min: -180,
    max: 180,
  },
  fare_amount: {
    label: "Fare amount",
    unit: "same unit as training data",
    placeholder: "18.40",
    min: 0,
    max: 10000,
  },
};

const MODELS = [
  {
    id: "fare",
    nav: "Fare prediction",
    title: "Fare prediction",
    subtitle: "Regression model",
    description:
      "Predicts the fare from distance, duration, pickup hour and coordinates.",
    fields: [
      "distance_km",
      "trip_duration",
      "pickup_hour",
      "pickup_lat",
      "pickup_lng",
      "drop_lat",
      "drop_lng",
    ],
    call: predictFare,
    icon: CarFront,
  },
  {
    id: "status",
    nav: "Trip status",
    title: "Trip status prediction",
    subtitle: "Classification model",
    description:
      "Predicts Completed, Cancelled or No-Show. Uses the same encoded features as training.",
    fields: [
      "distance_km",
      "fare_amount",
      "trip_duration",
      "pickup_hour",
      "pickup_lat",
      "pickup_lng",
      "drop_lat",
      "drop_lng",
    ],
    selects: ["city", "payment_method"],
    call: predictStatus,
    icon: Activity,
  },
  {
    id: "cluster",
    nav: "Trip group",
    title: "Trip group prediction",
    subtitle: "K-Means clustering model",
    description: "Assigns the trip to one of the K-Means clusters.",
    fields: ["distance_km", "fare_amount", "trip_duration"],
    call: predictCluster,
    icon: MapPin,
  },
];

function validate(values, fields, selects = []) {
  const errors = {};

  for (const name of fields) {
    const rule = FIELD_DEFS[name];
    const raw = values[name];

    if (raw === undefined || String(raw).trim() === "") {
      errors[name] = "This field is required.";
      continue;
    }

    const value = Number(raw);

    if (!Number.isFinite(value)) {
      errors[name] = "Enter a valid number.";
    } else if (rule.integer && !Number.isInteger(value)) {
      errors[name] = "Enter a whole number.";
    } else if (rule.min !== undefined && value < rule.min) {
      errors[name] = `Must be at least ${rule.min}.`;
    } else if (rule.max !== undefined && value > rule.max) {
      errors[name] = `Must be at most ${rule.max}.`;
    }
  }

  for (const name of selects) {
    if (!values[name]) {
      errors[name] = "Please select a value.";
    }
  }

  return errors;
}

export default function App() {
  const [page, setPage] = useState("fare");
  const [options, setOptions] = useState({
    cities: [],
    paymentMethods: [],
    ready: false,
  });
  const [optionsError, setOptionsError] = useState("");

  useEffect(() => {
    getOptions()
      .then((data) => {
        setOptions({
          cities: data.cities || [],
          paymentMethods: data.payment_methods || [],
          ready: true,
        });
        setOptionsError("");
      })
      .catch((error) => {
        setOptionsError(error.message);
      });
  }, []);

  const activeModel = MODELS.find((model) => model.id === page);

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-logo">U</div>
          <div className="brand-text">
            <strong>Uber ML</strong>
            <small>Prediction console</small>
          </div>
        </div>

        <p className="nav-label">MODELS</p>

        <nav className="nav">
          {MODELS.map((model) => {
            const Icon = model.icon;
            return (
              <button
                key={model.id}
                type="button"
                className={`nav-item ${page === model.id ? "active" : ""}`}
                onClick={() => setPage(model.id)}
                title={model.nav}
                aria-label={model.nav}
              >
                <Icon size={18} />
                <span>{model.nav}</span>
              </button>
            );
          })}
          <button
            type="button"
            className={`nav-item ${page === "history" ? "active" : ""}`}
            onClick={() => setPage("history")}
            title="History"
            aria-label="History"
          >
            <History size={18} />
            <span>History</span>
          </button>
        </nav>

        <div className="sidebar-footer">
          <span>3 trained models</span>
          <span>Saved in PostgreSQL</span>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="breadcrumb">
            Uber ML <span>/</span>{" "}
            {activeModel ? activeModel.title : "Prediction history"}
          </div>
          <div className={`status-pill ${options.ready ? "ok" : "off"}`}>
            <span className="dot" />
            {optionsError
              ? "Backend offline"
              : options.ready
                ? "Backend connected"
                : "Connecting..."}
          </div>
        </header>

        <section className="page">
          {optionsError && (
            <div className="banner error">
              Cannot reach the backend: {optionsError} Start the FastAPI server
              on port 8000.
            </div>
          )}

          {activeModel && (
            <ModelPage
              key={activeModel.id}
              model={activeModel}
              options={options}
            />
          )}

          {page === "history" && <HistoryPage />}
        </section>
      </main>
    </div>
  );
}

function ModelPage({ model, options }) {
  const initialValues = () => {
    const values = Object.fromEntries(model.fields.map((name) => [name, ""]));
    if (model.selects?.includes("city")) {
      values.city = options.cities[0] || "";
    }
    if (model.selects?.includes("payment_method")) {
      values.payment_method = options.paymentMethods[0] || "";
    }
    return values;
  };

  const [values, setValues] = useState(initialValues);
  const [errors, setErrors] = useState({});
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [requestError, setRequestError] = useState("");

  // Use the first backend option until the user picks another value.
  const effectiveValues = {
    ...values,
    city: values.city || options.cities[0] || "",
    payment_method:
      values.payment_method || options.paymentMethods[0] || "",
  };

  const updateValue = (name, value) => {
    setValues((current) => ({ ...current, [name]: value }));
    setErrors((current) => ({ ...current, [name]: undefined }));
  };

  const submit = async (event) => {
    event.preventDefault();

    const nextErrors = validate(
      effectiveValues,
      model.fields,
      model.selects,
    );
    setErrors(nextErrors);

    if (Object.keys(nextErrors).length > 0) {
      setResult(null);
      return;
    }

    const payload = {};
    for (const name of model.fields) {
      payload[name] = Number(values[name]);
    }
    for (const name of model.selects || []) {
      payload[name] = effectiveValues[name];
    }

    setBusy(true);
    setResult(null);
    setRequestError("");

    try {
      setResult(await model.call(payload));
    } catch (error) {
      setRequestError(error.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <div className="page-heading">
        <p className="eyebrow">{model.subtitle}</p>
        <h1>{model.title}</h1>
        <p className="subtitle">{model.description}</p>
      </div>

      <div className="model-layout">
        <form className="panel" onSubmit={submit} noValidate>
          <h2 className="panel-title">Input values</h2>

          <div className="form-grid">
            {model.fields.map((name) => (
              <Field
                key={name}
                name={name}
                rule={FIELD_DEFS[name]}
                value={values[name]}
                error={errors[name]}
                onChange={updateValue}
              />
            ))}

            {model.selects?.includes("city") && (
              <SelectField
                name="city"
                label="City"
                value={effectiveValues.city}
                options={options.cities}
                error={errors.city}
                onChange={updateValue}
              />
            )}

            {model.selects?.includes("payment_method") && (
              <SelectField
                name="payment_method"
                label="Payment method"
                value={effectiveValues.payment_method}
                options={options.paymentMethods}
                error={errors.payment_method}
                onChange={updateValue}
              />
            )}
          </div>

          <div className="form-actions">
            <button type="submit" className="primary-button" disabled={busy}>
              {busy ? "Predicting..." : "Predict"}
            </button>
            <span className="form-note">The result is saved to PostgreSQL.</span>
          </div>
        </form>

        <div className="panel result-panel">
          <h2 className="panel-title">Result</h2>

          {!result && !requestError && (
            <p className="empty-state">
              Enter the values and click Predict to see the model output.
            </p>
          )}

          {requestError && (
            <div className="banner error">Prediction failed: {requestError}</div>
          )}

          {result && <PredictionResult model={model.id} result={result} />}
        </div>
      </div>
    </>
  );
}

function Field({ name, rule, value, error, onChange }) {
  return (
    <div className={`field ${error ? "has-error" : ""}`}>
      <label htmlFor={name}>{rule.label}</label>
      <input
        id={name}
        name={name}
        type="number"
        step="any"
        inputMode="decimal"
        min={rule.min}
        max={rule.max}
        placeholder={rule.placeholder}
        value={value}
        onChange={(event) => onChange(name, event.target.value)}
        aria-invalid={Boolean(error)}
      />
      <small>
        {error ||
          `Min ${rule.min} · Max ${rule.max} ${rule.unit}${
            rule.integer ? " · whole number" : ""
          }`}
      </small>
    </div>
  );
}

function SelectField({ name, label, value, options, error, onChange }) {
  return (
    <div className={`field ${error ? "has-error" : ""}`}>
      <label htmlFor={name}>{label}</label>
      <select
        id={name}
        name={name}
        value={value}
        onChange={(event) => onChange(name, event.target.value)}
        aria-invalid={Boolean(error)}
      >
        <option value="">Select {label.toLowerCase()}</option>
        {options.map((option) => (
          <option key={option} value={option}>
            {option}
          </option>
        ))}
      </select>
      <small>{error || "Used during model training"}</small>
    </div>
  );
}

function PredictionResult({ model, result }) {
  const modelLabels = {
    fare: "Regression",
    status: "Classification",
    cluster: "Clustering",
  };

  return (
    <div className="result-body">
      <p className="result-model">{modelLabels[model]} model</p>

      {model === "fare" && (
        <>
          <p className="result-label">Predicted fare</p>
          <p className="result-value">{result.predicted_fare.toFixed(2)}</p>
        </>
      )}

      {model === "status" && (
        <>
          <p className="result-label">Predicted trip status</p>
          <span className={`status-badge status-${statusClass(result.predicted_status)}`}>
            {result.predicted_status}
          </span>
        </>
      )}

      {model === "cluster" && (
        <>
          <p className="result-label">Assigned cluster</p>
          <p className="result-value">
            Cluster {result.predicted_cluster}
          </p>
        </>
      )}

      <p className="result-meta">
        Prediction #{result.prediction_id} saved to the database.
      </p>
    </div>
  );
}

function statusClass(status) {
  return String(status).toLowerCase().replace(/[^a-z]/g, "");
}

function HistoryPage() {
  const [items, setItems] = useState([]);
  const [state, setState] = useState("loading");
  const [error, setError] = useState("");
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    let cancelled = false;

    getHistory(50)
      .then((data) => {
        if (cancelled) return;
        setItems(data.items || []);
        setError("");
        setState("ready");
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err.message);
        setState("error");
      });

    return () => {
      cancelled = true;
    };
  }, [reloadKey]);

  const reload = () => {
    setState("loading");
    setReloadKey((key) => key + 1);
  };

  return (
    <>
      <div className="page-heading with-action">
        <div>
          <p className="eyebrow">PostgreSQL</p>
          <h1>Prediction history</h1>
          <p className="subtitle">
            The latest 50 predictions saved by the API.
          </p>
        </div>
        <button type="button" className="secondary-button" onClick={reload}>
          <RefreshCw size={16} /> Refresh
        </button>
      </div>

      <div className="panel">
        {state === "loading" && <p className="empty-state">Loading history...</p>}

        {state === "error" && (
          <div className="banner error">Cannot load history: {error}</div>
        )}

        {state === "ready" && items.length === 0 && (
          <p className="empty-state">No predictions saved yet.</p>
        )}

        {state === "ready" && items.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th>Time</th>
                  <th>Model</th>
                  <th>Inputs</th>
                  <th>Result</th>
                </tr>
              </thead>
              <tbody>
                {items.map((item) => (
                  <tr key={item.id}>
                    <td>{item.id}</td>
                    <td className="nowrap">{formatTime(item.created_at)}</td>
                    <td>
                      <span className="model-tag">{modelLabel(item.model_type)}</span>
                    </td>
                    <td className="inputs-cell">{summaryInputs(item)}</td>
                    <td>{summaryResult(item)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}

function modelLabel(type) {
  const labels = {
    regression: "Fare",
    classification: "Status",
    clustering: "Cluster",
    combined: "Combined",
  };
  return labels[type] || type || "Unknown";
}

function formatTime(value) {
  if (!value) return "Unknown";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function formatNumber(value, digits = 2) {
  const number = Number(value);
  if (!Number.isFinite(number)) return String(value);
  return number.toFixed(digits).replace(/\.00$/, "");
}

function summaryInputs(item) {
  const features = item.features || {};
  const parts = [];

  if (features.distance_km !== undefined) {
    parts.push(`${formatNumber(features.distance_km)} km`);
  }
  if (features.trip_duration !== undefined) {
    parts.push(`${formatNumber(features.trip_duration)} min`);
  }
  if (features.fare_amount !== undefined) {
    parts.push(`fare ${formatNumber(features.fare_amount)}`);
  }
  if (features.pickup_hour !== undefined) {
    parts.push(`hour ${features.pickup_hour}`);
  }
  if (features.city) {
    parts.push(features.city);
  }
  if (features.payment_method) {
    parts.push(features.payment_method);
  }

  return parts.length > 0 ? parts.join(" · ") : "Not stored";
}

function summaryResult(item) {
  const parts = [];

  if (item.predicted_fare !== null && item.predicted_fare !== undefined) {
    parts.push(`Fare ${formatNumber(item.predicted_fare)}`);
  }
  if (item.predicted_status) {
    parts.push(
      <span
        key="status"
        className={`status-badge small status-${statusClass(item.predicted_status)}`}
      >
        {item.predicted_status}
      </span>
    );
  }
  if (item.predicted_cluster !== null && item.predicted_cluster !== undefined) {
    parts.push(`Cluster ${item.predicted_cluster}`);
  }

  if (parts.length === 0) return "No result stored";

  return (
    <span className="result-summary">
      {parts.map((part, index) => (
        <span key={index} className="result-part">
          {part}
        </span>
      ))}
    </span>
  );
}
