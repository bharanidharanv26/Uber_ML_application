const API_BASE = import.meta.env.VITE_API_URL || "/api";

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });

  let data;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const detail = data?.detail;
    const message =
      typeof detail === "string"
        ? detail
        : detail
          ? "The backend rejected the input values."
          : `Request failed (${response.status}).`;
    throw new Error(message);
  }

  return data;
}

export function getOptions() {
  return request("/options");
}

export function getHistory(limit = 50) {
  return request(`/predictions?limit=${limit}`);
}

export function predictFare(payload) {
  return request("/predict/fare", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function predictStatus(payload) {
  return request("/predict/status", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function predictCluster(payload) {
  return request("/predict/cluster", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
