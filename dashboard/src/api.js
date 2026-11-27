// Tiny API client. The API key (if the server requires one) is kept in localStorage.
const KEY = "agentguard.apiKey";

export const getApiKey = () => localStorage.getItem(KEY) || "";
export const setApiKey = (value) => localStorage.setItem(KEY, value);

export async function api(path, options = {}) {
  const headers = { "Content-Type": "application/json" };
  const key = getApiKey();
  if (key) headers["X-API-Key"] = key;
  const response = await fetch(path, { ...options, headers });
  if (!response.ok) {
    let message = response.statusText;
    try {
      const body = await response.json();
      message = body.message || body.detail || message;
      if (typeof message !== "string") message = JSON.stringify(message);
    } catch (_) {
      /* keep statusText */
    }
    const error = new Error(`${response.status}: ${message}`);
    error.status = response.status;
    throw error;
  }
  return response.status === 204 ? null : response.json();
}

export const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body ?? {}) });
