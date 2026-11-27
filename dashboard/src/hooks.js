import { useCallback, useEffect, useState } from "react";
import { api } from "./api.js";

// Loads `path` now and again every `intervalMs` (live dashboard without websockets).
export function usePolling(path, intervalMs = 3000) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    try {
      setData(await api(path));
      setError(null);
    } catch (e) {
      setError(e);
    }
  }, [path]);

  useEffect(() => {
    load();
    if (!intervalMs) return undefined;
    const id = setInterval(load, intervalMs);
    return () => clearInterval(id);
  }, [load, intervalMs]);

  return { data, error, reload: load };
}
