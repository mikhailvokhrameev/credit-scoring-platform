import { useState, useEffect } from "react";
import { modelsAPI } from "../api";
import ModelTypeBadge from "../components/ModelTypeBadge";
import { modelKey, modelLabel, errorMessage } from "../registry";
export default function Models() {
  const [catalog, setCatalog] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => {
    modelsAPI
      .getAll()
      .then((res) => setCatalog(res.data))
      .catch((err) => setError(errorMessage(err, "Failed to load models.")));
  }, []);
  return (
    <div className="w-full">
      <div className="mb-8">
        <h1 className="text-2xl font-semibold text-main">Models</h1>
        <p className="text-sm text-muted mt-1">
          Released scoring model versions and their evaluation metrics.
        </p>
      </div>
      {error && (
        <div
          role="alert"
          className="p-4 border border-red-300 bg-error-bg text-error"
        >
          {error}
        </div>
      )}
      {!catalog && !error && <p className="text-muted">Loading...</p>}
      {catalog && (
        <>
          <p className="text-xs text-muted mb-4">
            Release: {catalog.release_id}. Status describes inclusion in this
            release.
          </p>
          {catalog.models.length === 0 && (
            <p className="text-sm text-muted" role="status">No model versions are available in this release.</p>
          )}
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-6">
            {catalog.models.map((entry) => (
              <div
                key={modelKey(entry.model)}
                className="bg-card border border-border rounded-md p-6 shadow-sm flex flex-col"
              >
                <div className="flex items-start justify-between gap-3 mb-3">
                  <h3 className="min-w-0 flex-1 break-words text-base font-semibold text-main">
                    {modelLabel(entry.model)}
                  </h3>
                  <ModelTypeBadge type={entry.algorithm} />
                </div>
                <p className="text-xs text-muted">
                  Algorithm: {entry.algorithm || "Unavailable"}
                </p>
                <p className="text-xs text-muted">
                  Status at release: {entry.status_at_release || "included"}
                </p>
                <p className="text-xs text-muted">
                  Trained:{" "}
                  {entry.trained_at
                    ? new Date(entry.trained_at).toLocaleString()
                    : "Unavailable in bundle"}
                </p>
                <p className="text-xs text-muted break-all mb-4">
                  Feature set: {entry.feature_set_id || "Unavailable"}
                </p>
                <div className="grid grid-cols-2 gap-4 pt-4 border-t border-border">
                  {Object.entries(entry.metrics || {})
                    .filter(([name]) =>
                      /^(final_oof_|oof_|holdout_)/.test(name),
                    )
                    .map(([name, value]) => (
                      <div key={name}>
                        <p className="text-[11px] text-muted">{name}</p>
                        <p className="text-base font-bold text-main">
                          {typeof value === "number"
                            ? value.toFixed(4)
                            : "Unavailable"}
                        </p>
                      </div>
                    ))}
                </div>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
