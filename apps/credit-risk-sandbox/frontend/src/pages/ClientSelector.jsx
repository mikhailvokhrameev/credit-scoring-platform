import { useState, useEffect } from "react";
import { clientsAPI } from "../api";

export default function ClientSelector({ onClientSelected, snapshotId }) {
  const [presets, setPresets] = useState([]);
  const [presetsLoading, setPresetsLoading] = useState(true);
  const [presetsError, setPresetsError] = useState("");
  const [presetAttempt, setPresetAttempt] = useState(0);

  const [filters, setFilters] = useState({
    q: "",
  });
  const [searchResults, setSearchResults] = useState([]);
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [searched, setSearched] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setPresetsLoading(true);
    setPresetsError("");
    clientsAPI
      .getPresets(snapshotId)
      .then((res) => {
        if (cancelled) return;
        setPresets(
          Object.entries(res.data.presets).flatMap(([label, ids]) =>
            (Array.isArray(ids) ? ids : [ids]).map((id) => ({
              id: `${label}-${id}`,
              sk_id_curr: id,
              label: label.replaceAll("_", " "),
              description: `Client ${id}`,
            })),
          ),
        );
      })
      .catch(() => {
        if (cancelled) return;
        setPresetsError(
          "Failed to load preset profiles. Make sure the backend is running.",
        );
      })
      .finally(() => { if (!cancelled) setPresetsLoading(false); });
    return () => { cancelled = true; };
  }, [snapshotId, presetAttempt]);

  const handleFilterChange = (e) => {
    const { name, value, type, checked } = e.target;
    setFilters((prev) => ({
      ...prev,
      [name]: type === "checkbox" ? checked : value,
    }));
  };

  const handleSearch = async () => {
    setSearchLoading(true);
    setSearchError("");
    setSearched(false);
    try {
      const res = await clientsAPI.search({
        q: filters.q,
        snapshot_id: snapshotId,
      });
      setSearchResults(
        res.data.clients.map((row) => ({ sk_id_curr: row.client_id })),
      );
      setSearched(true);
    } catch (err) {
      setSearchError(
        err.response?.data?.detail || "Search failed. Please try again.",
      );
    } finally {
      setSearchLoading(false);
    }
  };

  return (
    <div className="max-w-4xl">
      <section className="mb-10">
        <h2 className="text-lg font-semibold text-main mb-1">
          Preset Profiles
        </h2>
        <p className="text-sm text-muted mb-5">
          Click a profile to instantly fill in the Client ID and go to the
          assessment form.
        </p>
        {presetsError && (
          <div className="p-3 rounded-sm text-sm mb-4 border border-red-300 bg-error-bg text-error">
            {presetsError} <button type="button" className="underline" onClick={() => setPresetAttempt((value) => value + 1)}>Retry presets</button>
          </div>
        )}
        <div className="flex gap-1 overflow-x-auto pb-1">
          {presetsLoading
            ? Array.from({ length: 5 }).map((_, i) => (
                <div
                  key={i}
                  className="w-44 h-28 bg-card border border-border rounded-md animate-pulse"
                />
              ))
            : presets.map((profile) => (
                <button
                  key={profile.id}
                  onClick={() =>
                    onClientSelected(profile.sk_id_curr, profile.features)
                  }
                  className="w-44 shrink-0 text-left bg-card border border-border rounded-md px-3 py-2.5 hover:border-primary transition-colors"
                >
                  <div className="text-sm font-semibold text-main leading-tight">
                    {profile.label}
                  </div>
                  <div className="text-[11px] text-muted leading-snug mt-0.5">
                    {profile.description}
                  </div>
                </button>
              ))}
        </div>
      </section>

      <section>
        <h2 className="text-lg font-semibold text-main mb-1">Client Search</h2>
        <p className="text-sm text-muted mb-5">
          Search the selected model snapshot by client ID and pick a result.
        </p>
        <div className="bg-card border border-border rounded-md p-6 mb-6">
          <div className="mb-5">
            <label
              className="block text-xs font-medium text-muted mb-1"
              htmlFor="client-search"
            >
              Client ID contains
            </label>
            <input
              id="client-search"
              name="q"
              value={filters.q}
              onChange={handleFilterChange}
              className="form-input"
            />
          </div>
          <button
            onClick={handleSearch}
            disabled={searchLoading}
            className="w-full py-3 text-base font-medium rounded-sm bg-primary text-primary-foreground hover:bg-primary-hover transition-all disabled:opacity-60"
          >
            {searchLoading ? "Searching..." : "Find Clients"}
          </button>
          {searchError && (
            <p className="text-sm text-error mt-3">{searchError}</p>
          )}
        </div>

        {searched &&
          (searchResults.length === 0 ? (
            <p className="text-sm text-muted">
              No clients match the selected filters. Try broader criteria.
            </p>
          ) : (
            <div className="grid grid-cols-2 gap-3">
              {searchResults.map((client) => (
                <button
                  key={client.sk_id_curr}
                  onClick={() => onClientSelected(client.sk_id_curr, null)}
                  className="text-left bg-card border border-border rounded-md p-4 hover:border-primary transition-colors"
                >
                  <div className="text-sm font-semibold text-main mb-2">
                    ID: {client.sk_id_curr}
                  </div>
                </button>
              ))}
            </div>
          ))}
      </section>
    </div>
  );
}
