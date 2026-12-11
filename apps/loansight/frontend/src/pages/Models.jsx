import { useEffect, useMemo, useRef, useState } from "react";
import { modelsAPI } from "../api";
import { modelKey, modelLabel, errorMessage } from "../registry";

const value = (item) => item == null || item === "" ? "Unavailable" : String(item);

function Fingerprint({ entry, release, onClose, closeRef }) {
  const metrics = Object.entries(entry.metrics || {}).filter(([name]) => /^(final_oof_|oof_|holdout_)/.test(name));
  return <aside className="registry-fingerprint" aria-label={`Fingerprint for ${modelLabel(entry.model)}`}>
    <div className="registry-panel-heading"><div><h2>Fingerprint</h2><p>{modelLabel(entry.model)}</p></div><button ref={closeRef} type="button" onClick={onClose}>Close</button></div>
    <dl>{[["Release", release], ["Registered name", entry.model.registered_name], ["Version", entry.model.version], ["Status at release", entry.status_at_release], ["Algorithm", entry.algorithm], ["Run", entry.run_id], ["Snapshot", entry.snapshot_id], ["Feature set", entry.feature_set_id], ["Trained", entry.trained_at]].map(([label, item]) => <div key={label}><dt>{label}</dt><dd>{value(item)}</dd></div>)}</dl>
    <h3>Evaluation metrics</h3>
    {metrics.length ? <dl className="registry-metrics">{metrics.map(([name, metric]) => <div key={name}><dt>{name}</dt><dd>{typeof metric === "number" && Number.isFinite(metric) ? metric.toFixed(4) : "Unavailable"}</dd></div>)}</dl> : <p>Unavailable</p>}
  </aside>;
}

export default function Models() {
  const [catalog, setCatalog] = useState(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState({});
  const [selected, setSelected] = useState(null);
  const selectedButton = useRef(null);
  const closeButton = useRef(null);
  useEffect(() => {
    if (selected && window.matchMedia?.("(max-width: 767px)").matches) closeButton.current?.focus();
  }, [selected]);
  useEffect(() => {
    let active = true;
    modelsAPI.getAll().then((res) => { if (active) setCatalog(res.data); }).catch((err) => { if (active) setError(errorMessage(err, "Failed to load models.")); });
    return () => { active = false; };
  }, [attempt]);
  const groups = useMemo(() => {
    const result = new Map();
    for (const entry of catalog?.models || []) {
      if (!`${entry.model.registered_name} ${entry.model.version}`.toLowerCase().includes(query.trim().toLowerCase())) continue;
      const name = entry.model.registered_name;
      if (!result.has(name)) result.set(name, []);
      result.get(name).push(entry);
    }
    return [...result];
  }, [catalog, query]);
  return <div className={`registry${selected ? " registry-has-selection" : ""}`}>
    <header className="registry-header"><h1>Model Registry</h1><p>Find an exact version in the active release and inspect its provenance.</p></header>
    {error && <div role="alert" className="registry-error">{error} <button type="button" onClick={() => { setError(""); setAttempt((n) => n + 1); }}>Retry</button></div>}
    {!catalog && !error && <div className="registry-loading" role="status">Loading models…</div>}
    {catalog && <><p className="registry-release">Active release: <strong>{value(catalog.release_id)}</strong> · Status describes inclusion in this release.</p>
      {catalog.models.length === 0 ? <p role="status">No model versions are available in this release.</p> : <>
        <label className="registry-search">Search families and versions<input className="form-input" type="search" value={query} onChange={(event) => { setQuery(event.target.value); setOpen({}); }} placeholder="Registered name or version" /></label>
        <div className="registry-layout"><section aria-label="Model families" className="registry-list">
          {groups.length === 0 && <p role="status">No versions match your search.</p>}
          {groups.map(([name, entries]) => <div className="registry-family" key={name}><button type="button" className="registry-family-button" aria-expanded={Boolean(open[name] ?? Boolean(query.trim()))} onClick={() => setOpen((prev) => ({ ...prev, [name]: !(prev[name] ?? Boolean(query.trim())) }))}><span>{name}</span><span>{entries.length} {entries.length === 1 ? "version" : "versions"} {(open[name] ?? Boolean(query.trim())) ? "−" : "+"}</span></button>
            {(open[name] ?? Boolean(query.trim())) && <ul>{entries.map((entry) => <li key={modelKey(entry.model)}><button type="button" className="registry-version" aria-pressed={selected && modelKey(selected.model) === modelKey(entry.model) ? true : false} onClick={(event) => { selectedButton.current = event.currentTarget; setSelected(entry); }}><span>{modelLabel(entry.model)}</span><span>{value(entry.status_at_release)}</span></button></li>)}</ul>}
          </div>)}
        </section>{selected ? <Fingerprint entry={selected} release={catalog.release_id} closeRef={closeButton} onClose={() => { setSelected(null); requestAnimationFrame(() => selectedButton.current?.focus()); }} /> : <aside className="registry-placeholder">Select a version to view its Fingerprint.</aside>}</div>
      </>}
    </>}
  </div>;
}
