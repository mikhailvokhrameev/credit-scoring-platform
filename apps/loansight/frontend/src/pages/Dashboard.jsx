import { useState, useEffect, useLayoutEffect, useRef } from "react";
import {
  modelKey,
  modelLabel,
  errorMessage,
  clientPanelData,
  comparisonPanelData,
  explanationData,
} from "../registry";
import { experimentsAPI, clientsAPI, modelsAPI } from "../api";
import {
  PlusCircleIcon,
  HistoryIcon,
  TrashIcon,
  UserIcon,
} from "../components/Icons";
import ShapWaterfallChart from "../components/ShapWaterfallChart";
import RiskLens from "../components/RiskLens";
import ModelTypeBadge from "../components/ModelTypeBadge";
import ConfirmModal from "../components/ConfirmModal";
import useDialogFocus from "../components/useDialogFocus";
import ClientSelector from "./ClientSelector";
import FeatureOverridePanel, { CATEGORICAL_FIELDS } from "../components/FeatureOverridePanel";

const getRiskColor = (risk) => {
  if (!risk) return "text-muted";
  switch (risk.toLowerCase()) {
    case "low":
      return "bg-success-bg text-success";
    case "medium":
      return "bg-warning-bg text-warning";
    case "high":
      return "bg-error-bg text-error";
    default:
      return "text-muted";
  }
};

// Returns display-ready data regardless of experiment type or record age
export const getExperimentDisplay = (exp) => {
  const convert = (row) => ({ ...row, model_name: modelLabel(row.model) });
  const rows = exp.results.map(convert);
  if (exp.experiment_type === "compare")
    return {
      type: "compare",
      a: rows[0],
      b: rows[1],
      score_diff_pp: rows.every((row) => typeof row.probability === "number") ?
        Math.round(
          Math.abs(rows[0].probability - rows[1].probability) * 10000,
        ) / 100 : null,
    };
  return { type: "single", ...rows[0] };
};

const ScoreDiffBlock = ({ scoreDiffPp }) => scoreDiffPp == null ? <p className="text-sm text-muted mt-4">Score difference unavailable</p> : (
  <div className="text-center mt-4">
    <p className="text-sm text-muted">Score difference</p>
    <p
      className={`text-2xl font-bold mt-1 ${
        scoreDiffPp < 5
          ? "text-success"
          : scoreDiffPp < 15
            ? "text-warning"
            : "text-error"
      }`}
    >
      {scoreDiffPp} percentage points
    </p>
    <p className="text-xs text-muted mt-1">
      {scoreDiffPp < 5
        ? "Models agree"
        : scoreDiffPp < 15
          ? "Moderate disagreement"
          : "Models significantly disagree"}
    </p>
  </div>
);

const ModalCloseButton = ({ onClick }) => (
  <button
    className="w-full mt-6 py-2 bg-primary text-primary-foreground font-medium rounded-sm hover:bg-primary-hover transition-all"
    onClick={onClick}
  >
    Close
  </button>
);

const ModelBadge = ({ name }) => (
  <span className="inline-block px-2 py-0.5 rounded-full text-[10px] font-semibold bg-blue-100 text-blue-700 dark:bg-blue-900/30 dark:text-blue-300">
    {name}
  </span>
);

const ModelOptions = ({ models }) => {
  const families = models.reduce((groups, entry) => {
    const name = entry.model.registered_name;
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push(entry);
    return groups;
  }, new Map());
  return [...families].map(([family, versions]) => <optgroup key={family} label={family}>
    {versions.map((entry) => <option key={modelKey(entry.model)} value={modelKey(entry.model)}>{modelLabel(entry.model)} ({entry.algorithm || "model"})</option>)}
  </optgroup>);
};

const ScenarioResult = ({ result }) => {
  const baseline = result.baseline;
  return <div className="text-sm text-main my-3">
    {baseline ? <>
      <p>Original prediction: {baseline.probability == null ? "Unavailable" : `${(baseline.probability * 100).toFixed(1)}%`}</p>
      <p>Changed prediction: {result.probability == null ? "Unavailable" : `${(result.probability * 100).toFixed(1)}%`}</p>
      <p>Change: {baseline.probability == null || result.probability == null ? "Unavailable" : `${((result.probability - baseline.probability) * 100).toFixed(2)} percentage points`}</p>
    </> : <><p>Original prediction was not saved for this historical result.</p><p>Change: Unavailable</p></>}
    <p>Decision: {result.risk_label} · Threshold: {result.threshold}</p>
  </div>;
};

const focusDraftOrHistory = () => document.getElementById("assessment-client-id") || document.getElementById("history-tab");

const ExperimentResultModal = ({ exp, onClose, onRepeat, returnFocusRef }) => {
  const dialogRef = useDialogFocus(onClose, returnFocusRef, focusDraftOrHistory);
  const display = getExperimentDisplay(exp);
  if (!display) return null;

  const subtitle = (
    <p className="text-sm text-muted mb-6 text-center">
      Client ID: <strong>{exp.sk_id_curr}</strong>
      {" · "}
      {new Date(exp.created_at).toLocaleDateString("ru-RU")}
    </p>
  );

  return (
    <div
      className="fixed inset-0 bg-black/50 z-[9999] flex items-center justify-center p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="result-dialog-title"
      tabIndex={-1}
      ref={dialogRef}
      onClick={onClose}
    >
      {display.type === "compare" ? (
        <div
          className="bg-card border border-border rounded-md p-8 shadow-2xl w-full max-w-3xl max-h-[90vh] overflow-y-auto"
          onClick={(e) => e.stopPropagation()}
        >
          <h2 id="result-dialog-title" className="text-xl font-bold mb-2 text-main text-center">
            Model Comparison
          </h2>
          {subtitle}
          <p className="text-xs text-muted mb-4 break-all">
            {exp.results
              .map(
                (r) =>
                  `Snapshot: ${r.snapshot_id} · Run: ${r.run_id} · Features: ${r.feature_set_id} · Threshold: ${r.threshold} · Overrides: ${JSON.stringify(r.overrides)}`,
              )
              .join(" | ")}
          </p>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {[display.a, display.b].map((model, idx) => {
              const shapData = explanationData(exp.results[idx].explanation);
              return (
                <div
                  key={idx}
                  className="bg-card border border-border rounded-md p-6"
                >
                  <p className="text-base font-semibold text-main">
                    {model.model_name}
                  </p>
                  {model.model_type && (
                    <div className="mt-1">
                      <ModelTypeBadge type={model.model_type} />
                    </div>
                  )}
                  <ScenarioResult result={exp.results[idx]} />
                  <p className="text-3xl font-bold text-main mt-3">
                    {model.probability == null ? "Unavailable" : `${(model.probability * 100).toFixed(1)}%`}
                  </p>
                  <span
                    className={`inline-block mt-2 px-2 py-1 rounded-full text-[10px] font-bold tracking-wider ${getRiskColor(model.risk_label)}`}
                  >
                    {model.risk_label}
                  </span>
                  {model.latency_ms && (
                    <p className="text-xs text-muted mt-2">
                      {model.latency_ms} ms
                    </p>
                  )}
                  <div className="mt-4">
                    <ShapWaterfallChart shapValues={shapData} loading={false} />
                  </div>
                </div>
              );
            })}
          </div>
          <ScoreDiffBlock scoreDiffPp={display.score_diff_pp} />
          <button type="button" onClick={() => onRepeat(exp)}>Open as new draft</button>
          <ModalCloseButton onClick={onClose} />
        </div>
      ) : (
        (() => {
          const shapData = explanationData(exp.results[0].explanation);
          return (
            <div
              className={`bg-card border border-border rounded-md p-8 shadow-2xl w-full max-h-[90vh] overflow-y-auto text-center ${shapData ? "max-w-2xl" : "max-w-sm"}`}
              onClick={(e) => e.stopPropagation()}
            >
              <h2 id="result-dialog-title" className="text-xl font-bold mb-2 text-main">
                Assessment Result
              </h2>
              {subtitle}
              <p className="text-xs text-muted mb-4 break-all">
                {exp.results
                  .map(
                    (r) =>
                      `Snapshot: ${r.snapshot_id} · Run: ${r.run_id} · Features: ${r.feature_set_id} · Threshold: ${r.threshold} · Overrides: ${JSON.stringify(r.overrides)}`,
                  )
                  .join(" | ")}
              </p>
              <ScenarioResult result={exp.results[0]} />
              <div className="mb-6">
                <span
                  className={`px-4 py-2 rounded-full text-lg font-bold ${getRiskColor(display.risk_label)}`}
                >
                  {display.risk_label} Risk
                </span>
              </div>
              <p className="text-sm text-muted mb-4 leading-relaxed">
                Probability Score:{" "}
                <span className="text-main font-medium">
                  {display.probability != null
                    ? `${(display.probability * 100).toFixed(1)}%`
                    : "—"}
                </span>
              </p>
              {display.model_name && (
                <p className="text-xs text-muted mb-4">
                  Model: <ModelBadge name={display.model_name} />
                </p>
              )}
              <ShapWaterfallChart shapValues={shapData} loading={false} />
              <button type="button" onClick={() => onRepeat(exp)}>Open as new draft</button>
              <ModalCloseButton onClick={onClose} />
            </div>
          );
        })()
      )}
    </div>
  );
};

const ProfileDialog = ({ children, onClose, openerRef }) => {
  const dialogRef = useDialogFocus(onClose, openerRef, focusDraftOrHistory);
  return <div className="playground-scrim" onClick={onClose}><aside className="playground-profile playground-profile-dialog" role="dialog" aria-modal="true" aria-labelledby="profile-title" tabIndex={-1} ref={dialogRef} onClick={(event) => event.stopPropagation()}><button type="button" className="playground-close" onClick={onClose}>Close profile</button>{children}</aside></div>;
};

const VersionDialog = ({ children, onClose, openerRef }) => {
  const dialogRef = useDialogFocus(onClose, openerRef, focusDraftOrHistory);
  return <div className="playground-scrim" onClick={onClose}><section className="playground-profile playground-profile-dialog" role="dialog" aria-modal="true" aria-labelledby="versions-title" tabIndex={-1} ref={dialogRef} onClick={(event) => event.stopPropagation()}><button type="button" className="playground-close" onClick={onClose}>Close versions</button>{children}</section></div>;
};

export default function Dashboard() {
  const resultOpenerRef = useRef(null);
  const pendingSavedModels = useRef(null);
  const profileOpenerRef = useRef(null);
  const versionOpenerRef = useRef(null);
  const [versionsOpen, setVersionsOpen] = useState(false);
  const [mobileScreen, setMobileScreen] = useState(() => Boolean(window.matchMedia && window.matchMedia("(max-width: 767px)").matches));
  useEffect(() => {
    if (!window.matchMedia) return;
    const query = window.matchMedia("(max-width: 767px)");
    const change = () => { setMobileScreen(query.matches); if (!query.matches) setVersionsOpen(false); };
    query.addEventListener("change", change);
    return () => query.removeEventListener("change", change);
  }, []);
  const [profileOpen, setProfileOpen] = useState(false);
  const [wideScreen, setWideScreen] = useState(() => !window.matchMedia || window.matchMedia("(min-width: 1024px)").matches);
  useEffect(() => {
    if (!window.matchMedia) return;
    const query = window.matchMedia("(min-width: 1024px)");
    const change = () => { setWideScreen(query.matches); if (query.matches) setProfileOpen(false); };
    query.addEventListener("change", change);
    return () => query.removeEventListener("change", change);
  }, []);
  const [activeTab, setActiveTab] = useState("new-assessment");
  const [experiments, setExperiments] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [showDeleteModal, setShowDeleteModal] = useState(false);
  const [deleteTargetId, setDeleteTargetId] = useState(null);
  const [deleteError, setDeleteError] = useState("");
  const [deleting, setDeleting] = useState(false);

  const [models, setModels] = useState([]);
  const [catalogLoaded, setCatalogLoaded] = useState(false);
  const [catalogAttempt, setCatalogAttempt] = useState(0);
  const [catalogFailed, setCatalogFailed] = useState(false);
  const [featureAttempt, setFeatureAttempt] = useState(0);
  const [modelSearch, setModelSearch] = useState("");
  const [selectedModelId, setSelectedModelId] = useState(null);
  const [compareMode, setCompareMode] = useState(false);
  const [selectedModelIdB, setSelectedModelIdB] = useState(null);

  const [formData, setFormData] = useState({ sk_id_curr: "" });

  const [clientFeatures, setClientFeatures] = useState(null);
  const [selectedExperiment, setSelectedExperiment] = useState(null);
  const [numericOverrides, setNumericOverrides] = useState({});
  const [categoricalOverrides, setCategoricalOverrides] = useState({});
  const [assessmentMode, setAssessmentMode] = useState("auto");
  const [threshold, setThreshold] = useState("");
  const [draftSnapshot, setDraftSnapshot] = useState(null);
  const [featuresLoading, setFeaturesLoading] = useState(false);
  const [featuresError, setFeaturesError] = useState("");
  const [lastRun, setLastRun] = useState(null);
  const [explanationFocus, setExplanationFocus] = useState(null);
  const [resultView, setResultView] = useState("overview");
  const invalidThreshold = threshold !== "" && (!Number.isFinite(Number(threshold)) || Number(threshold) < 0 || Number(threshold) > 1);
  const draftKey = JSON.stringify({ client: formData.sk_id_curr, selectedModelId, selectedModelIdB: compareMode ? selectedModelIdB : null, compareMode, assessmentMode, numericOverrides, categoricalOverrides, threshold, draftSnapshot });
  const draftRef = useRef({ key: draftKey, revision: 0 });
  useLayoutEffect(() => {
    if (draftRef.current.key !== draftKey) {
      draftRef.current = { key: draftKey, revision: draftRef.current.revision + 1 };
    }
  }, [draftKey]);

  const resetOverrides = () => {
    setNumericOverrides({});
    setCategoricalOverrides({});
    setAssessmentMode("auto");
  };

  useEffect(() => {
    modelsAPI
      .getAll()
      .then((res) => {
        setModels(res.data.models);
        if (pendingSavedModels.current) {
          const [first, second] = pendingSavedModels.current;
          const available = (key) => key && res.data.models.some((entry) => modelKey(entry.model) === key) ? key : null;
          setSelectedModelId(available(first));
          setSelectedModelIdB(available(second));
          pendingSavedModels.current = null;
          setCatalogLoaded(true);
          return;
        }
        if (!res.data.default || !res.data.models.length) {
          setSelectedModelId(null);
          setSelectedModelIdB(null);
          setCatalogLoaded(true);
          return;
        }
        setSelectedModelId(modelKey(res.data.default));
        const defaultEntry = res.data.models.find(
          (entry) => modelKey(entry.model) === modelKey(res.data.default),
        );
        const other = res.data.models.find(
          (entry) =>
            modelKey(entry.model) !== modelKey(res.data.default) &&
            entry.snapshot_id === defaultEntry?.snapshot_id,
        );
        const fallback = res.data.models.find(
          (entry) => modelKey(entry.model) !== modelKey(res.data.default),
        );
        if (other || fallback) setSelectedModelIdB(modelKey((other || fallback).model));
        setCatalogLoaded(true);
      })
      .catch((err) => {
        setCatalogFailed(true);
        setError(`The model catalog could not be reached. ${errorMessage(err, "")}`);
      });
  }, [catalogAttempt]);

  useEffect(() => {
    if (activeTab === "history") loadExperiments();
  }, [activeTab]);

  const loadExperiments = async () => {
    setLoading(true);
    setError("");
    try {
      const response = await experimentsAPI.getAll();
      const data = response.data.results
        ? response.data.results
        : response.data;
      setExperiments(data);
    } catch (err) {
      setError(err.response?.data?.detail || "Failed to load experiments");
    } finally {
      setLoading(false);
    }
  };

  const handleFormChange = (e) => {
    const { name, value } = e.target;
    setFormData((prev) => ({ ...prev, [name]: value }));
    if (name === "sk_id_curr") {
      setClientFeatures(null);
      resetOverrides();
      setDraftSnapshot(null);
    }
  };

  const handleSubmitAssessment = async (e) => {
    e.preventDefault();
    resultOpenerRef.current = e.nativeEvent.submitter || document.activeElement;
    const submittedRevision = draftRef.current.revision;
    setLoading(true);
    setError("");
    try {
      if (invalidThreshold) throw new Error("Experimental threshold must be between 0 and 1.");
      if (!clientFeatures || featuresLoading || !selectedModelId)
        throw new Error("Load client data before prediction.");
      const scenario = {
        sk_id_curr: Number(formData.sk_id_curr),
        snapshot_id: clientFeatures.snapshot_id,
        overrides:
          assessmentMode === "manual"
            ? { ...numericOverrides, ...categoricalOverrides }
            : {},
        ...(threshold !== "" ? { threshold: Number(threshold) } : {}),
        explain: true,
      };
      const response = compareMode
        ? await modelsAPI.compare({
            ...scenario,
            model_a: JSON.parse(selectedModelId),
            model_b: JSON.parse(selectedModelIdB),
          })
        : await experimentsAPI.create({
            ...scenario,
            model: JSON.parse(selectedModelId),
          });
      setLastRun({ experiment: response.data, revision: submittedRevision });
      setExplanationFocus(modelKey(response.data.results[0].model));
      if (draftRef.current.revision === submittedRevision) setSelectedExperiment(response.data);

    } catch (err) {
      setError(errorMessage(err, err.message || "Failed to create assessment"));
    } finally {
      setLoading(false);
    }
  };

  const confirmDeleteExperiment = async () => {
    setDeleting(true);
    setDeleteError("");
    try {
      if (deleteTargetId === null) {
        await experimentsAPI.clearAll();
        setExperiments([]);
      } else {
        await experimentsAPI.delete(deleteTargetId);
        setExperiments((current) => current.filter((exp) => exp.id !== deleteTargetId));
      }
      setShowDeleteModal(false);
    } catch {
      setDeleteError(deleteTargetId === null ? "Failed to clear history. Please try again." : "Failed to delete experiment. Please try again.");
    } finally {
      setDeleting(false);
    }
  };

  useEffect(() => {
    if (!formData.sk_id_curr) {
      setClientFeatures(null);
      setFeaturesError("");
      return;
    }
    let cancelled = false;
    setClientFeatures(null);
    setFeaturesLoading(true);
    setFeaturesError("");
    const timer = setTimeout(async () => {
      try {
        const entry = models.find(
          (item) => modelKey(item.model) === selectedModelId,
        );
        if (!entry) throw new Error("Choose a released model version.");
        if (draftSnapshot && entry.snapshot_id !== draftSnapshot)
          throw new Error("The saved snapshot is unavailable for this version; select a compatible version or start a new draft.");
        const entries = [entry];
        if (compareMode) {
          const other = models.find(
            (item) => modelKey(item.model) === selectedModelIdB,
          );
          if (
            !other ||
            modelKey(other.model) === modelKey(entry.model) ||
            other.snapshot_id !== entry.snapshot_id
          )
            throw new Error(
              "Choose two different versions on the same snapshot.",
            );
          entries.push(other);
        }
        const responses = await Promise.all(
          entries.map(async (item) => {
            const res = await clientsAPI.getFeatures(
              Number(formData.sk_id_curr),
              item.snapshot_id,
              item.model,
            );
            if (
              !res.data.model ||
              modelKey(res.data.model) !== modelKey(item.model) ||
              res.data.snapshot_id !== item.snapshot_id
            )
              throw new Error(
                "Client metadata does not match the selected exact model and snapshot.",
              );
            return clientPanelData(res.data);
          }),
        );
        if (!cancelled) {
          setFeaturesError("");
          setClientFeatures(
            responses.length === 2
              ? comparisonPanelData(...responses)
              : responses[0],
          );
        }
      } catch (err) {
        if (!cancelled)
          setFeaturesError(
            errorMessage(err, "Client not found or could not load features."),
          );
      } finally {
        if (!cancelled) setFeaturesLoading(false);
      }
    }, 600);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [
    formData.sk_id_curr,
    selectedModelId,
    selectedModelIdB,
    compareMode,
    models,
    draftSnapshot,
    featureAttempt,
  ]);

  const handleClientSelected = (sk_id_curr) => {
    setFormData({ sk_id_curr: String(sk_id_curr) });
    resetOverrides();
    setDraftSnapshot(null);
    setClientFeatures(null);
    setActiveTab("new-assessment");
  };

  const repeatExperiment = (exp) => {
    const first = exp.results[0];
    const firstKey = modelKey(first.model);
    const secondKey = exp.results[1] ? modelKey(exp.results[1].model) : null;
    if (!catalogLoaded) pendingSavedModels.current = [firstKey, secondKey];
    setSelectedExperiment(null);
    setFormData({ sk_id_curr: String(exp.sk_id_curr) });
    setSelectedModelId(models.some((entry) => modelKey(entry.model) === firstKey) ? firstKey : null);
    setCompareMode(Boolean(secondKey));
    if (secondKey) setSelectedModelIdB(models.some((entry) => modelKey(entry.model) === secondKey) ? secondKey : null);
    setDraftSnapshot(first.snapshot_id);
    const numeric = {}, categorical = {};
    Object.entries(first.overrides || {}).forEach(([key, value]) => {
      (CATEGORICAL_FIELDS.some((field) => field.key === key) ? categorical : numeric)[key] = value;
    });
    setNumericOverrides(numeric);
    setCategoricalOverrides(categorical);
    setAssessmentMode(Object.keys(first.overrides || {}).length ? "manual" : "auto");
    setThreshold(first.experimental_threshold == null ? "" : String(first.experimental_threshold));
    setActiveTab("new-assessment");
    if (!models.some((entry) => modelKey(entry.model) === firstKey) ||
        (secondKey && !models.some((entry) => modelKey(entry.model) === secondKey)))
      setError("A saved model version is unavailable. The historical result remains readable, but this draft cannot run until a compatible version is selected.");
    else setError("");
  };
  const incompatible = clientFeatures ? Object.entries({ ...numericOverrides, ...categoricalOverrides }).filter(([key, value]) =>
    !clientFeatures.override_fields.includes(key) ||
    (typeof value === "string" && !clientFeatures.categorical_options?.[key]?.includes(value))
  ) : [];
  const selectedA = models.find((entry) => modelKey(entry.model) === selectedModelId);
  const selectedB = models.find((entry) => modelKey(entry.model) === selectedModelIdB);
  const pairError = compareMode && selectedA && selectedB
    ? selectedModelId === selectedModelIdB
      ? "Choose two different versions."
      : selectedA.snapshot_id !== selectedB.snapshot_id
        ? `These versions use different snapshots: ${selectedA.snapshot_id} and ${selectedB.snapshot_id}. Choose versions on the same snapshot.`
        : ""
    : "";

  const profileContent = <>
<h2 id="profile-title">Applicant profile</h2>              <div className="mb-5">
                <label htmlFor="assessment-client-id" className="block text-sm font-medium mb-2 text-main">
                  Client ID
                </label>
                <input
                  type="number"
                  id="assessment-client-id"
                  name="sk_id_curr"
                  className="form-input"
                  value={formData.sk_id_curr}
                  onChange={handleFormChange}
                  required
                  placeholder="e.g. 100042"
                />
              </div>

              <button type="button" className="profile-choose" onClick={() => { setProfileOpen(false); setActiveTab("select-client"); }}>Search profiles and presets</button>
              {clientFeatures && <p className="profile-context">Snapshot: {clientFeatures.snapshot_id}<br />Version: {selectedModelId ? modelLabel(JSON.parse(selectedModelId)) : "Unavailable"}</p>}
              {formData.sk_id_curr && (
                <>
                  {featuresLoading && (
                    <div role="status" className="mb-5 text-xs text-muted text-center py-2">
                      Loading client data...
                    </div>
                  )}

                  {featuresError && (
                    <div className="mb-5 text-xs text-error">
                      {featuresError} <button type="button" className="underline" onClick={() => setFeatureAttempt((value) => value + 1)}>Retry loading profile</button>
                    </div>
                  )}

                  {clientFeatures && !featuresLoading && (
                    <div className="mb-6">
                      <div className="flex gap-3 mb-5">
                        {[
                          { id: "auto", label: "Auto" },
                          { id: "manual", label: "Manual Override" },
                        ].map(({ id, icon, label }) => (
                          <button
                            key={id}
                            type="button"
                            onClick={() => setAssessmentMode(id)}
                            className={`flex-1 py-2 px-3 rounded-sm text-sm font-medium border transition-all ${
                              assessmentMode === id
                                ? "border-primary bg-primary text-primary-foreground"
                                : "border-border text-muted hover:text-main"
                            }`}
                          >
                            {icon} {label}
                          </button>
                        ))}
                      </div>

                      {assessmentMode === "auto" && (
                        <p className="text-xs text-muted text-center py-2">
                          All client data will be used as stored in the
                          database.
                        </p>
                      )}

                      <FeatureOverridePanel
                            readOnly={assessmentMode === "auto"}
                            features={clientFeatures}
                            numericOverrides={numericOverrides}
                            categoricalOverrides={categoricalOverrides}
                            onChange={(numDelta, catDelta) => {
                              setNumericOverrides(numDelta);
                              setCategoricalOverrides(catDelta);
                            }}
                          />
                    </div>
                  )}
                </>
              )}


  </>;
  const versionContent = <>
<h3 id="versions-title">Versions in this run</h3>
              <p className="playground-subtitle">Choose from the released model catalog. The selected version determines the profile snapshot.</p>
                            {models.length > 0 && (
                <div className="mb-5">
                  <label htmlFor="catalog-search" className="block text-sm font-medium mb-2 text-main">Search catalog</label>
                  <input id="catalog-search" className="form-input mb-4" value={modelSearch} onChange={(event) => setModelSearch(event.target.value)} placeholder="Family or version" />
                  <label htmlFor="assessment-model" className="block text-sm font-medium mb-2 text-main">
                    Scoring Model
                  </label>
                  <select
                    id="assessment-model"
                    className="form-select"
                    value={selectedModelId ?? ""}
                    onChange={(e) => setSelectedModelId(e.target.value)}
                    disabled={loading}
                  >
                    <option value="" disabled>Choose a released version</option>
                    <ModelOptions models={models.filter((entry) => modelKey(entry.model) === selectedModelId || modelLabel(entry.model).toLowerCase().includes(modelSearch.toLowerCase()))} />
                  </select>
                  {selectedModelId && <p className="text-xs text-muted mt-2 break-all">Selected: {JSON.parse(selectedModelId).registered_name} · Version: {JSON.parse(selectedModelId).version}</p>}

                </div>
              )}

              {(models.length >= 2 || compareMode) && (
                <div className="mb-5">
                  <label className="flex items-center gap-2 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={compareMode}
                      onChange={(e) => setCompareMode(e.target.checked)}
                      disabled={loading}
                      className="accent-primary"
                    />
                    <span className="text-sm text-main">
                      model comparison mode
                    </span>
                  </label>
                  {compareMode && (
                    <div className="mt-3">
                      <p className="text-xs text-muted">
                        Category edits use the intersection of both fitted
                        vocabularies. Both versions must use the same snapshot
                        and identical overrides. Historical aggregates stay
                        fixed.
                      </p>
                      <label htmlFor="assessment-model-b" className="block text-sm font-medium mb-2 text-main">
                        Model B
                      </label>
                      <select
                        id="assessment-model-b"
                        className="form-select"
                        value={selectedModelIdB ?? ""}
                        onChange={(e) => setSelectedModelIdB(e.target.value)}
                        disabled={loading}
                      >
                        <option value="" disabled>Choose a released version</option>
                        <ModelOptions models={models} />
                      </select>
                      {pairError && <p role="alert" className="text-error text-sm mt-2 break-words">{pairError}</p>}
                    </div>
                  )}
                </div>
              )}

              <label className="block text-sm font-medium mb-2">Experimental threshold (0–1)
                <input aria-label="Experimental threshold" className="form-input" type="number" min="0" max="1" step="any" value={threshold} onChange={(e) => setThreshold(e.target.value)} placeholder="Model threshold" />
              </label>
              {incompatible.length > 0 && <div role="alert" className="text-error">Incompatible edits:
                {incompatible.map(([key]) => <span key={key}> {key} <button type="button" onClick={() => {
                  setNumericOverrides((old) => Object.fromEntries(Object.entries(old).filter(([name]) => name !== key)));
                  setCategoricalOverrides((old) => Object.fromEntries(Object.entries(old).filter(([name]) => name !== key)));
                }}>Reset {key}</button></span>)}. Reset or change these edits before running.
              </div>}
              {catalogLoaded && models.length === 0 && <p>No release is available. <button type="button" className="underline" onClick={() => { setError(""); setCatalogLoaded(false); setCatalogAttempt((value) => value + 1); }}>Retry catalog</button></p>}
              {catalogLoaded && models.length === 1 && <p>A second model is required for comparison.</p>}
              {models.length >= 2 && !models.some((a, index) => models.slice(index + 1).some((b) => a.snapshot_id === b.snapshot_id)) && (
                <p>No compatible pair of models shares a snapshot.</p>
              )}


  </>;

  return (
    <div className="w-full">
      <h1 className="mb-4 text-2xl font-semibold text-main">Dashboard</h1>
      <div
        role="note"
        className="mb-6 p-4 border border-warning rounded-md bg-warning-bg text-main"
      >
        Demonstration predictions on the historical Home Credit dataset.
        Monetary values use Home Credit units. Historical aggregates
        stay fixed in every scenario.
      </div>

      {error && (
        <div role="alert" className="p-4 rounded-sm text-sm mb-4 border border-red-300 bg-error-bg text-error">
          {error} {catalogFailed && <button type="button" className="underline" onClick={() => { setError(""); setCatalogFailed(false); setCatalogAttempt((value) => value + 1); }}>Retry catalog</button>}
        </div>
      )}

      <div className="flex flex-wrap gap-x-6 gap-y-2 border-b border-border mb-8">
        {[
          {
            id: "new-assessment",
            label: "New Assessment",
            icon: <PlusCircleIcon />,
          },
          { id: "select-client", label: "Select Client", icon: <UserIcon /> },
          { id: "history", label: "Experiments Log", icon: <HistoryIcon /> },
        ].map(({ id, label, icon }) => (
          <button
            key={id}
            id={id === "history" ? "history-tab" : undefined}
            onClick={() => setActiveTab(id)}
            className={`pb-4 px-1 flex items-center gap-2 text-sm font-medium transition-all border-b-2 ${
              activeTab === id
                ? "border-primary text-main"
                : "border-transparent text-muted hover:text-main"
            }`}
          >
            {icon} {label}
          </button>
        ))}
      </div>

      {activeTab === "new-assessment" && (
        <form className="playground-layout" onSubmit={handleSubmitAssessment}>
          <button type="button" className="profile-open" ref={profileOpenerRef} onClick={() => setProfileOpen(true)}>Applicant profile{formData.sk_id_curr ? ` · ${formData.sk_id_curr}` : ""}</button>
          {wideScreen ? <aside className="playground-profile">{profileContent}</aside> : profileOpen ? <ProfileDialog openerRef={profileOpenerRef} onClose={() => setProfileOpen(false)}>{profileContent}</ProfileDialog> : null}
          <div className="playground-workspace">
            <h2 className="playground-heading">New Credit Risk Assessment</h2>
            <p className="playground-subtitle">Choose an exact released version and run it on the selected profile.</p>
                  {lastRun ? (
        <section className="mb-6 p-4 border border-border rounded-md bg-card" aria-label="Overview">
          <div className="result-views" aria-label="Result views">
            <button type="button" aria-pressed={resultView === "overview"} onClick={() => setResultView("overview")}>Overview</button>
            <button type="button" aria-pressed={resultView === "explain"} onClick={() => setResultView("explain")}>Explain</button>
            <button type="button" aria-pressed={resultView === "what-if"} onClick={() => setResultView("what-if")}>What-if</button>
          </div>
          <p className="text-sm text-muted">{lastRun.revision === draftRef.current.revision && draftRef.current.key === draftKey ? "Current run" : "Previous run · the draft has changed"} · Profile {lastRun.experiment.sk_id_curr}</p>
          {resultView === "overview" && <>{lastRun.experiment.results.map((result) => (
            <div className="mt-3 break-words" key={modelKey(result.model)}>
              <p className="font-medium">{result.model.registered_name}</p>
              <p className="text-sm">Version: {result.model.version}</p>
              <p>Predicted PD: {result.probability == null ? "Unavailable" : `${(result.probability * 100).toFixed(1)}%`}</p>
              {lastRun.experiment.results.length === 2 && typeof result.probability === "number" && <meter className="pd-meter" min="0" max="1" value={result.probability} aria-label={`Predicted PD for ${modelLabel(result.model)} on a scale from 0 to 100 percent`} />}
              <p className="text-sm">Threshold: {result.threshold == null ? "Unavailable" : `${(result.threshold * 100).toFixed(1)}%`}</p>
              <p className="text-sm text-muted">Snapshot: {result.snapshot_id ?? "Unavailable"} · Run: {result.run_id ?? "Unavailable"} · Feature set: {result.feature_set_id ?? "Unavailable"} · Preprocessing: {result.preprocessing_id ?? "Unavailable"}</p>
            </div>
          ))}
          {lastRun.experiment.results.length === 2 && <p className="text-xs text-muted">PD scale: 0–100%</p>}
          {lastRun.experiment.results.length === 2 && <p className="mt-3 text-sm font-medium">PD difference: {lastRun.experiment.results.every((result) => typeof result.probability === "number") ? `${(Math.abs(lastRun.experiment.results[0].probability - lastRun.experiment.results[1].probability) * 100).toFixed(2)} percentage points` : "Unavailable"}</p>}
          </>}
          {resultView === "explain" && <>{lastRun.experiment.results.length > 1 ? <label className="block text-sm mt-4">Explanation focus
            <select className="form-select mt-1" value={explanationFocus ?? ""} onChange={(event) => setExplanationFocus(event.target.value)}>
              {lastRun.experiment.results.map((result) => <option key={modelKey(result.model)} value={modelKey(result.model)}>{modelLabel(result.model)}</option>)}
            </select>
          </label> : <p className="text-sm text-muted mt-3">Explanation focus: {modelLabel(lastRun.experiment.results[0].model)}</p>}
          {(() => {
            const focused = lastRun.experiment.results.find((result) => modelKey(result.model) === explanationFocus) || lastRun.experiment.results[0];
            const explanation = explanationData(focused.explanation);
            return <><RiskLens result={focused} />{explanation && <ShapWaterfallChart shapValues={explanation} loading={false} />}</>;
          })()}
          </>}
          {resultView === "what-if" && <div className="mt-4">
            <h3 className="font-semibold">Scenario comparison</h3>
            <p className="text-sm text-muted">Server predictions for the same version and snapshot. PD scale: 0–100%.</p>
            {lastRun.experiment.results.map((result) => <div key={modelKey(result.model)} className="mt-4 break-words">
              <p className="font-medium">{modelLabel(result.model)}</p>
              {[["Baseline", result.baseline?.probability], ["Modified", result.probability]].map(([label, probability]) => <div key={label} className="mt-2">
                <p>{label}: {probability == null ? "Unavailable" : `${(probability * 100).toFixed(1)}%`}</p>
                {probability != null && <meter className="pd-meter" min="0" max="1" value={probability} aria-label={`${label} PD for ${modelLabel(result.model)} on a scale from 0 to 100 percent`} />}
              </div>)}
              <p className="text-sm mt-2">Change: {result.baseline?.probability == null || result.probability == null ? "Unavailable" : `${((result.probability - result.baseline.probability) * 100).toFixed(2)} percentage points`}</p>
              {!result.baseline && <p className="text-sm text-muted">Baseline was not saved for this result.</p>}
            </div>)}
          </div>}
          <button type="button" className="profile-choose" onClick={(event) => { resultOpenerRef.current = event.currentTarget; setSelectedExperiment(lastRun.experiment); }}>Open result details</button>
        </section>
      ) : <section className="playground-empty" aria-label="Overview"><h2>Overview</h2><p>Select a profile and run a version to see its predicted PD and provenance.</p></section>}

            <section className="playground-run" aria-label="Run settings">
              {mobileScreen ? <>
                <button type="button" className="versions-open" ref={versionOpenerRef} onClick={() => setVersionsOpen(true)}>Choose run versions</button>
                {versionsOpen && <VersionDialog openerRef={versionOpenerRef} onClose={() => setVersionsOpen(false)}>{versionContent}</VersionDialog>}
              </> : versionContent}
              {invalidThreshold && <p role="alert" className="text-error text-sm mb-2">Experimental threshold must be between 0 and 1. Open versions to correct it.</p>}
              {loading && <p role="status" className="text-sm text-muted mb-2">Running assessment…</p>}
              <button
                type="submit"
                className="w-full py-3 text-base font-medium rounded-sm bg-primary text-primary-foreground hover:bg-primary-hover transition-all disabled:opacity-60"
                disabled={
                  loading ||
                  invalidThreshold ||
                  featuresLoading ||
                  !clientFeatures ||
                  (clientFeatures.model && modelKey(clientFeatures.model) !== selectedModelId) ||
                  incompatible.length > 0 ||
                  !selectedModelId ||
                  (compareMode &&
                    (!selectedModelIdB ||
                      selectedModelId === selectedModelIdB ||
                      models.find((m) => modelKey(m.model) === selectedModelIdB)
                        ?.snapshot_id !== clientFeatures.snapshot_id))
                }
              >
                {loading
                  ? "Processing..."
                  : compareMode
                    ? "Compare Models"
                    : "Get Assessment"}
              </button>

            </section>
          </div>
        </form>
      )}

      {activeTab === "history" && (
        <div>
          {!loading && !error && experiments.length === 0 && <p className="text-sm text-muted">No saved experiments yet. Run an assessment to see it here.</p>}
          {loading && <p role="status" className="text-sm text-muted">Loading experiments...</p>}
          {experiments.length > 0 && (
            <div className="flex justify-end mb-4">
              <button
                onClick={() => {
                  setDeleteTargetId(null);
                  setDeleteError("");
                  setShowDeleteModal(true);
                }}
                className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-error border border-error rounded-sm hover:bg-error-bg transition-colors"
              >
                <TrashIcon /> delete all
              </button>
            </div>
          )}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
            {experiments.map((exp, index) => {
              const display = getExperimentDisplay(exp);
              return (
                <div
                  key={exp.id}
                  className="bg-card border border-border rounded-md p-6 shadow-sm flex flex-col cursor-pointer hover:border-primary transition-colors"
                  onClick={(event) => {
                    resultOpenerRef.current = event.currentTarget.querySelector("[data-open-result]");
                    setSelectedExperiment(exp);
                  }}
                >
                  <div className="flex justify-between items-center mb-4">
                    <span className="text-xs font-medium text-muted">
                      #{experiments.length - index}
                    </span>
                    <div className="flex items-center gap-2">
                      <span className="px-2 py-1 rounded-full text-[10px] font-bold tracking-wider bg-blue-100 text-blue-700 dark:bg-blue-900/30 dark:text-blue-300">
                        {display.type === "compare" ? "COMPARE" : "SINGLE"}
                      </span>
                    </div>
                  </div>

                  {display.type === "compare" ? (
                    <div className="mb-4 space-y-2">
                      {[display.a, display.b].map((m, i) => (
                        <div
                          key={i}
                          className="flex justify-between items-center text-xs"
                        >
                          <span className="text-muted truncate max-w-[120px]">
                            {m.model_name}
                          </span>
                          <div className="flex items-center gap-2">
                            <span className="text-main font-medium">
                              {m.probability == null ? "Unavailable" : `${(m.probability * 100).toFixed(1)}%`}
                            </span>
                            <span
                              className={`px-1.5 py-0.5 rounded-full text-[9px] font-bold ${getRiskColor(m.risk_label)}`}
                            >
                              {m.risk_label}
                            </span>
                          </div>
                        </div>
                      ))}
                      <p className="text-xs text-muted pt-1">
                        Diff:{" "}
                        <span
                          className={`font-semibold ${display.score_diff_pp < 5 ? "text-success" : display.score_diff_pp < 15 ? "text-warning" : "text-error"}`}
                        >
                          {display.score_diff_pp == null ? "Unavailable" : `${display.score_diff_pp} percentage points`}
                        </span>
                      </p>
                    </div>
                  ) : (
                    <div className="mb-4">
                      {display.model_name && (
                        <div className="flex items-center gap-2 mb-1">
                          <p className="text-xs text-muted">
                            {display.model_name}
                          </p>
                          {display.risk_label && (
                            <span
                              className={`px-1.5 py-0.5 rounded-full text-[9px] font-bold ${getRiskColor(display.risk_label)}`}
                            >
                              {display.risk_label}
                            </span>
                          )}
                        </div>
                      )}
                      <p className="text-lg font-bold text-main">
                        {display.probability != null
                          ? `${(display.probability * 100).toFixed(1)}%`
                          : "—"}
                      </p>
                    </div>
                  )}

                  <div className="mb-4">
                    <p className="text-xs text-muted">
                      Client ID: {exp.sk_id_curr}
                    </p>
                    <p className="text-xs text-muted mt-0.5">
                      Snapshot: {exp.results[0].snapshot_id}
                    </p>
                  </div>

                  <div className="flex flex-wrap gap-2 justify-between items-center pt-4 border-t border-border mt-auto">
                    <button type="button" data-open-result className="text-xs font-semibold text-main underline underline-offset-2" onClick={(event) => {
                      event.stopPropagation();
                      resultOpenerRef.current = event.currentTarget;
                      setSelectedExperiment(exp);
                    }}>Open result</button>
                    <span className="text-[10px] text-muted">
                      {new Date(exp.created_at).toLocaleDateString("ru-RU")}
                    </span>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        setDeleteTargetId(exp.id);
                        setDeleteError("");
                        setShowDeleteModal(true);
                      }}
                      className="flex items-center gap-1.5 px-2 py-1 text-[11px] font-semibold text-error hover:bg-red-50 dark:hover:bg-red-900/20 rounded transition-colors"
                    >
                      <TrashIcon /> delete
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {activeTab === "select-client" && (
        <ClientSelector
          snapshotId={
            models.find((m) => modelKey(m.model) === selectedModelId)
              ?.snapshot_id
          }
          onClientSelected={handleClientSelected}
        />
      )}

      {selectedExperiment && (
        <ExperimentResultModal
          exp={selectedExperiment}
          returnFocusRef={resultOpenerRef}
          onClose={() => setSelectedExperiment(null)}
          onRepeat={(exp) => {
            resultOpenerRef.current = null;
            repeatExperiment(exp);
          }}
        />
      )}

      {showDeleteModal && (
        <ConfirmModal
          fallbackFocus={focusDraftOrHistory}
          message={deleteTargetId === null ? "All experiment history will be permanently removed." : "This experiment will be permanently removed."}
          error={deleteError}
          pending={deleting}
          onConfirm={confirmDeleteExperiment}
          onCancel={() => { if (!deleting) setShowDeleteModal(false); }}
        />
      )}
    </div>
  );
}
