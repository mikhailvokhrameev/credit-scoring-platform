import { vi, test, expect, beforeEach } from "vitest";
import { render, screen, waitFor, fireEvent } from "@testing-library/react";
import Models from "../pages/Models";
import Dashboard from "../pages/Dashboard";
import { explanationData, modelKey } from "../registry";
import ShapWaterfallChart from "../components/ShapWaterfallChart";
import FeatureOverridePanel from "../components/FeatureOverridePanel";
import { modelsAPI, clientsAPI, experimentsAPI } from "../api";
vi.mock("../api", () => ({
  modelsAPI: { getAll: vi.fn(), compare: vi.fn() },
  clientsAPI: { getFeatures: vi.fn(), getPresets: vi.fn() },
  experimentsAPI: { create: vi.fn(), getAll: vi.fn(), delete: vi.fn(), clearAll: vi.fn() },
}));
const ref = { registered_name: "credit-lgbm", version: "17" };
const refB = { registered_name: "credit-logreg", version: "3" };
const catalog = {
  release_id: "release-1",
  default: ref,
  models: [ref, refB].map((model) => ({
    model,
    algorithm: "LightGBM",
    trained_at: null,
    status_at_release: "included",
    snapshot_id: "snapshot-1",
    feature_set_id: "features-1",
    metrics: { final_oof_roc_auc: 0.78, holdout_roc_auc: 0.76 },
  })),
};
const result = {
  model: ref,
  probability: 0.2,
  threshold: 0.4,
  risk_label: "Low",
  snapshot_id: "snapshot-1",
  run_id: "run-old",
  feature_set_id: "features-1",
  preprocessing_id: "prep-1",
  overrides: {},
  explanation: null,
};
const experiment = {
  id: 1,
  sk_id_curr: 41,
  created_at: "2026-01-01",
  experiment_type: "single",
  results: [result],
};
beforeEach(() => {
  vi.clearAllMocks();
  modelsAPI.getAll.mockResolvedValue({ data: catalog });
  clientsAPI.getFeatures.mockImplementation(
    async (_id, _snapshot, model = ref) => ({
      data: {
        client_id: 41,
        model,
        snapshot_id: "snapshot-1",
        application: { AMT_CREDIT: 100, DAYS_BIRTH: -14600, FLAG_OWN_CAR: "Y" },
        override_fields: ["AMT_CREDIT", "DAYS_BIRTH", "FLAG_OWN_CAR"],
        categorical_options: { FLAG_OWN_CAR: ["Y", "N"] },
      },
    }),
  );
  experimentsAPI.create.mockResolvedValue({ data: experiment });
});
test("an empty release explains that no models are available", async () => {
  modelsAPI.getAll.mockResolvedValue({ data: { default: null, models: [] } });
  render(<Dashboard />);
  expect(await screen.findByText(/No release is available/)).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Get Assessment" })).toBeDisabled();
});

test("incompatible versions explain their different snapshots before a profile is selected", async () => {
  modelsAPI.getAll.mockResolvedValue({ data: { ...catalog, models: [catalog.models[0], { ...catalog.models[1], snapshot_id: "snapshot-2" }] } });
  render(<Dashboard />);
  fireEvent.click(await screen.findByRole("checkbox"));
  expect(screen.getByRole("alert")).toHaveTextContent("snapshot-1 and snapshot-2");
  expect(screen.getByRole("button", { name: "Compare Models" })).toBeDisabled();
});

test("overview compares unrounded PDs on the same scale", async () => {
  modelsAPI.compare.mockResolvedValue({ data: { ...experiment, experiment_type: "compare", results: [{ ...result, probability: 0.12344 }, { ...result, model: refB, probability: 0.12396 }] } });
  render(<Dashboard />);
  fireEvent.change(screen.getByPlaceholderText("e.g. 100042"), { target: { value: "41" } });
  await screen.findByText("Manual Override");
  fireEvent.click(screen.getByRole("checkbox"));
  await waitFor(() => expect(screen.getByText("Compare Models")).toBeEnabled());
  fireEvent.click(screen.getByText("Compare Models"));
  fireEvent.click(await screen.findByRole("button", { name: "Close", exact: true }));
  const overview = screen.getByRole("region", { name: "Overview" });
  expect(overview).toHaveTextContent("PD difference: 0.05 percentage points");
  expect(overview.querySelectorAll('meter[min="0"][max="1"]')).toHaveLength(2);
});
test("catalog exposes exact versions and evaluation partitions in the fingerprint", async () => {
  render(<Models />);
  fireEvent.click(await screen.findByRole("button", { name: /credit-lgbm.*version/i }));
  fireEvent.click(screen.getByRole("button", { name: /credit-lgbm v17/i }));
  expect(screen.getByText("holdout_roc_auc")).toBeInTheDocument();
  expect(screen.getByText("final_oof_roc_auc")).toBeInTheDocument();
  expect(screen.getByText("snapshot-1")).toBeInTheDocument();
  expect(screen.queryByText(/Add Model/)).toBeNull();
  expect(screen.queryByText(/delete/i)).toBeNull();
});
test("runtime options preserve all controls and serialize null and raw negative days", async () => {
  const onChange = vi.fn();
  render(
    <FeatureOverridePanel
      features={{
        numeric_features: { DAYS_BIRTH: -14600, AMT_CREDIT: 100 },
        categorical_features: { FLAG_OWN_CAR: "Y" },
        override_fields: ["DAYS_BIRTH", "AMT_CREDIT", "FLAG_OWN_CAR"],
        categorical_options: { FLAG_OWN_CAR: ["Y", "N"] },
      }}
      onChange={onChange}
    />,
  );
  expect(screen.getAllByRole("spinbutton")).toHaveLength(10);
  expect(screen.getAllByRole("combobox")).toHaveLength(5);
  fireEvent.change(screen.getByRole("spinbutton", { name: "Age (years)" }), {
    target: { value: "41" },
  });
  await waitFor(() =>
    expect(onChange).toHaveBeenLastCalledWith({ DAYS_BIRTH: -14965 }, {}),
  );
  fireEvent.change(screen.getByRole("spinbutton", { name: "Loan Amount" }), {
    target: { value: "" },
  });
  await waitFor(() =>
    expect(onChange).toHaveBeenLastCalledWith(
      { DAYS_BIRTH: -14965, AMT_CREDIT: null },
      {},
    ),
  );
  expect(screen.getByRole("option", { name: "N" })).toBeInTheDocument();
});
test("prediction submits exact default and pinned snapshot; serving failure remains visible", async () => {
  experimentsAPI.create.mockRejectedValue({
    response: { status: 409, data: { detail: "Snapshot is unavailable" } },
  });
  render(<Dashboard />);
  fireEvent.change(screen.getByPlaceholderText("e.g. 100042"), {
    target: { value: "41" },
  });
  await screen.findByText("Manual Override");
  fireEvent.click(screen.getByText("Get Assessment"));
  await waitFor(() =>
    expect(experimentsAPI.create).toHaveBeenCalledWith({
      sk_id_curr: 41,
      model: ref,
      snapshot_id: "snapshot-1",
      overrides: {},
      explain: true,
    }),
  );
  expect(
    await screen.findByText("Snapshot is unavailable"),
  ).toBeInTheDocument();
});
test("history uses saved exact version even when current catalog changes", async () => {
  experimentsAPI.getAll.mockResolvedValue({ data: [experiment] });
  render(<Dashboard />);
  fireEvent.click(screen.getByText("Experiments Log"));
  expect(await screen.findByText("credit-lgbm v17")).toBeInTheDocument();
  fireEvent.click(screen.getByText("credit-lgbm v17"));
  expect(await screen.findByText(/run-old/)).toBeInTheDocument();
});
test("comparison uses exact refs and a single common snapshot and overrides", async () => {
  modelsAPI.compare.mockResolvedValue({
    data: {
      ...experiment,
      experiment_type: "compare",
      results: [result, { ...result, model: refB }],
    },
  });
  render(<Dashboard />);
  fireEvent.change(screen.getByPlaceholderText("e.g. 100042"), {
    target: { value: "41" },
  });
  await screen.findByText("Manual Override");
  fireEvent.click(screen.getByRole("checkbox"));
  await waitFor(() => expect(screen.getByText("Compare Models")).toBeEnabled());
  fireEvent.click(screen.getByText("Compare Models"));
  await waitFor(() =>
    expect(modelsAPI.compare).toHaveBeenCalledWith({
      sk_id_curr: 41,
      model_a: ref,
      model_b: refB,
      snapshot_id: "snapshot-1",
      overrides: {},
      explain: true,
    }),
  );
  expect(await screen.findByText("Model Comparison")).toBeInTheDocument();
});

test("explains when a second model or a compatible pair is unavailable", async () => {
  modelsAPI.getAll.mockResolvedValueOnce({ data: { ...catalog, models: [catalog.models[0]] } });
  const { unmount } = render(<Dashboard />);
  expect(await screen.findByText(/a second model is required/i)).toBeInTheDocument();
  unmount();
  modelsAPI.getAll.mockResolvedValueOnce({
    data: { ...catalog, models: [catalog.models[0], { ...catalog.models[1], snapshot_id: "different" }] },
  });
  render(<Dashboard />);
  expect(await screen.findByText(/no compatible pair/i)).toBeInTheDocument();
});

test("explains when the catalog cannot be reached", async () => {
  modelsAPI.getAll.mockRejectedValueOnce({ response: { status: 503 } });
  render(<Dashboard />);
  expect(await screen.findByText(/catalog could not be reached/i)).toBeInTheDocument();
});

test("selecting another exact version loads its snapshot and submits that version", async () => {
  render(<Dashboard />);
  await screen.findByRole("option", { name: /credit-logreg v3/ });
  fireEvent.change(screen.getByRole("combobox"), {
    target: { value: JSON.stringify(refB) },
  });
  fireEvent.change(screen.getByPlaceholderText("e.g. 100042"), {
    target: { value: "41" },
  });
  await screen.findByText("Manual Override");
  fireEvent.click(screen.getByText("Get Assessment"));
  await waitFor(() =>
    expect(experimentsAPI.create).toHaveBeenCalledWith(
      expect.objectContaining({ model: refB, snapshot_id: "snapshot-1" }),
    ),
  );
});
test("categorical missing is sent as explicit null and unavailable controls stay visible", async () => {
  const onChange = vi.fn();
  render(
    <FeatureOverridePanel
      features={{
        numeric_features: {},
        categorical_features: { FLAG_OWN_CAR: "Y" },
        override_fields: ["FLAG_OWN_CAR"],
        categorical_options: { FLAG_OWN_CAR: ["Y", "N"] },
      }}
      onChange={onChange}
    />,
  );
  fireEvent.change(screen.getByRole("combobox", { name: "Owns a Car" }), {
    target: { value: "" },
  });
  await waitFor(() =>
    expect(onChange).toHaveBeenLastCalledWith({}, { FLAG_OWN_CAR: null }),
  );
  expect(
    screen.getByRole("spinbutton", { name: "External Score 3" }),
  ).toBeDisabled();
});
test("SHAP visibly labels probability units supplied by serving", () => {
  render(
    <ShapWaterfallChart
      shapValues={{
        expected_value: 0.2,
        features: { AMT_CREDIT: 0.1 },
        other_sum: 0,
        n_other: 0,
        output_space: "probability",
      }}
    />,
  );
  expect(screen.getByText(/probability units/)).toBeInTheDocument();
});

test("small numeric override changes are never silently dropped", async () => {
  const onChange = vi.fn();
  render(
    <FeatureOverridePanel
      features={{
        numeric_features: { EXT_SOURCE_1: 0.5 },
        categorical_features: {},
        override_fields: ["EXT_SOURCE_1"],
        categorical_options: {},
      }}
      onChange={onChange}
    />,
  );
  fireEvent.change(
    screen.getByRole("spinbutton", { name: "External Score 1" }),
    { target: { value: "0.5001" } },
  );
  await waitFor(() =>
    expect(onChange).toHaveBeenLastCalledWith({ EXT_SOURCE_1: 0.5001 }, {}),
  );
});

test("resetting overrides does not submit the prediction form", async () => {
  const submit = vi.fn((e) => e.preventDefault());
  render(
    <form onSubmit={submit}>
      <FeatureOverridePanel
        features={{
          numeric_features: { AMT_CREDIT: 100 },
          categorical_features: {},
          override_fields: ["AMT_CREDIT"],
          categorical_options: {},
        }}
        onChange={() => {}}
      />
    </form>,
  );
  fireEvent.change(screen.getByRole("spinbutton", { name: "Loan Amount" }), {
    target: { value: "200" },
  });
  fireEvent.click(await screen.findByText("↺ Reset all changes"));
  expect(submit).not.toHaveBeenCalled();
  expect(screen.getByRole("spinbutton", { name: "Loan Amount" })).toHaveValue(
    100,
  );
});

test("SHAP chart groups remaining features without losing contribution sum", () => {
  const names = Array.from({ length: 300 }, (_, i) => `feature_${i}`);
  const data = explanationData({
    base_value: -1,
    output_space: "log_odds",
    feature_names: names,
    contributions: names.map((_, i) => i / 10000),
  });
  expect(Object.keys(data.features)).toHaveLength(10);
  expect(data.n_other).toBe(290);
  expect(
    Object.values(data.features).reduce((a, b) => a + b, 0) + data.other_sum,
  ).toBeCloseTo(4.485, 10);
  expect(data.output_space).toBe("log_odds");
});

test("exact model identity is independent of JSON key order", () => {
  expect(modelKey({ version: "17", registered_name: "credit-lgbm" })).toBe(
    modelKey({ registered_name: "credit-lgbm", version: "17" }),
  );
});

test("fractional employment years stay visible and serialize raw days, negative edits rejected", async () => {
  const onChange = vi.fn();
  render(
    <FeatureOverridePanel
      features={{
        numeric_features: { DAYS_EMPLOYED: -365 },
        categorical_features: {},
        override_fields: ["DAYS_EMPLOYED"],
        categorical_options: {},
      }}
      onChange={onChange}
    />,
  );
  const input = screen.getByRole("spinbutton", { name: "Years Employed" });
  fireEvent.change(input, { target: { value: "1.5" } });
  expect(input).toHaveValue(1.5);
  await waitFor(() =>
    expect(onChange).toHaveBeenLastCalledWith({ DAYS_EMPLOYED: -547.5 }, {}),
  );
  onChange.mockClear();
  fireEvent.change(input, { target: { value: "-2" } });
  expect(input).toHaveValue(1.5);
  expect(onChange).not.toHaveBeenCalled();
});
test("same snapshot exact model metadata changes vocabulary; comparison permits only intersection", async () => {
  clientsAPI.getFeatures.mockImplementation(async (id, snapshot, model) => ({
    data: {
      client_id: id,
      model: model || ref,
      snapshot_id: snapshot,
      application: { FLAG_OWN_CAR: "N" },
      override_fields: ["FLAG_OWN_CAR"],
      categorical_options: {
        FLAG_OWN_CAR:
          model?.registered_name === refB.registered_name
            ? ["N", "B_ONLY"]
            : ["N", "A_ONLY"],
      },
    },
  }));
  render(<Dashboard />);
  fireEvent.change(screen.getByPlaceholderText("e.g. 100042"), {
    target: { value: "41" },
  });
  await screen.findByText("Manual Override");
  expect(clientsAPI.getFeatures).toHaveBeenLastCalledWith(
    41,
    "snapshot-1",
    ref,
  );
  fireEvent.click(screen.getByText("Manual Override"));
  expect(screen.getByRole("option", { name: "A_ONLY" })).toBeInTheDocument();
  const selector = screen
    .getAllByRole("combobox")
    .find((select) =>
      [...select.options].some((option) => option.value === modelKey(refB)),
    );
  fireEvent.change(selector, { target: { value: JSON.stringify(refB) } });
  await screen.findByText("Manual Override");
  fireEvent.click(screen.getByText("Manual Override"));
  expect(
    await screen.findByRole("option", { name: "B_ONLY" }),
  ).toBeInTheDocument();
  expect(screen.queryByRole("option", { name: "A_ONLY" })).toBeNull();
  fireEvent.change(selector, { target: { value: JSON.stringify(ref) } });
  await screen.findByText("Manual Override");
  fireEvent.click(screen.getByRole("checkbox"));
  await waitFor(() => expect(screen.getByText("Compare Models")).toBeEnabled());
  fireEvent.click(screen.getByText("Manual Override"));
  expect(screen.queryByRole("option", { name: "A_ONLY" })).toBeNull();
  expect(screen.queryByRole("option", { name: "B_ONLY" })).toBeNull();
  expect(screen.getByRole("option", { name: "N" })).toBeInTheDocument();
});
test("a valid client lookup clears a previous missing-client error", async () => {
  clientsAPI.getFeatures.mockRejectedValueOnce({
    response: { data: { detail: "Missing first client" } },
  });
  render(<Dashboard />);
  const input = screen.getByPlaceholderText("e.g. 100042");
  fireEvent.change(input, { target: { value: "42" } });
  await screen.findByText("Missing first client");
  fireEvent.change(input, { target: { value: "41" } });
  await screen.findByText("Manual Override");
  expect(screen.queryByText("Missing first client")).toBeNull();
});

test("draft keeps edits and threshold after scoring and changing versions", async () => {
  render(<Dashboard />);
  fireEvent.change(screen.getByPlaceholderText("e.g. 100042"), { target: { value: "41" } });
  fireEvent.click(await screen.findByText("Manual Override"));
  fireEvent.change(screen.getByRole("spinbutton", { name: "Loan Amount" }), { target: { value: "250" } });
  fireEvent.change(screen.getByRole("spinbutton", { name: "Experimental threshold" }), { target: { value: "0.3" } });
  fireEvent.click(screen.getByText("Get Assessment"));
  await screen.findByText("Assessment Result");
  expect(experimentsAPI.create).toHaveBeenCalledWith(expect.objectContaining({ overrides: { AMT_CREDIT: 250 }, threshold: 0.3 }));
  fireEvent.click(screen.getByText("Close"));
  const selector = screen.getAllByRole("combobox").find((select) => [...select.options].some((option) => option.value === modelKey(refB)));
  fireEvent.change(selector, { target: { value: modelKey(refB) } });
  await waitFor(() => expect(screen.getByRole("spinbutton", { name: "Loan Amount" })).toHaveValue(250));
  expect(screen.getByRole("spinbutton", { name: "Experimental threshold" })).toHaveValue(0.3);
});

test("history opens as a new draft and keeps the original result", async () => {
  const saved = { ...experiment, results: [{ ...result, overrides: { AMT_CREDIT: 250 }, threshold: 0.3, experimental_threshold: 0.3 }] };
  experimentsAPI.getAll.mockResolvedValue({ data: [saved] });
  render(<Dashboard />);
  fireEvent.click(screen.getByText("Experiments Log"));
  fireEvent.click(await screen.findByText("credit-lgbm v17"));
  fireEvent.click(screen.getByText("Open as new draft"));
  expect(await screen.findByRole("spinbutton", { name: "Loan Amount" })).toHaveValue(250);
  expect(screen.getByRole("spinbutton", { name: "Experimental threshold" })).toHaveValue(0.3);
  expect(experimentsAPI.create).not.toHaveBeenCalled();
});

test("incompatible edits remain visible and block scoring until explicitly reset", async () => {
  clientsAPI.getFeatures.mockImplementation(async (id, snapshot, model) => ({ data: {
    client_id: id, model, snapshot_id: snapshot,
    application: { FLAG_OWN_CAR: "Y" }, override_fields: ["FLAG_OWN_CAR"],
    categorical_options: { FLAG_OWN_CAR: model.version === "17" ? ["Y", "N"] : ["Y"] },
  } }));
  render(<Dashboard />);
  fireEvent.change(screen.getByPlaceholderText("e.g. 100042"), { target: { value: "41" } });
  fireEvent.click(await screen.findByText("Manual Override"));
  fireEvent.change(screen.getByRole("combobox", { name: "Owns a Car" }), { target: { value: "N" } });
  const selector = screen.getAllByRole("combobox").find((select) => [...select.options].some((option) => option.value === modelKey(refB)));
  fireEvent.change(selector, { target: { value: modelKey(refB) } });
  expect(await screen.findByRole("alert")).toHaveTextContent("FLAG_OWN_CAR");
  expect(screen.getByRole("button", { name: "Get Assessment" })).toBeDisabled();
  fireEvent.click(screen.getByRole("button", { name: "Reset FLAG_OWN_CAR" }));
  expect(screen.getByRole("button", { name: "Get Assessment" })).toBeEnabled();
});

test("reopening a canonical-threshold result does not set an experimental threshold", async () => {
  experimentsAPI.getAll.mockResolvedValue({ data: [experiment] });
  render(<Dashboard />);
  fireEvent.click(screen.getByText("Experiments Log"));
  fireEvent.click(await screen.findByText("credit-lgbm v17"));
  fireEvent.click(screen.getByText("Open as new draft"));
  await screen.findByText("Manual Override");
  expect(screen.getByRole("spinbutton", { name: "Experimental threshold" })).toHaveValue(null);
});

test("search results let a family collapse and reopen with matching state", async () => {
  render(<Models />);
  fireEvent.change(await screen.findByRole("searchbox"), { target: { value: "17" } });
  const family = screen.getByRole("button", { name: /credit-lgbm.*version/i });
  expect(family).toHaveAttribute("aria-expanded", "true");
  fireEvent.click(family);
  expect(family).toHaveAttribute("aria-expanded", "false");
  expect(family).toHaveTextContent("+");
  expect(screen.queryByRole("button", { name: /credit-lgbm v17/i })).toBeNull();
  fireEvent.change(screen.getByRole("searchbox"), { target: { value: "credit-lgbm" } });
  expect(screen.getByRole("button", { name: /credit-lgbm v17/i })).toBeInTheDocument();
});

test("a delayed assessment remains a previous result when the draft changes", async () => {
  let resolveAssessment;
  experimentsAPI.create.mockReturnValue(new Promise((resolve) => { resolveAssessment = resolve; }));
  render(<Dashboard />);
  fireEvent.change(screen.getByPlaceholderText("e.g. 100042"), { target: { value: "41" } });
  await screen.findByText("Manual Override");
  fireEvent.click(screen.getByText("Get Assessment"));
  fireEvent.change(screen.getByRole("spinbutton", { name: "Experimental threshold" }), { target: { value: "0.3" } });
  resolveAssessment({ data: experiment });
  expect(await screen.findByText(/previous run/i)).toBeInTheDocument();
  expect(screen.queryByRole("dialog", { name: "Assessment Result" })).toBeNull();
});


test("returning to old draft values does not make an in-flight result current", async () => {
  let resolveAssessment;
  experimentsAPI.create.mockReturnValue(new Promise((resolve) => { resolveAssessment = resolve; }));
  render(<Dashboard />);
  fireEvent.change(screen.getByPlaceholderText("e.g. 100042"), { target: { value: "41" } });
  await screen.findByText("Manual Override");
  fireEvent.click(screen.getByText("Get Assessment"));
  const threshold = screen.getByRole("spinbutton", { name: "Experimental threshold" });
  fireEvent.change(threshold, { target: { value: "0.3" } });
  fireEvent.change(threshold, { target: { value: "" } });
  resolveAssessment({ data: experiment });
  expect(await screen.findByText(/previous run/i)).toBeInTheDocument();
  expect(screen.queryByRole("dialog", { name: "Assessment Result" })).toBeNull();
});

test("a failed assessment keeps the draft and can be retried", async () => {
  experimentsAPI.create.mockRejectedValueOnce({ response: { data: { detail: "Serving unavailable" } } }).mockResolvedValueOnce({ data: experiment });
  render(<Dashboard />);
  fireEvent.change(screen.getByPlaceholderText("e.g. 100042"), { target: { value: "41" } });
  fireEvent.click(await screen.findByText("Manual Override"));
  fireEvent.change(screen.getByRole("spinbutton", { name: "Loan Amount" }), { target: { value: "250" } });
  fireEvent.click(screen.getByText("Get Assessment"));
  expect(await screen.findByText("Serving unavailable")).toBeInTheDocument();
  expect(screen.getByRole("spinbutton", { name: "Loan Amount" })).toHaveValue(250);
  fireEvent.click(screen.getByText("Get Assessment"));
  expect(await screen.findByRole("dialog", { name: "Assessment Result" })).toBeInTheDocument();
  expect(experimentsAPI.create).toHaveBeenLastCalledWith(expect.objectContaining({ overrides: { AMT_CREDIT: 250 } }));
});

test("comparison lets the user choose the explanation focus without changing the draft", async () => {
  modelsAPI.compare.mockResolvedValue({ data: { ...experiment, experiment_type: "compare", results: [result, { ...result, model: refB }] } });
  render(<Dashboard />);
  fireEvent.change(screen.getByPlaceholderText("e.g. 100042"), { target: { value: "41" } });
  await screen.findByText("Manual Override");
  fireEvent.click(screen.getByRole("checkbox", { name: /comparison mode/i }));
  await waitFor(() => expect(screen.getByRole("button", { name: "Compare Models" })).toBeEnabled());
  fireEvent.click(screen.getByRole("button", { name: "Compare Models" }));
  await screen.findByRole("dialog", { name: "Model Comparison" });
  fireEvent.click(screen.getByRole("button", { name: "Close" }));
  fireEvent.click(screen.getByRole("button", { name: "Explain" }));
  fireEvent.change(screen.getByRole("combobox", { name: "Explanation focus" }), { target: { value: modelKey(refB) } });
  expect(screen.getByText(/Explanation unavailable/i)).toBeInTheDocument();
  expect(screen.getByText(/Current run/)).toBeInTheDocument();
});


test("waterfall exposes full contribution values in text when the output scale is unavailable", () => {
  render(<ShapWaterfallChart shapValues={{ expected_value: 0.1, features: { VERY_LONG_FEATURE_NAME_REQUIRING_FULL_DISPLAY: -0.123456 }, other_sum: 0.02, n_other: 2 }} loading={false} />);
  expect(screen.getByText(/scale unavailable/)).toBeInTheDocument();
  fireEvent.click(screen.getByText("Explanation values"));
  expect(screen.getByText("VERY_LONG_FEATURE_NAME_REQUIRING_FULL_DISPLAY: -0.123456")).toBeInTheDocument();
  expect(screen.getByText("2 other features: +0.02")).toBeInTheDocument();
});


test("history deletion can be cancelled and a failed deletion can be retried", async () => {
  experimentsAPI.getAll.mockResolvedValue({ data: [experiment] });
  experimentsAPI.delete.mockRejectedValueOnce(new Error("unavailable")).mockResolvedValueOnce({});
  render(<Dashboard />);
  fireEvent.click(screen.getByText("Experiments Log"));
  fireEvent.click(await screen.findByRole("button", { name: /^delete$/i }));
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
  expect(experimentsAPI.delete).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: /^delete$/i }));
  fireEvent.click(screen.getByRole("button", { name: "Delete" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Failed to delete experiment");
  fireEvent.click(screen.getByRole("button", { name: "Delete" }));
  await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  expect(experimentsAPI.delete).toHaveBeenCalledTimes(2);
});

test("clearing history requires confirmation and reports errors in the dialog", async () => {
  experimentsAPI.getAll.mockResolvedValue({ data: [experiment] });
  experimentsAPI.clearAll.mockRejectedValueOnce(new Error("unavailable")).mockResolvedValueOnce({});
  render(<Dashboard />);
  fireEvent.click(screen.getByText("Experiments Log"));
  fireEvent.click(await screen.findByRole("button", { name: /delete all/i }));
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
  expect(experimentsAPI.clearAll).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: /delete all/i }));
  fireEvent.click(screen.getByRole("button", { name: "Delete" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Failed to clear history");
  fireEvent.click(screen.getByRole("button", { name: "Delete" }));
  await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  expect(experimentsAPI.clearAll).toHaveBeenCalledTimes(2);
});


test("a draft with an unavailable saved version requires an explicit replacement", async () => {
  const missing = { registered_name: "retired", version: "1" };
  experimentsAPI.getAll.mockResolvedValue({ data: [{ ...experiment, results: [{ ...result, model: missing }] }] });
  render(<Dashboard />);
  fireEvent.click(screen.getByText("Experiments Log"));
  fireEvent.click(await screen.findByRole("button", { name: "Open result" }));
  fireEvent.click(screen.getByRole("button", { name: "Open as new draft" }));
  const selector = screen.getByRole("combobox", { name: "Scoring Model" });
  expect(selector).toHaveDisplayValue("Choose a released version");
  expect(screen.getByRole("button", { name: "Get Assessment" })).toBeDisabled();
  fireEvent.change(selector, { target: { value: modelKey(ref) } });
  expect(selector).toHaveValue(modelKey(ref));
});


test("a delayed catalog does not silently replace an unavailable saved version", async () => {
  let resolveCatalog;
  modelsAPI.getAll.mockReturnValue(new Promise((resolve) => { resolveCatalog = resolve; }));
  const missing = { registered_name: "retired", version: "1" };
  experimentsAPI.getAll.mockResolvedValue({ data: [{ ...experiment, results: [{ ...result, model: missing }] }] });
  render(<Dashboard />);
  fireEvent.click(screen.getByText("Experiments Log"));
  fireEvent.click(await screen.findByRole("button", { name: "Open result" }));
  fireEvent.click(screen.getByRole("button", { name: "Open as new draft" }));
  resolveCatalog({ data: catalog });
  expect(await screen.findByRole("combobox", { name: "Scoring Model" })).toHaveDisplayValue("Choose a released version");
});

test("a comparison with missing probabilities does not invent a score or difference", async () => {
  experimentsAPI.getAll.mockResolvedValue({ data: [{ ...experiment, experiment_type: "compare", results: [{ ...result, probability: null }, { ...result, model: refB }] }] });
  render(<Dashboard />);
  fireEvent.click(screen.getByText("Experiments Log"));
  fireEvent.click(await screen.findByRole("button", { name: "Open result" }));
  expect(screen.queryByText("0.0%", { exact: true })).not.toBeInTheDocument();
  expect(screen.getByRole("dialog")).toHaveTextContent("Score difference unavailable");
});

test("what-if compares the saved baseline and modified PD on a shared scale", async () => {
  experimentsAPI.create.mockResolvedValue({ data: { ...experiment, results: [{ ...result, probability: 0.1234, baseline: { probability: 0.2 } }] } });
  render(<Dashboard />);
  fireEvent.change(screen.getByPlaceholderText("e.g. 100042"), { target: { value: "41" } });
  await screen.findByText("Manual Override");
  fireEvent.click(screen.getByText("Get Assessment"));
  fireEvent.click(await screen.findByRole("button", { name: "Close", exact: true }));
  fireEvent.click(screen.getByRole("button", { name: "What-if" }));
  const view = screen.getByRole("region", { name: "Overview" });
  expect(view).toHaveTextContent("-7.66 percentage points");
  expect(view.querySelectorAll('meter[min="0"][max="1"]')).toHaveLength(2);
});

test("profile exposes server ranges and derived values without allowing edits", () => {
  render(<FeatureOverridePanel features={{
    numeric_features: { DAYS_BIRTH: -14600, AMT_CREDIT: 100 }, categorical_features: {},
    override_fields: ["DAYS_BIRTH", "AMT_CREDIT"], categorical_options: {},
    numeric_ranges: { DAYS_BIRTH: { min: null, max: 0 }, AMT_CREDIT: { min: null, max: null } },
    derived_features: { CREDIT_INCOME_RATIO: 0.5 },
  }} onChange={() => {}} />);
  expect(screen.getByRole("spinbutton", { name: "Age (years)" })).toHaveAttribute("min", "0");
  expect(screen.getByRole("spinbutton", { name: "Loan Amount" })).not.toHaveAttribute("min");
  expect(screen.getByRole("region", { name: "Derived features" })).toHaveTextContent("CREDIT_INCOME_RATIO0.5");
});

test("what-if leaves the change unavailable when the saved baseline is missing", async () => {
  render(<Dashboard />);
  fireEvent.change(screen.getByPlaceholderText("e.g. 100042"), { target: { value: "41" } });
  await screen.findByText("Manual Override");
  fireEvent.click(screen.getByText("Get Assessment"));
  fireEvent.click(await screen.findByRole("button", { name: "Close", exact: true }));
  fireEvent.click(screen.getByRole("button", { name: "What-if" }));
  expect(screen.getByRole("region", { name: "Overview" })).toHaveTextContent("Change: Unavailable");
});
