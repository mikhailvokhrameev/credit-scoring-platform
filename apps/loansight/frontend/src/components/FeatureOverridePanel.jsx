import { useState } from "react";


export const CATEGORICAL_FIELDS = [
  { key: "FLAG_OWN_CAR", label: "Owns a Car" },
  { key: "FLAG_OWN_REALTY", label: "Owns Real Estate" },
  { key: "NAME_FAMILY_STATUS", label: "Marital Status" },
  { key: "NAME_EDUCATION_TYPE", label: "Education Level" },
  { key: "NAME_INCOME_TYPE", label: "Employment Type" },
];

const NUMERIC_FIELDS = [
  {
    key: "AMT_INCOME_TOTAL",
    label: "Annual Income",
    descriptionTemplate: (c) =>
      `Total annual income of the applicant (in ${c})`,
    step: 1000,
    min: 0,
  },
  {
    key: "AMT_CREDIT",
    label: "Loan Amount",
    descriptionTemplate: (c) => `Total loan amount requested (in ${c})`,
    step: 1000,
    min: 0,
  },
  {
    key: "AMT_ANNUITY",
    label: "Monthly Annuity",
    descriptionTemplate: (c) =>
      `Monthly loan payment in ${c}. Affects debt burden ratios.`,
    step: 100,
    min: 0,
  },
  {
    key: "DAYS_BIRTH",
    label: "Age (years)",
    description:
      "Client age. Stored internally as days, converted for display.",
    step: 1,
    min: 18,
    max: 100,
    isYears: true,
  },
  {
    key: "DAYS_EMPLOYED",
    label: "Years Employed",
    description: "Duration at current job. Negative days converted to years.",
    step: 1,
    min: 0,
    max: 60,
    isYears: true,
  },
  {
    key: "CNT_FAM_MEMBERS",
    label: "Family Members",
    description: "Total number of family members including the applicant.",
    step: 1,
    min: 1,
    max: 20,
  },
  {
    key: "AMT_GOODS_PRICE",
    label: "Goods Price",
    descriptionTemplate: (c) =>
      `Price of the goods for which the loan is taken (in ${c}).`,
    step: 1000,
    min: 0,
  },
  {
    key: "EXT_SOURCE_1",
    label: "External Score 1",
    description: "Normalized external credit rating from bureau #1 (0–1).",
    step: 0.001,
    min: 0,
    max: 1,
  },
  {
    key: "EXT_SOURCE_2",
    label: "External Score 2",
    description: "Normalized external credit rating from bureau #2 (0–1).",
    step: 0.001,
    min: 0,
    max: 1,
  },
  {
    key: "EXT_SOURCE_3",
    label: "External Score 3",
    description: "Normalized external credit rating from bureau #3 (0–1).",
    step: 0.001,
    min: 0,
    max: 1,
  },
];

const INPUT_CLASS =
  "w-full p-[0.625rem] border border-border rounded-sm text-sm bg-bg text-main focus:border-primary focus:outline-none";

export default function FeatureOverridePanel({
  features,
  numericOverrides,
  categoricalOverrides,
  onChange,
  readOnly = false,
  moneyUnit = "Home Credit units",
}) {
  const [localNumeric, setLocalNumeric] = useState({});
  const [localCategorical, setLocalCategorical] = useState({});
  const numeric = numericOverrides ?? localNumeric;
  const categorical = categoricalOverrides ?? localCategorical;
  const change = (nextNumeric, nextCategorical) => {
    if (numericOverrides === undefined) setLocalNumeric(nextNumeric);
    if (categoricalOverrides === undefined) setLocalCategorical(nextCategorical);
    onChange(nextNumeric, nextCategorical);
  };
  const editedNumeric = { ...features.numeric_features, ...numeric };
  const editedCategorical = { ...features.categorical_features, ...categorical };
  const setNumeric = (key, value) => {
    const next = { ...numeric, [key]: value };
    if (Object.is(value, features.numeric_features[key])) delete next[key];
    change(next, categorical);
  };
  const setCategorical = (key, value) => {
    const next = { ...categorical, [key]: value };
    if (Object.is(value, features.categorical_features[key])) delete next[key];
    change(numeric, next);
  };

  const handleNumericChange = (key, rawValue, isYears) => {
    const parsed = parseFloat(rawValue);
    if (isNaN(parsed)) {
      setNumeric(key, null);
      return;
    }
    if (!Number.isFinite(parsed) || (isYears && parsed < 0)) return;
    const stored = isYears ? -(parsed * 365) : parsed;
    setNumeric(key, stored);
  };

  const handleCategoricalChange = (key, value) => {
    setCategorical(key, value || null);
  };

  const handleReset = () => {
    if (!features) return;
    change({}, {});
  };

  const isNumericChanged = (key) => {
    const orig = features?.numeric_features?.[key];
    const edited = editedNumeric[key];
    if (orig === null || orig === undefined) {
      return edited !== null && edited !== undefined;
    }
    if (edited === undefined) return false;
    if (edited === null) return orig !== null;
    return !Object.is(edited, orig);
  };

  const isCategoricalChanged = (key) => {
    const orig = features?.categorical_features?.[key];
    const edited = editedCategorical[key];
    if (orig === null || orig === undefined) {
      return edited !== null && edited !== undefined && edited !== "";
    }
    return edited !== orig;
  };

  const getNumericDisplayValue = (key, isYears) => {
    const val = editedNumeric[key];
    if (val === null || val === undefined) return "";
    return isYears ? Math.abs(val) / 365 : val;
  };

  const getNumericOriginalDisplay = (key, isYears) => {
    const orig = features?.numeric_features?.[key];
    if (orig === null || orig === undefined) return "No data";
    return isYears ? Math.abs(orig) / 365 : orig;
  };

  const getCategoricalOriginalDisplay = (key) => {
    const orig = features?.categorical_features?.[key];
    return orig ?? "No data";
  };

  const hasAnyChange =
    NUMERIC_FIELDS.some((f) => isNumericChanged(f.key)) ||
    CATEGORICAL_FIELDS.some((f) => isCategoricalChanged(f.key));

  return (
    <div>
      {hasAnyChange && !readOnly && (
        <button
          type="button"
          onClick={handleReset}
          className="text-xs text-muted underline cursor-pointer hover:text-main transition-colors mb-4"
        >
          ↺ Reset all changes
        </button>
      )}

      <p className="text-sm font-semibold text-main mb-3">Client Profile</p>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        {CATEGORICAL_FIELDS.map(({ key, label, description }) => {
          const changed = isCategoricalChanged(key);
          const origIsNull = features?.categorical_features?.[key] == null;
          const currentVal = editedCategorical[key] ?? "";
          return (
            <div key={key} className="flex flex-col gap-1">
              <label className="text-sm font-medium text-main flex items-center gap-1">
                {label}
                {changed && (
                  <span className="w-2 h-2 rounded-full bg-blue-500 inline-block" />
                )}
              </label>
              <p className="text-xs text-muted">{description}</p>
              <select
                aria-label={label}
                disabled={readOnly || !features?.override_fields?.includes(key)}
                className={INPUT_CLASS}
                value={currentVal}
                onChange={(e) => handleCategoricalChange(key, e.target.value)}
              >
                {(origIsNull || currentVal !== null) && (
                  <option value="">No data</option>
                )}
                {[
                  ...new Set([
                    ...(features?.categorical_options?.[key] || []),
                    ...(currentVal ? [currentVal] : []),
                  ]),
                ].map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
              <p className="text-xs text-muted break-words">Original: {getCategoricalOriginalDisplay(key)}</p>
            </div>
          );
        })}
      </div>

      <hr className="border-border my-5" />

      <p className="text-sm font-semibold text-main mb-3">
        Financial & Personal Data
      </p>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        {NUMERIC_FIELDS.map(
          ({ key, label, description, descriptionTemplate, isYears }) => {
            const changed = isNumericChanged(key);
            const displayVal = getNumericDisplayValue(key, isYears);
            const range = features.numeric_ranges?.[key];
            const min = isYears ? (range?.max == null ? undefined : -range.max / 365) : range?.min ?? undefined;
            const max = isYears ? (range?.min == null ? undefined : -range.min / 365) : range?.max ?? undefined;
            const desc = descriptionTemplate
              ? descriptionTemplate(moneyUnit)
              : description;
            return (
              <div key={key} className="flex flex-col gap-1">
                <label className="text-sm font-medium text-main flex items-center gap-1">
                  {label}
                  {changed && (
                    <span className="w-2 h-2 rounded-full bg-blue-500 inline-block" />
                  )}
                </label>
                <p className="text-xs text-muted">{desc}</p>
                <input
                  aria-label={label}
                  disabled={readOnly || !features?.override_fields?.includes(key)}
                  type="number"
                  className={INPUT_CLASS}
                  value={displayVal}
                  placeholder={displayVal === "" ? "No data" : undefined}
                  step="any"
                  min={min}
                  max={max}
                  onChange={(e) =>
                    handleNumericChange(key, e.target.value, isYears)
                  }
                />
                {range && (min != null || max != null) && <p className="text-xs text-muted">Allowed: {min != null ? `minimum ${min}` : ""}{min != null && max != null ? ", " : ""}{max != null ? `maximum ${max}` : ""}{isYears ? " years" : ""}</p>}
                <p className="text-xs text-muted break-words">Original: {getNumericOriginalDisplay(key, isYears)}</p>
              </div>
            );
          },
        )}
      </div>
      {Object.keys(features.derived_features || {}).length > 0 && <section className="mt-5" aria-label="Derived features">
        <h3 className="text-sm font-semibold text-main">Derived features</h3>
        <p className="text-xs text-muted mb-3">Original values from the selected version's preprocessing. The modified prediction uses recalculated features.</p>
        <dl className="text-sm break-words">{Object.entries(features.derived_features).map(([name, value]) => <div key={name} className="mb-2"><dt className="font-medium">{name}</dt><dd>{value == null ? "No data" : value}</dd></div>)}</dl>
      </section>}
    </div>
  );
}
