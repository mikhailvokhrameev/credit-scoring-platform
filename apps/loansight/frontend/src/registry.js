export const modelKey = (ref) =>
  JSON.stringify({
    registered_name: ref.registered_name,
    version: ref.version,
  });
export const modelLabel = (ref) => `${ref.registered_name} v${ref.version}`;
export const errorMessage = (error, fallback) => {
  const data = error.response?.data;
  return typeof data?.detail === "string"
    ? data.detail
    : data
      ? JSON.stringify(data)
      : fallback;
};
export const clientPanelData = (data) => ({
  ...data,
  numeric_features: Object.fromEntries(
    Object.entries(data.application).filter(
      ([, value]) => typeof value === "number" || value === null,
    ),
  ),
  categorical_features: Object.fromEntries(
    Object.entries(data.application).filter(
      ([, value]) => typeof value === "string" || value === null,
    ),
  ),
});
// Keep the existing compact waterfall; aggregate all omitted contributions exactly.
export const explanationData = (value) => {
  if (!value) return null;
  const ranked = value.feature_names
    .map((name, index) => [name, value.contributions[index]])
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  return {
    expected_value: value.base_value,
    features: Object.fromEntries(ranked.slice(0, 10)),
    other_sum: ranked
      .slice(10)
      .reduce((sum, [, contribution]) => sum + contribution, 0),
    n_other: Math.max(0, ranked.length - 10),
    output_space: value.output_space,
  };
};

// Compare edits must be recognized by both frozen builders. Original raw values
// remain unchanged; explicit null remains supported for common override fields.
export const comparisonPanelData = (first, second) => ({
  ...first,
  override_fields: first.override_fields.filter((key) =>
    second.override_fields.includes(key),
  ),
  categorical_options: Object.fromEntries(
    Object.entries(first.categorical_options).map(([key, options]) => [
      key,
      options.filter((option) =>
        second.categorical_options[key]?.includes(option),
      ),
    ]),
  ),
});
