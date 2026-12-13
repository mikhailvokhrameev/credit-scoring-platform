import { modelLabel } from "../registry";

export default function RiskLens({ result }) {
  const explanation = result.explanation;
  const contributions = explanation?.feature_names?.map((name, index) => ({ name, value: explanation.contributions[index] })).sort ( (a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 5) ?? [];
  const max = Math.max(0, ...contributions.map(({ value }) => Math.abs(value)));

  return <section className="risk-lens" aria-label="Risk Lens">
    <h3>Risk Lens</h3>
    <p className="risk-lens-model">{modelLabel(result.model)}</p>
    <p>Predicted PD: {result.probability == null ? "Unavailable" : `${(result.probability * 100).toFixed(1)}%`}</p>
    {contributions.length ? <>
      <p className="risk-lens-scale">Contribution output_space: {explanation.output_space ?? "Unavailable"}</p>
      <ul className="risk-lens-list">{contributions.map(({ name, value }, index) => <li className="risk-lens-row" key={`${name}-${index}`}>
        <span className="risk-lens-name">{name}</span>
        <span className="risk-lens-value">{value >= 0 ? "+" : ""}{value}</span>
        <span className="risk-lens-track" aria-hidden="true"><span className={`risk-lens-bar ${value < 0 ? "negative" : "positive"}`} style={{ width: `${max ? Math.abs(value) / max * 50 : 0}%` }} /></span>
      </li>)}</ul>
    </> : <p className="risk-lens-scale">Explanation unavailable</p>}
  </section>;
}
