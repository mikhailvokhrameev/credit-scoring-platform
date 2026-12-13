import { render, screen, within } from "@testing-library/react";
import { expect, test } from "vitest";
import RiskLens from "../components/RiskLens";

test("shows the five largest signed contributions for the focused version", () => {
  render(<RiskLens result={{ model: { registered_name: "credit", version: "42" }, probability: 0.123, explanation: { base_value: 0.1, output_space: "log_odds", feature_names: ["small", "negative", "positive", "fourth", "fifth", "sixth"], contributions: [0.01, -0.5, 0.4, 0.3, -0.2, 0.1] } }} />);
  const lens = screen.getByRole("region", { name: "Risk Lens" });
  expect(within(lens).getByText("credit v42")).toBeInTheDocument();
  expect(within(lens).getByText("Predicted PD: 12.3%")).toBeInTheDocument();
  expect(within(lens).getByText(/log_odds/)).toBeInTheDocument();
  expect(within(lens).getByText("-0.5")).toBeInTheDocument();
  expect(within(lens).queryByText("small")).not.toBeInTheDocument();
});

test("keeps PD visible when explanation is unavailable", () => {
  render(<RiskLens result={{ model: { registered_name: "credit", version: "7" }, probability: 0.2, explanation: null }} />);
  expect(screen.getByText("Predicted PD: 20.0%")).toBeInTheDocument();
  expect(screen.getByText("Explanation unavailable")).toBeInTheDocument();
});
