import { describe, expect, it } from "vitest";
import { deltaPts, loadColor, pct } from "./api";

describe("pct", () => {
  it("formats rates as one-decimal percentages", () => {
    expect(pct(0.9175)).toBe("91.8%");
    expect(pct(1)).toBe("100.0%");
    expect(pct(0)).toBe("0.0%");
  });
});

describe("loadColor", () => {
  it("gets darker as a machine-day fills up", () => {
    const light = (c: string) => Number(c.match(/(\d+)%\)$/)![1]);
    expect(light(loadColor(0.2))).toBeGreaterThan(light(loadColor(0.9)));
  });
  it("flags over-capacity in red and clamps negatives", () => {
    expect(loadColor(1.2)).toBe("#d64545");
    expect(loadColor(-1)).toBe(loadColor(0));
  });
});

describe("deltaPts", () => {
  it("shows signed percentage-point changes", () => {
    expect(deltaPts(0.92, 0.905)).toBe("-1.5 pts");
    expect(deltaPts(0.8, 0.85)).toBe("+5.0 pts");
  });
});
