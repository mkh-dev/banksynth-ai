// Demonstration data. Every screen fed by this file shows a "données de démonstration" banner.
// Replace by real results as soon as the experiments produce them (experiments/*.csv).
import casesFile from "./cases_30.json";
import j1 from "./j1.json"; // MEASURED J1 results, written by scripts/analyse_j1.py (M2)
import type { Alert, LlmSummaryRow } from "../types";

export const alerts = casesFile.cases as unknown as Alert[];

export const kpis = {
  alertsMonth: 6090, // measured by the team (month 6, 5 % FPR)
  trueFraudShare: 12.5, // measured
  fprRatioAge: 0.33, // measured: 3.6 % / 11.0 %
  verifierTests: "14 / 14", // measured
};

// Measured on BAF Base (scripts/prepare_data.py): fraud rate per month, %.
export const fraudByMonth = [
  { month: "M0", rate: 1.13 }, { month: "M1", rate: 0.94 }, { month: "M2", rate: 0.88 }, { month: "M3", rate: 0.92 },
  { month: "M4", rate: 1.14 }, { month: "M5", rate: 1.18 }, { month: "M6", rate: 1.34 }, { month: "M7", rate: 1.47 },
];

export const partitions = [
  { name: "Train", months: "0 – 5", use: "Détecteur et générateurs" },
  { name: "Validation", months: "6", use: "Seuil 5 % FPR, choix ; source des alertes J2" },
  { name: "Test", months: "7", use: "Évaluation finale, une seule fois" },
];

// Real quality-gate verdicts and name_email_similarity histograms (seed 0), from experiments/j1.
export interface GeneratorResult {
  name: string; family: string; familyEn: string; realism: number;
  gates: { fid: boolean; real: boolean; div: boolean; priv: boolean };
  verdict: string; reason: string; reasonEn: string;
  hist: { bin: string; real: number; synth: number }[];
}
export const generators = j1.generators as GeneratorResult[];
export const realVsRealC2st: number | null = j1.realVsRealC2st;

// Real J1 results: recall at 5 % FPR on test month 7, mean and sd over 5 seeds (%).
export const j1Results = j1.j1Results as { strategy: string; recall: number; sd: number }[];

// From a dry run of scripts/run_llm_benchmark.py --mock (fake LLM): pipeline check only.
export const llmSummary: LlmSummaryRow[] = [
  { strategy: "prompt_only", compliance_pct: 10, critical_ok: "1/3", shown_rejected: 9, invented_factor_pct: 80, calls_per_case: 1.0, p95_s: 0.9 },
  { strategy: "mono_A", compliance_pct: 50, critical_ok: "1/3", shown_rejected: 5, invented_factor_pct: 40, calls_per_case: 1.0, p95_s: 0.9 },
  { strategy: "mono_B", compliance_pct: 90, critical_ok: "2/3", shown_rejected: 1, invented_factor_pct: 0, calls_per_case: 1.0, p95_s: 2.5 },
  { strategy: "cascade", compliance_pct: 100, critical_ok: "3/3", shown_rejected: 0, invented_factor_pct: 0, calls_per_case: 1.2, p95_s: 3.4 },
  { strategy: "cascade_no_rules", compliance_pct: 100, critical_ok: "3/3", shown_rejected: 0, invented_factor_pct: 0, calls_per_case: 1.5, p95_s: 3.4 },
];

export const latency = Array.from({ length: 30 }, (_, i) => ({
  day: i + 1,
  p95: Math.round(420 + 30 * Math.sin(i / 3) + (i >= 21 && i <= 23 ? [380, 520, 150][i - 21] : 0)),
}));

export const drift = [
  { feature: "income", psi: 0.03 }, { feature: "customer_age", psi: 0.05 }, { feature: "name_email_sim.", psi: 0.04 },
  { feature: "velocity_6h", psi: 0.22 }, { feature: "device_os", psi: 0.06 }, { feature: "credit_risk", psi: 0.08 },
];

// ---------- richer demo series for the console (illustrative, seeded) ----------
function seeded(seed: number) {
  let s = seed;
  return () => ((s = (s * 16807) % 2147483647) - 1) / 2147483646;
}
const rnd = seeded(42);

/** Alerts per day over the last 30 days (≈ 6 090 per month at 5 % FPR). */
export const alertsDaily = Array.from({ length: 30 }, (_, i) => {
  const base = 203 + Math.sin(i / 4) * 18 + (i % 7 === 5 || i % 7 === 6 ? -35 : 0);
  const alerts = Math.round(base + rnd() * 20);
  return { day: `${i + 1}`, alerts, confirmed: Math.round(alerts * (0.11 + rnd() * 0.03)) };
});

export const alertsMonthly = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"].map((m, i) => {
  const alerts = Math.round(5600 + Math.sin(i / 2) * 400 + rnd() * 300);
  return { day: m, alerts, confirmed: Math.round(alerts * (0.115 + rnd() * 0.02)) };
});

/** Where explanations ended in the cascade (share of alerts). */
export const routeMix = [
  { name: "Modèle A validé", en: "Model A accepted", value: 71, color: "#7F56D9" },
  { name: "Corrigé par B", en: "Corrected by B", value: 17, color: "#B692F6" },
  { name: "Règles (sans LLM)", en: "Rules (no LLM)", value: 8, color: "#12B76A" },
  { name: "Abstention", en: "Abstention", value: 4, color: "#F79009" },
];

export const sparks = {
  alerts: alertsDaily.slice(-12).map((d) => d.alerts),
  precision: [10.8, 11.2, 11.9, 11.5, 12.1, 12.0, 12.6, 12.2, 12.4, 12.9, 12.3, 12.5],
  verified: [82, 84, 83, 86, 88, 87, 89, 90, 91, 90, 92, 93],
  latency: [5.1, 4.9, 5.4, 5.0, 4.7, 4.8, 4.6, 4.9, 4.5, 4.4, 4.6, 4.3],
};

export const activity = [
  { who: "Assistant", fr: "a expliqué l'alerte T08 après correction par Mistral 7B", en: "explained alert T08 after a correction by Mistral 7B", when: 2, kind: "explain" },
  { who: "Agent", fr: "a refusé block_account sur T03 (action réservée à un humain)", en: "refused block_account on T03 (human-only action)", when: 6, kind: "refused" },
  { who: "Membre 1", fr: "a classé l'alerte T12 en fraude confirmée", en: "marked alert T12 as confirmed fraud", when: 14, kind: "decision" },
  { who: "Règles", fr: "ont transmis T10 à un analyste (question sur l'âge)", en: "escalated T10 to an analyst (question about age)", when: 21, kind: "escalate" },
  { who: "Membre 3", fr: "a ajouté une note sur T05 : pièces justificatives demandées", en: "added a note on T05: supporting documents requested", when: 38, kind: "note" },
  { who: "Monitoring", fr: "dérive détectée sur velocity_6h (PSI 0,24)", en: "drift detected on velocity_6h (PSI 0.24)", when: 60, kind: "drift" },
];

