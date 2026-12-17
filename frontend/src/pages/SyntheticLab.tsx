import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Atom, BrainCircuit, CheckCircle2, Sigma, Waves, XCircle } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { generators, realVsRealC2st } from "../demo/data";
import { Badge, C, Card, FeaturedIcon, Page, PageHead } from "../components/ui";
import { useApp } from "../state";

const ICON: Record<string, LucideIcon> = { Statistique: Sigma, GAN: Atom, VAE: BrainCircuit, Diffusion: Waves };
const GATES = [
  { k: "fid", fr: ["Fidélité", "Distributions et corrélations proches du réel"], en: ["Fidelity", "Distributions and correlations close to real data"] },
  { k: "real", fr: ["Réalisme", "Un classifieur ne distingue pas synthétique et réel (AUC ≤ 0,65)"], en: ["Realism", "A classifier cannot tell synthetic from real (AUC ≤ 0.65)"] },
  { k: "div", fr: ["Diversité", "Pas de doublons, pas d'effondrement de modes"], en: ["Diversity", "No duplicates, no mode collapse"] },
  { k: "priv", fr: ["Confidentialité", "Aucune ligne trop proche d'un vrai client (DCR)"], en: ["Privacy", "No row too close to a real customer (DCR)"] },
];

export default function SyntheticLab() {
  const [sel, setSel] = useState(generators[generators.length - 1]?.name ?? "TabDDPM");
  const { t, lang } = useApp();
  const en = lang === "en";
  const accepted = generators.filter((g) => g.verdict === "ACCEPTÉ").length;
  return (
    <Page>
      <PageHead title={t("Lab synthétique", "Synthetic lab")} description={t("Quatre générateurs produisent des fraudes synthétiques (résultats mesurés, 5 graines). Seuls les jeux qui passent les contrôles qualité peuvent appuyer H1.", "Four generators produce synthetic frauds (measured results, 5 seeds). Only sets that pass the quality gates can support H1.")}
        actions={<Badge tone="success" dot>{accepted} / {generators.length} {t("jeux acceptés", "sets accepted")}</Badge>} />

      <div className="grid g-4 mb">
        {generators.map((g) => {
          const ok = g.verdict === "ACCEPTÉ";
          return (
            <button key={g.name} className="card" onClick={() => setSel(g.name)} style={{ textAlign: "left", cursor: "pointer", padding: 24, outline: sel === g.name ? "2px solid var(--brand)" : undefined }}>
              <div className="row" style={{ justifyContent: "space-between" }}>
                <FeaturedIcon icon={ICON[g.family] ?? Sigma} tone={ok ? "brand" : "gray"} />
                <Badge tone={ok ? "success" : "error"} dot>{ok ? t("Accepté", "Accepted") : t("Rejeté", "Rejected")}</Badge>
              </div>
              <h3 style={{ marginTop: 20 }}>{g.name}</h3>
              <p className="muted t-sm">{en ? g.familyEn : g.family}{g.reason ? ` · ${en ? g.reasonEn : g.reason}` : ""}</p>
              <div className="divider" style={{ margin: "16px 0" }} />
              <dl className="kv"><dt>{t("AUC réel / synthétique", "AUC real / synthetic")}</dt><dd style={{ color: g.realism <= 0.65 ? "var(--success-700)" : "var(--error-700)" }}>{en ? g.realism.toFixed(2) : g.realism.toFixed(2).replace(".", ",")}</dd></dl>
            </button>
          );
        })}
      </div>

      <div className="grid g-2-1">
        <Card title={`${t("Distribution de name_email_similarity : réel vs", "name_email_similarity distribution: real vs")} ${sel}`} description={t("Part des fraudes par tranche de similarité nom / e-mail.", "Share of frauds by name / e-mail similarity bucket.")}>
          <div className="card-body">
            <div className="legend" style={{ marginBottom: 12 }}><span><i style={{ background: "#344054" }} />{t("Fraudes réelles", "Real frauds")}</span><span><i style={{ background: C.brand }} />{sel}</span></div>
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={generators.find((x) => x.name === sel)?.hist ?? []}>
                <CartesianGrid vertical={false} stroke={C.grid} />
                <XAxis dataKey="bin" type="category" tickLine={false} axisLine={false} stroke={C.axis} fontSize={12} />
                <YAxis tickLine={false} axisLine={false} stroke={C.axis} fontSize={12} unit=" %" />
                <Tooltip contentStyle={{ borderRadius: 8 }} />
                <Bar dataKey="real" name={t("Réel", "Real")} fill="#344054" radius={[4, 4, 0, 0]} />
                <Bar dataKey="synth" name={sel} fill={C.brand} radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card title={t("Les quatre contrôles qualité", "The four quality gates")} description={t(`Seuils calibrés sur l'écart réel ↔ réel. Même deux mois réels se distinguent (AUC ${(realVsRealC2st ?? 0).toFixed(2).replace(".", ",")}).`, `Thresholds calibrated on the real ↔ real gap. Even two real months can be told apart (AUC ${(realVsRealC2st ?? 0).toFixed(2)}).`)}>
          <div className="card-body" style={{ paddingTop: 8 }}>
            <ul className="feed">
              {GATES.map((g) => {
                const gen = generators.find((x) => x.name === sel);
                const ok = gen ? gen.gates[g.k as keyof typeof gen.gates] : false;
                return (
                  <li key={g.k}>
                    {ok ? <CheckCircle2 size={20} color="var(--success-500)" /> : <XCircle size={20} color="var(--error-500)" />}
                    <div><b>{(en ? g.en : g.fr)[0]}</b><p className="muted t-sm">{(en ? g.en : g.fr)[1]}</p></div>
                  </li>
                );
              })}
            </ul>
          </div>
        </Card>
      </div>
    </Page>
  );
}
