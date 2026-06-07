import { useState, useEffect, useCallback } from "react";
import {
  BarChart, Bar, Cell, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend, RadarChart, Radar,
  PolarGrid, PolarAngleAxis, PolarRadiusAxis, ReferenceLine
} from "recharts";

const API = import.meta.env.DEV ? "/api" : "http://127.0.0.1:5000";

const METRIC_KEYS = ["accuracy", "f1", "precision", "recall", "roc_auc"];
const METRIC_LABELS = {
  accuracy: "Accuracy", f1: "F1", precision: "Precision",
  recall: "Recall", roc_auc: "ROC-AUC"
};

const MODEL_CATEGORIES = {
  classical: ["Logistic Regression", "SVM (RBF)", "KNN (k=7)", "Naive Bayes", "Decision Tree"],
  ensemble:  ["Random Forest", "AdaBoost", "Gradient Boosting", "XGBoost", "LightGBM"],
};

const COLOR_PALETTE = [
  "#34D399", "#38BDF8", "#F472B6", "#FBBF24",
  "#A78BFA", "#22D3EE", "#FB923C", "#818CF8",
  "#E879F9", "#4ADE80"
];

const SPLIT_COLORS = { train: "#6EE7B7", val: "#60A5FA", test: "#F472B6" };

const CHART = {
  panelBg: "#1A2332",
  plotBg: "#0F172A",
  grid: "#475569",
  axis: "#CBD5E1",
  label: "#F8FAFC",
  reference: "#64748B",
};

const RISK_COLORS = {
  low: "#34D399",
  moderate: "#FBBF24",
  high: "#FB923C",
  very_high: "#F87171",
};

const panelStyle = {
  background: "#0D1117",
  border: "1px solid #1F2937",
  borderRadius: 14,
  padding: "18px 16px",
};

const tabBtn = (active) => ({
  padding: "8px 16px",
  border: "none",
  borderRadius: 8,
  cursor: "pointer",
  fontSize: 13,
  fontWeight: active ? 600 : 400,
  background: active ? "#1F2937" : "transparent",
  color: active ? "#F9FAFB" : "#6B7280",
});

function interpCurve(xs, ys, x) {
  if (!xs?.length) return null;
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  for (let i = 0; i < xs.length - 1; i++) {
    if (x >= xs[i] && x <= xs[i + 1]) {
      const t = (xs[i + 1] - xs[i]) || 1;
      return ys[i] + ((x - xs[i]) / t) * (ys[i + 1] - ys[i]);
    }
  }
  return ys[ys.length - 1];
}

function buildCurveChartData(results, split, curveKey, xKey, yKey, steps = 51) {
  const grid = Array.from({ length: steps }, (_, i) => i / (steps - 1));
  const withCurve = (results || []).filter(r => r[split]?.[curveKey]);
  return grid.map(x => {
    const pt = { x: Math.round(x * 1000) / 1000, chance: x };
    withCurve.forEach(r => {
      const c = r[split][curveKey];
      pt[r.model] = interpCurve(c[xKey], c[yKey], x);
    });
    return pt;
  });
}

function csvEscape(val) {
  const s = String(val ?? "");
  if (s.includes(",") || s.includes('"') || s.includes("\n")) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

function buildMetricsCsv(results, splitInfo, train, val, test) {
  const lines = [
    "# Diabetes Prediction — Metrics Export",
    `# Generated: ${new Date().toISOString()}`,
    `# Split ratios: train=${train}% val=${val}% test=${test}%`,
    `# Total rows: ${splitInfo?.total_n ?? ""}`,
    "",
    ["Model", "Split", "Accuracy", "F1", "Precision", "Recall", "ROC-AUC", "Avg Precision", "N", "Positive Rate %"].join(","),
  ];
  for (const split of ["train", "validation", "test"]) {
    for (const r of results) {
      const s = r[split] || {};
      lines.push([
        csvEscape(r.model),
        split,
        s.accuracy ?? "",
        s.f1 ?? "",
        s.precision ?? "",
        s.recall ?? "",
        s.roc_auc ?? "",
        s.average_precision ?? "",
        s.n_samples ?? "",
        s.positive_rate ?? "",
      ].join(","));
    }
  }
  return lines.join("\n");
}

function downloadBlob(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// ─── Live prediction panel ───────────────────────────────────────────────────
function PredictPanel({ bestModelFromTrain }) {
  const [fields, setFields] = useState([]);
  const [form, setForm] = useState({});
  const [modelInfo, setModelInfo] = useState(null);
  const [predicting, setPredicting] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const loadMeta = useCallback(() => {
    Promise.all([
      fetch(`${API}/predict/fields`).then(r => r.json()),
      fetch(`${API}/predict/model`).then(r => r.ok ? r.json() : { ready: false }),
    ])
      .then(([fieldData, modelData]) => {
        setFields(fieldData.fields || []);
        const defaults = {};
        (fieldData.fields || []).forEach(f => { defaults[f.key] = f.default; });
        setForm(defaults);
        setModelInfo(modelData.ready ? modelData : null);
      })
      .catch(() => setError("Cannot reach backend. Run: python app.py"));
  }, []);

  useEffect(() => { loadMeta(); }, [loadMeta, bestModelFromTrain]);

  const setField = (key, value) => {
    setForm(prev => ({ ...prev, [key]: value }));
    setError("");
  };

  const handlePredict = async () => {
    setPredicting(true);
    setResult(null);
    setError("");
    try {
      const payload = { ...form };
      fields.forEach(f => {
        if (f.type === "number" && payload[f.key] !== "" && payload[f.key] != null) {
          payload[f.key] = Number(payload[f.key]);
        }
      });
      const res = await fetch(`${API}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (data.error) { setError(data.error); setPredicting(false); return; }
      setResult(data);
      loadMeta();
    } catch {
      setError("Prediction failed. Is the API running?");
    }
    setPredicting(false);
  };

  const grouped = fields.reduce((acc, f) => {
    const g = f.group || "other";
    if (!acc[g]) acc[g] = [];
    acc[g].push(f);
    return acc;
  }, {});

  const groupLabels = { vitals: "Core vitals", history: "Medical history" };
  const riskColor = result ? RISK_COLORS[result.risk_level] || "#60A5FA" : "#374151";

  const inputStyle = {
    width: "100%", boxSizing: "border-box",
    background: "#111827", border: "1px solid #374151", borderRadius: 8,
    padding: "9px 10px", color: "#F9FAFB", fontSize: 13,
  };

  return (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 340px", gap: 20, alignItems: "start" }}>
      <div style={panelStyle}>
        <div style={{ fontSize: 11, color: "#6B7280", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 16 }}>
          Patient features
        </div>

        {Object.entries(grouped).map(([group, groupFields]) => (
          <div key={group} style={{ marginBottom: 20 }}>
            <div style={{ fontSize: 10, color: "#4B5563", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: 10 }}>
              {groupLabels[group] || group}
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(180px, 1fr))", gap: 12 }}>
              {groupFields.map(f => (
                <div key={f.key}>
                  <label style={{ display: "block", fontSize: 11, color: "#9CA3AF", marginBottom: 5 }}>
                    {f.label}{f.unit ? ` (${f.unit})` : ""}{f.required ? " *" : ""}
                  </label>
                  {f.type === "select" ? (
                    <select value={form[f.key] ?? f.default} onChange={e => setField(f.key, f.type === "select" && typeof f.default === "number" ? Number(e.target.value) : e.target.value)}
                      style={{ ...inputStyle, cursor: "pointer" }}>
                      {f.options.map(opt => (
                        <option key={opt.value} value={opt.value}>{opt.label}</option>
                      ))}
                    </select>
                  ) : (
                    <input type="number" min={f.min} max={f.max} step={f.step}
                      value={form[f.key] ?? ""} onChange={e => setField(f.key, e.target.value)}
                      style={inputStyle} />
                  )}
                </div>
              ))}
            </div>
          </div>
        ))}

        {error && (
          <div style={{ marginBottom: 12, fontSize: 12, color: "#F87171", background: "#1c0a0a", borderRadius: 8, padding: "8px 12px" }}>
            {error}
          </div>
        )}

        <button onClick={handlePredict} disabled={predicting || fields.length === 0}
          style={{
            padding: "12px 24px", border: "none", borderRadius: 10, cursor: predicting ? "not-allowed" : "pointer",
            background: predicting ? "#1F2937" : "linear-gradient(135deg, #059669, #0284c7)",
            color: "#fff", fontWeight: 700, fontSize: 14,
          }}>
          {predicting ? "Predicting…" : "Get diabetes risk score"}
        </button>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
        <div style={panelStyle}>
          <div style={{ fontSize: 11, color: "#6B7280", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 12 }}>
            Active model
          </div>
          {modelInfo ? (
            <>
              <div style={{ fontSize: 16, fontWeight: 700, color: "#E5E7EB", marginBottom: 4 }}>{modelInfo.model}</div>
              <div style={{ fontSize: 12, color: "#6B7280", marginBottom: 8 }}>
                {modelInfo.source === "trained" ? "Best from your last training run" : "Default (train models to update)"}
              </div>
              {modelInfo.test_roc_auc != null && (
                <div style={{ fontSize: 12, color: "#9CA3AF" }}>
                  Test ROC-AUC: <span style={{ color: "#6EE7B7", fontFamily: "monospace" }}>{modelInfo.test_roc_auc}%</span>
                </div>
              )}
            </>
          ) : (
            <div style={{ fontSize: 13, color: "#6B7280" }}>Loading model info…</div>
          )}
        </div>

        <div style={{ ...panelStyle, minHeight: 280 }}>
          <div style={{ fontSize: 11, color: "#6B7280", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 16 }}>
            Risk assessment
          </div>

          {!result && !predicting && (
            <div style={{ textAlign: "center", color: "#374151", padding: "40px 12px" }}>
              <div style={{ fontSize: 40, marginBottom: 12 }}>🩺</div>
              <div style={{ fontSize: 13, color: "#6B7280" }}>Enter patient data and run prediction</div>
            </div>
          )}

          {predicting && (
            <div style={{ textAlign: "center", padding: "48px 12px", color: "#6B7280" }}>Calculating…</div>
          )}

          {result && (
            <>
              <div style={{ textAlign: "center", marginBottom: 20 }}>
                <div style={{ fontSize: 48, fontWeight: 800, color: riskColor, fontFamily: "monospace", lineHeight: 1 }}>
                  {result.risk_score}%
                </div>
                <div style={{ fontSize: 12, color: "#9CA3AF", marginTop: 6 }}>diabetes risk probability</div>
              </div>

              <div style={{ height: 10, background: "#111827", borderRadius: 6, overflow: "hidden", marginBottom: 16 }}>
                <div style={{
                  width: `${Math.min(result.risk_score, 100)}%`, height: "100%",
                  background: `linear-gradient(90deg, ${riskColor}, ${riskColor}cc)`,
                  borderRadius: 6, transition: "width 0.4s ease",
                }} />
              </div>

              <div style={{
                textAlign: "center", padding: "12px", borderRadius: 10, marginBottom: 12,
                background: `${riskColor}18`, border: `1px solid ${riskColor}55`,
              }}>
                <div style={{ fontSize: 15, fontWeight: 700, color: riskColor }}>{result.risk_level_label}</div>
                <div style={{ fontSize: 13, color: "#D1D5DB", marginTop: 4 }}>{result.prediction_label}</div>
              </div>

              <div style={{ fontSize: 11, color: "#6B7280", lineHeight: 1.6 }}>
                Scores below 25% are low risk, 25–50% moderate, 50–75% high, and above 75% very high.
                This is a research tool — not a clinical diagnosis.
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

// ─── Confusion Matrix mini-component ────────────────────────────────────────
function ConfMatrix({ cm, label }) {
  if (!cm) return null;
  const [[tn, fp], [fn, tp]] = cm;
  const total = tn + fp + fn + tp;
  const cell = (v, bg, fg) => (
    <div style={{
      width: 54, height: 44, background: bg, borderRadius: 6,
      display: "flex", flexDirection: "column", alignItems: "center",
      justifyContent: "center", gap: 1
    }}>
      <span style={{ fontSize: 15, fontWeight: 700, color: fg }}>{v}</span>
      <span style={{ fontSize: 9, color: fg, opacity: 0.7 }}>
        {((v / total) * 100).toFixed(0)}%
      </span>
    </div>
  );
  return (
    <div style={{ marginTop: 10 }}>
      <div style={{ fontSize: 10, color: "#9CA3AF", marginBottom: 4, textTransform: "uppercase", letterSpacing: "0.06em" }}>
        {label} — confusion matrix
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "auto 1fr 1fr", gap: 4, alignItems: "center" }}>
        <div />
        <div style={{ fontSize: 9, color: "#9CA3AF", textAlign: "center" }}>Pred 0</div>
        <div style={{ fontSize: 9, color: "#9CA3AF", textAlign: "center" }}>Pred 1</div>
        <div style={{ fontSize: 9, color: "#9CA3AF", writingMode: "vertical-rl", transform: "rotate(180deg)", textAlign: "center" }}>Act 0</div>
        {cell(tn, "#1e3a2e", "#6EE7B7")}
        {cell(fp, "#3a1e2e", "#F472B6")}
        <div style={{ fontSize: 9, color: "#9CA3AF", writingMode: "vertical-rl", transform: "rotate(180deg)", textAlign: "center" }}>Act 1</div>
        {cell(fn, "#2e2a1e", "#FBBF24")}
        {cell(tp, "#1e2e3a", "#60A5FA")}
      </div>
    </div>
  );
}

// ─── Split bar visualiser ────────────────────────────────────────────────────
function SplitBar({ train, val, test }) {
  return (
    <div style={{ display: "flex", height: 10, borderRadius: 6, overflow: "hidden", gap: 1 }}>
      <div style={{ flex: train, background: SPLIT_COLORS.train, transition: "flex 0.3s" }} />
      <div style={{ flex: val,   background: SPLIT_COLORS.val,   transition: "flex 0.3s" }} />
      <div style={{ flex: test,  background: SPLIT_COLORS.test,  transition: "flex 0.3s" }} />
    </div>
  );
}

// ─── Slider ─────────────────────────────────────────────────────────────────
function SplitSlider({ label, value, color, onChange, min = 5, max = 85 }) {
  return (
    <div style={{ marginBottom: 16 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
        <span style={{ fontSize: 12, color: "#9CA3AF", textTransform: "uppercase", letterSpacing: "0.06em" }}>
          {label}
        </span>
        <span style={{ fontSize: 14, fontWeight: 700, color, fontFamily: "monospace" }}>
          {value}%
        </span>
      </div>
      <input
        type="range" min={min} max={max} step={1} value={value}
        onChange={e => onChange(Number(e.target.value))}
        style={{ width: "100%", accentColor: color, cursor: "pointer" }}
      />
    </div>
  );
}

// ─── Metric pill ─────────────────────────────────────────────────────────────
function Pill({ label, value, color }) {
  return (
    <div style={{
      background: "#111827", border: `1px solid ${color}30`,
      borderRadius: 8, padding: "8px 10px", textAlign: "center"
    }}>
      <div style={{ fontSize: 10, color: "#6B7280", marginBottom: 2 }}>{label}</div>
      <div style={{ fontSize: 15, fontWeight: 700, color, fontFamily: "monospace" }}>
        {value != null ? `${value}%` : "—"}
      </div>
    </div>
  );
}

// ─── Main App ────────────────────────────────────────────────────────────────
export default function App() {
  const [availableModels, setAvailableModels]   = useState([]);
  const [selectedModels, setSelectedModels]     = useState([]);
  const [train, setTrain]                       = useState(70);
  const [val,   setVal]                         = useState(15);
  const [test,  setTest]                        = useState(15);
  const [splitError, setSplitError]             = useState("");
  const [loading, setLoading]                   = useState(false);
  const [results, setResults]                   = useState(null);
  const [splitInfo, setSplitInfo]               = useState(null);
  const [activeModel, setActiveModel]           = useState(null);
  const [activeMetric, setActiveMetric]         = useState("roc_auc");
  const [activeSplit, setActiveSplit]           = useState("test");
  const [viewMode, setViewMode]                 = useState("bar"); // bar | radar | table
  const [page, setPage]                         = useState("train");
  const [bestModel, setBestModel]               = useState(null);
  const [exporting, setExporting]               = useState(null);

  // Fetch available models on mount
  useEffect(() => {
    fetch(`${API}/available-models`)
      .then(r => r.json())
      .then(d => {
        setAvailableModels(d.models);
        setSelectedModels(d.models.filter(m =>
          ["Logistic Regression", "Random Forest", "Decision Tree", "Naive Bayes"].includes(m)
        ));
      })
      .catch(() => {
        // Fallback if server not running yet
        const fallback = [...MODEL_CATEGORIES.classical, ...MODEL_CATEGORIES.ensemble];
        setAvailableModels(fallback);
        setSelectedModels(["Logistic Regression", "Random Forest", "Decision Tree", "Naive Bayes"]);
      });
  }, []);

  // Enforce sum = 100 when train changes
  const handleTrain = useCallback(v => {
    const remaining = 100 - v;
    const newVal  = Math.max(5, Math.round(remaining / 2));
    const newTest = remaining - newVal;
    if (newTest < 5) return;
    setTrain(v); setVal(newVal); setTest(newTest);
    setSplitError("");
  }, []);

  const handleVal = useCallback(v => {
    const newTest = 100 - train - v;
    if (newTest < 5 || v < 5) { setSplitError("Each split needs at least 5%"); return; }
    setVal(v); setTest(newTest); setSplitError("");
  }, [train]);

  const handleTest = useCallback(v => {
    const newVal = 100 - train - v;
    if (newVal < 5 || v < 5) { setSplitError("Each split needs at least 5%"); return; }
    setTest(v); setVal(newVal); setSplitError("");
  }, [train]);

  const toggleModel = name => {
    setSelectedModels(prev =>
      prev.includes(name) ? prev.filter(m => m !== name) : [...prev, name]
    );
  };

  const handleTrain_ = async () => {
    if (selectedModels.length === 0) return;
    setLoading(true); setResults(null);
    try {
      const res = await fetch(`${API}/train`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          train_pct: train, val_pct: val, test_pct: test,
          models: selectedModels
        })
      });
      const data = await res.json();
      if (data.error) { setSplitError(data.error); setLoading(false); return; }
      setResults(data.results);
      setSplitInfo(data.split_info);
      setActiveModel(data.results[0]?.model);
      if (data.best_model) setBestModel(data.best_model);
    } catch {
      setSplitError("Cannot reach backend. Run: python app.py");
    }
    setLoading(false);
  };

  const handleExportCsv = () => {
    if (!results?.length) return;
    const csv = buildMetricsCsv(results, splitInfo, train, val, test);
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
    downloadBlob(csv, `diabetes_metrics_${stamp}.csv`, "text/csv;charset=utf-8");
  };

  const handleExportPdf = async () => {
    if (!results?.length) return;
    setExporting("pdf");
    setSplitError("");
    try {
      const res = await fetch(`${API}/export/pdf`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          results,
          split_info: splitInfo,
          split: activeSplit,
          train_pct: train,
          val_pct: val,
          test_pct: test,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        setSplitError(err.error || "PDF export failed");
        setExporting(null);
        return;
      }
      const blob = await res.blob();
      const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
      downloadBlob(blob, `diabetes_report_${activeSplit}_${stamp}.pdf`, "application/pdf");
    } catch {
      setSplitError("PDF export failed. Restart the API: python app.py");
    }
    setExporting(null);
  };

  // Chart data for bar/radar
  const chartData = results?.map((r, i) => {
    const s = r[activeSplit] || {};
    return {
      name: r.model.replace("Logistic Regression", "Log. Reg.")
                   .replace("Gradient Boosting", "Grad. Boost.")
                   .replace("Decision Tree", "Dec. Tree"),
      fullName: r.model,
      accuracy:  s.accuracy,
      f1:        s.f1,
      precision: s.precision,
      recall:    s.recall,
      roc_auc:   s.roc_auc,
      color:     COLOR_PALETTE[i % COLOR_PALETTE.length],
    };
  }) || [];

  const activeResult = results?.find(r => r.model === activeModel);

  const rocChartData = buildCurveChartData(results, activeSplit, "roc_curve", "fpr", "tpr");
  const prChartData = buildCurveChartData(results, activeSplit, "pr_curve", "recall", "precision");
  const splitPositiveRate = results?.[0]?.[activeSplit]?.positive_rate;
  const modelsWithCurves = (results || []).filter(r => r[activeSplit]?.roc_curve);

  const curveLegend = (metricKey, suffix) => (value) => {
    const r = results?.find(m => m.model === value);
    const v = r?.[activeSplit]?.[metricKey];
    return v != null ? `${value} (${v}% ${suffix})` : value;
  };

  const curveTooltip = (v, name) => {
    if (name === "chance" || name === "baseline") return [v != null ? v.toFixed(3) : "—", name];
    return [v != null ? v.toFixed(3) : "—", name];
  };

  return (
    <div style={{
      background: "#030712", minHeight: "100vh", color: "#F9FAFB",
      fontFamily: "'DM Sans', 'Segoe UI', sans-serif", padding: "24px 28px",
    }}>
      {/* Header */}
      <div style={{ marginBottom: 24 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 4 }}>
          <div style={{
            width: 8, height: 8, borderRadius: "50%",
            background: "#6EE7B7", boxShadow: "0 0 8px #6EE7B7"
          }} />
          <span style={{ fontSize: 11, color: "#6B7280", letterSpacing: "0.1em", textTransform: "uppercase" }}>
            ML Experiment Lab
          </span>
        </div>
        <h1 style={{ fontSize: 22, fontWeight: 700, margin: 0, letterSpacing: "-0.02em" }}>
          Diabetes Prediction — Training Dashboard
        </h1>
        <p style={{ fontSize: 13, color: "#6B7280", marginTop: 4 }}>
          Pima + iammustafatz merged dataset · {splitInfo ? `${splitInfo.total_n.toLocaleString()} rows` : "100,768 rows"}
        </p>
        <div style={{ display: "flex", gap: 8, marginTop: 16 }}>
          <button style={tabBtn(page === "train")} onClick={() => setPage("train")}>
            Train models
          </button>
          <button style={tabBtn(page === "predict")} onClick={() => setPage("predict")}>
            Live prediction
          </button>
        </div>
      </div>

      {page === "predict" ? (
        <PredictPanel bestModelFromTrain={bestModel} />
      ) : (
      <div style={{ display: "grid", gridTemplateColumns: "300px 1fr", gap: 20 }}>

        {/* ── LEFT PANEL ── */}
        <div>

          {/* Split configurator */}
          <div style={{
            background: "#0D1117", border: "1px solid #1F2937",
            borderRadius: 14, padding: "18px 16px", marginBottom: 16
          }}>
            <div style={{ fontSize: 11, color: "#6B7280", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 16 }}>
              Dataset splits
            </div>

            <SplitBar train={train} val={val} test={test} />

            <div style={{ display: "flex", justifyContent: "space-between", marginTop: 6, marginBottom: 18 }}>
              {[["Train", train, SPLIT_COLORS.train], ["Val", val, SPLIT_COLORS.val], ["Test", test, SPLIT_COLORS.test]].map(([l, v, c]) => (
                <div key={l} style={{ textAlign: "center" }}>
                  <div style={{ fontSize: 9, color: c, textTransform: "uppercase", letterSpacing: "0.06em" }}>{l}</div>
                  <div style={{ fontSize: 13, fontWeight: 700, color: c, fontFamily: "monospace" }}>{v}%</div>
                </div>
              ))}
            </div>

            <SplitSlider label="Train" value={train} color={SPLIT_COLORS.train} onChange={handleTrain} />
            <SplitSlider label="Validation" value={val} color={SPLIT_COLORS.val} onChange={handleVal} />
            <SplitSlider label="Test" value={test} color={SPLIT_COLORS.test} onChange={handleTest} />

            {splitInfo && (
              <div style={{
                background: "#111827", borderRadius: 8, padding: "10px 12px",
                fontSize: 11, color: "#6B7280", lineHeight: 1.8
              }}>
                <span style={{ color: SPLIT_COLORS.train }}>▪ Train:</span> {splitInfo.train_n.toLocaleString()} rows &nbsp;
                <span style={{ color: SPLIT_COLORS.val }}>▪ Val:</span> {splitInfo.val_n.toLocaleString()} rows &nbsp;
                <span style={{ color: SPLIT_COLORS.test }}>▪ Test:</span> {splitInfo.test_n.toLocaleString()} rows
              </div>
            )}

            {splitError && (
              <div style={{ marginTop: 8, fontSize: 11, color: "#F87171", background: "#1c0a0a", borderRadius: 6, padding: "6px 10px" }}>
                ⚠ {splitError}
              </div>
            )}
          </div>

          {/* Model selection */}
          <div style={{
            background: "#0D1117", border: "1px solid #1F2937",
            borderRadius: 14, padding: "18px 16px", marginBottom: 16
          }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
              <div style={{ fontSize: 11, color: "#6B7280", textTransform: "uppercase", letterSpacing: "0.08em" }}>
                Models
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <button onClick={() => setSelectedModels([...availableModels])}
                  style={{ fontSize: 10, color: "#6EE7B7", background: "none", border: "none", cursor: "pointer", padding: 0 }}>
                  All
                </button>
                <button onClick={() => setSelectedModels([])}
                  style={{ fontSize: 10, color: "#6B7280", background: "none", border: "none", cursor: "pointer", padding: 0 }}>
                  None
                </button>
              </div>
            </div>

            {Object.entries(MODEL_CATEGORIES).map(([cat, names]) => (
              <div key={cat} style={{ marginBottom: 12 }}>
                <div style={{ fontSize: 9, color: "#4B5563", textTransform: "uppercase", letterSpacing: "0.1em", marginBottom: 6 }}>
                  {cat}
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  {names.filter(n => availableModels.includes(n)).map((name, i) => {
                    const sel = selectedModels.includes(name);
                    const color = COLOR_PALETTE[availableModels.indexOf(name) % COLOR_PALETTE.length];
                    return (
                      <div key={name} onClick={() => toggleModel(name)}
                        style={{
                          display: "flex", alignItems: "center", gap: 10,
                          padding: "8px 10px", borderRadius: 8, cursor: "pointer",
                          background: sel ? `${color}15` : "transparent",
                          border: `1px solid ${sel ? color + "50" : "#1F2937"}`,
                          transition: "all 0.15s"
                        }}>
                        <div style={{
                          width: 12, height: 12, borderRadius: 3,
                          background: sel ? color : "transparent",
                          border: `1.5px solid ${sel ? color : "#374151"}`,
                          flexShrink: 0, transition: "all 0.15s"
                        }} />
                        <span style={{ fontSize: 12, color: sel ? "#F9FAFB" : "#6B7280" }}>{name}</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>

          {/* Train button */}
          <button
            onClick={handleTrain_}
            disabled={loading || selectedModels.length === 0}
            style={{
              width: "100%", padding: "14px 0",
              background: loading ? "#1F2937" : "linear-gradient(135deg, #059669, #0284c7)",
              border: "none", borderRadius: 12, cursor: loading ? "not-allowed" : "pointer",
              color: "#fff", fontWeight: 700, fontSize: 14,
              letterSpacing: "0.02em", transition: "all 0.2s",
              boxShadow: loading ? "none" : "0 0 20px #05966950"
            }}>
            {loading ? "Training…" : `▶ Train ${selectedModels.length} model${selectedModels.length !== 1 ? "s" : ""}`}
          </button>
        </div>

        {/* ── RIGHT PANEL ── */}
        <div>
          {!results && !loading && (
            <div style={{
              height: "100%", display: "flex", flexDirection: "column",
              alignItems: "center", justifyContent: "center",
              border: "1px dashed #1F2937", borderRadius: 16, color: "#374151",
              gap: 12, minHeight: 400
            }}>
              <div style={{ fontSize: 48 }}>⚗️</div>
              <div style={{ fontSize: 14, color: "#6B7280" }}>Configure splits & select models, then hit Train</div>
              <div style={{ fontSize: 11, color: "#374151", fontFamily: "monospace",
                            background: "#0D1117", padding: "6px 14px", borderRadius: 6 }}>
                python app.py
              </div>
            </div>
          )}

          {loading && (
            <div style={{
              height: "100%", display: "flex", flexDirection: "column",
              alignItems: "center", justifyContent: "center", minHeight: 400, gap: 16
            }}>
              <div style={{
                width: 48, height: 48, borderRadius: "50%",
                border: "3px solid #1F2937", borderTopColor: "#6EE7B7",
                animation: "spin 0.8s linear infinite"
              }} />
              <div style={{ color: "#6B7280", fontSize: 13 }}>Training {selectedModels.length} models…</div>
              <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
            </div>
          )}

          {results && (
            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>

              {/* Controls row */}
              <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
                {/* Split toggle */}
                <div style={{
                  display: "flex", background: "#0D1117",
                  border: "1px solid #1F2937", borderRadius: 8, overflow: "hidden"
                }}>
                  {["train", "validation", "test"].map(s => (
                    <button key={s} onClick={() => setActiveSplit(s)}
                      style={{
                        padding: "7px 14px", border: "none", cursor: "pointer", fontSize: 12,
                        background: activeSplit === s ? "#1F2937" : "transparent",
                        color: activeSplit === s ? "#F9FAFB" : "#6B7280",
                        fontWeight: activeSplit === s ? 600 : 400
                      }}>
                      {s === "train" ? "Train" : s.charAt(0).toUpperCase() + s.slice(1)} split
                    </button>
                  ))}
                </div>

                {/* Metric toggle */}
                <div style={{
                  display: "flex", background: "#0D1117",
                  border: "1px solid #1F2937", borderRadius: 8, overflow: "hidden"
                }}>
                  {METRIC_KEYS.map(m => (
                    <button key={m} onClick={() => setActiveMetric(m)}
                      style={{
                        padding: "7px 10px", border: "none", cursor: "pointer", fontSize: 11,
                        background: activeMetric === m ? "#1F2937" : "transparent",
                        color: activeMetric === m ? "#6EE7B7" : "#6B7280",
                        fontWeight: activeMetric === m ? 600 : 400
                      }}>
                      {METRIC_LABELS[m]}
                    </button>
                  ))}
                </div>

                {/* View toggle */}
                <div style={{
                  display: "flex", background: "#0D1117",
                  border: "1px solid #1F2937", borderRadius: 8, overflow: "hidden", marginLeft: "auto"
                }}>
                  {[["bar", "▦ Bar"], ["radar", "◎ Radar"], ["roc", "↗ ROC"], ["pr", "↗ PR"], ["table", "≡ Table"]].map(([v, l]) => (
                    <button key={v} onClick={() => setViewMode(v)}
                      style={{
                        padding: "7px 10px", border: "none", cursor: "pointer", fontSize: 11,
                        background: viewMode === v ? "#1F2937" : "transparent",
                        color: viewMode === v ? "#F9FAFB" : "#6B7280",
                      }}>
                      {l}
                    </button>
                  ))}
                </div>

                {/* Export */}
                <div style={{ display: "flex", gap: 6 }}>
                  <button onClick={handleExportCsv} disabled={!!exporting}
                    style={{
                      padding: "7px 12px", border: "1px solid #374151", borderRadius: 8,
                      background: "#111827", color: "#6EE7B7", fontSize: 11, cursor: "pointer",
                    }}>
                    ↓ CSV
                  </button>
                  <button onClick={handleExportPdf} disabled={exporting === "pdf"}
                    style={{
                      padding: "7px 12px", border: "1px solid #374151", borderRadius: 8,
                      background: exporting === "pdf" ? "#1F2937" : "#111827",
                      color: "#60A5FA", fontSize: 11,
                      cursor: exporting === "pdf" ? "wait" : "pointer",
                    }}>
                    {exporting === "pdf" ? "Building PDF…" : "↓ PDF report"}
                  </button>
                </div>
              </div>

              {/* Chart area */}
              <div style={{
                background: CHART.panelBg, border: "1px solid #334155",
                borderRadius: 14, padding: "20px 16px"
              }}>
                {viewMode === "bar" && (
                  <>
                    <div style={{ fontSize: 11, color: "#94A3B8", marginBottom: 12, textTransform: "uppercase", letterSpacing: "0.06em" }}>
                      {METRIC_LABELS[activeMetric]} — {activeSplit} split
                    </div>
                    <div style={{ background: CHART.plotBg, borderRadius: 10, padding: "12px 8px 4px" }}>
                      <ResponsiveContainer width="100%" height={260}>
                        <BarChart data={chartData} margin={{ top: 20, right: 12, bottom: 28, left: 4 }}>
                          <CartesianGrid stroke={CHART.grid} strokeDasharray="3 3" vertical={false} />
                          <XAxis dataKey="name" tick={{ fill: CHART.axis, fontSize: 11 }}
                                 angle={-25} textAnchor="end" interval={0} axisLine={{ stroke: CHART.grid }} />
                          <YAxis domain={[0, 100]} tick={{ fill: CHART.axis, fontSize: 10 }}
                                 tickFormatter={v => `${v}%`} axisLine={{ stroke: CHART.grid }} />
                          <ReferenceLine y={50} stroke={CHART.reference} strokeDasharray="4 4"
                            label={{ value: "50%", fill: CHART.reference, fontSize: 10, position: "right" }} />
                          <Tooltip
                            contentStyle={{ background: "#1E293B", border: "1px solid #475569", borderRadius: 8, fontSize: 12, color: CHART.label }}
                            formatter={(v, n, p) => [`${v}%`, p.payload.fullName]}
                            labelFormatter={() => ""}
                            cursor={{ fill: "rgba(148, 163, 184, 0.12)" }}
                          />
                          <Bar dataKey={activeMetric} radius={[6, 6, 0, 0]} maxBarSize={48}
                            label={{ position: "top", fill: CHART.label, fontSize: 11, fontWeight: 600,
                                     formatter: v => v != null ? `${v}%` : "" }}>
                            {chartData.map((d, i) => (
                              <Cell key={i} fill={d.color} stroke={d.color} strokeWidth={0} />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </>
                )}

                {viewMode === "radar" && (
                  <>
                    <div style={{ fontSize: 11, color: "#94A3B8", marginBottom: 12, textTransform: "uppercase", letterSpacing: "0.06em" }}>
                      All metrics — {activeSplit} split
                    </div>
                    <div style={{ background: CHART.plotBg, borderRadius: 10, padding: "8px" }}>
                      <ResponsiveContainer width="100%" height={300}>
                        <RadarChart data={METRIC_KEYS.map(k => ({
                          metric: METRIC_LABELS[k],
                          ...Object.fromEntries(results.map(r => [r.model, r[activeSplit]?.[k] || 0]))
                        }))}>
                          <PolarGrid stroke={CHART.grid} />
                          <PolarAngleAxis dataKey="metric" tick={{ fill: CHART.axis, fontSize: 11 }} />
                          <PolarRadiusAxis domain={[0, 100]} tick={{ fill: CHART.axis, fontSize: 9 }} />
                          {results.map((r, i) => {
                            const c = COLOR_PALETTE[i % COLOR_PALETTE.length];
                            return (
                              <Radar key={r.model} name={r.model} dataKey={r.model}
                                stroke={c} fill={c} fillOpacity={0.25} strokeWidth={2.5} />
                            );
                          })}
                          <Legend formatter={(v) => v} wrapperStyle={{ fontSize: 11, color: CHART.axis }} />
                          <Tooltip contentStyle={{ background: "#1E293B", border: "1px solid #475569", borderRadius: 8, fontSize: 11, color: CHART.label }}
                            formatter={v => [`${v}%`]} />
                        </RadarChart>
                      </ResponsiveContainer>
                    </div>
                  </>
                )}

                {viewMode === "roc" && (
                  <>
                    <div style={{ fontSize: 11, color: "#94A3B8", marginBottom: 12, textTransform: "uppercase", letterSpacing: "0.06em" }}>
                      ROC curves — {activeSplit} split (AUC in legend)
                    </div>
                    <div style={{ background: CHART.plotBg, borderRadius: 10, padding: "12px 8px 4px" }}>
                      <ResponsiveContainer width="100%" height={320}>
                        <LineChart data={rocChartData} margin={{ top: 8, right: 24, bottom: 20, left: 4 }}>
                          <CartesianGrid stroke={CHART.grid} strokeDasharray="3 3" />
                          <XAxis dataKey="x" type="number" domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]}
                            tick={{ fill: CHART.axis, fontSize: 10 }} axisLine={{ stroke: CHART.grid }}
                            label={{ value: "False positive rate", position: "insideBottom", offset: -8, fill: CHART.axis, fontSize: 11 }} />
                          <YAxis type="number" domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]}
                            tick={{ fill: CHART.axis, fontSize: 10 }} axisLine={{ stroke: CHART.grid }}
                            label={{ value: "True positive rate", angle: -90, position: "insideLeft", fill: CHART.axis, fontSize: 11 }} />
                          <Tooltip
                            contentStyle={{ background: "#1E293B", border: "1px solid #475569", borderRadius: 8, fontSize: 11, color: CHART.label }}
                            formatter={curveTooltip}
                            labelFormatter={v => `FPR ${Number(v).toFixed(2)}`}
                          />
                          <Legend formatter={curveLegend("roc_auc", "AUC")} wrapperStyle={{ fontSize: 10, color: CHART.axis, paddingTop: 8 }} />
                          <Line type="monotone" dataKey="chance" name="Random (AUC 50%)"
                            stroke={CHART.reference} strokeDasharray="6 4" dot={false} strokeWidth={1.5} />
                          {modelsWithCurves.map((r, i) => (
                            <Line key={r.model} type="monotone" dataKey={r.model} name={r.model}
                              stroke={COLOR_PALETTE[i % COLOR_PALETTE.length]} dot={false} strokeWidth={2.5} />
                          ))}
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </>
                )}

                {viewMode === "pr" && (
                  <>
                    <div style={{ fontSize: 11, color: "#94A3B8", marginBottom: 12, textTransform: "uppercase", letterSpacing: "0.06em" }}>
                      Precision–recall curves — {activeSplit} split (AP in legend)
                    </div>
                    <div style={{ background: CHART.plotBg, borderRadius: 10, padding: "12px 8px 4px" }}>
                      <ResponsiveContainer width="100%" height={320}>
                        <LineChart data={prChartData} margin={{ top: 8, right: 24, bottom: 20, left: 4 }}>
                          <CartesianGrid stroke={CHART.grid} strokeDasharray="3 3" />
                          <XAxis dataKey="x" type="number" domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]}
                            tick={{ fill: CHART.axis, fontSize: 10 }} axisLine={{ stroke: CHART.grid }}
                            label={{ value: "Recall", position: "insideBottom", offset: -8, fill: CHART.axis, fontSize: 11 }} />
                          <YAxis type="number" domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]}
                            tick={{ fill: CHART.axis, fontSize: 10 }} axisLine={{ stroke: CHART.grid }}
                            label={{ value: "Precision", angle: -90, position: "insideLeft", fill: CHART.axis, fontSize: 11 }} />
                          {splitPositiveRate != null && (
                            <ReferenceLine y={splitPositiveRate / 100} stroke={CHART.reference} strokeDasharray="6 4"
                              label={{ value: `Baseline ${splitPositiveRate}%`, fill: CHART.reference, fontSize: 10, position: "right" }} />
                          )}
                          <Tooltip
                            contentStyle={{ background: "#1E293B", border: "1px solid #475569", borderRadius: 8, fontSize: 11, color: CHART.label }}
                            formatter={curveTooltip}
                            labelFormatter={v => `Recall ${Number(v).toFixed(2)}`}
                          />
                          <Legend formatter={curveLegend("average_precision", "AP")} wrapperStyle={{ fontSize: 10, color: CHART.axis, paddingTop: 8 }} />
                          {modelsWithCurves.map((r, i) => (
                            <Line key={r.model} type="monotone" dataKey={r.model} name={r.model}
                              stroke={COLOR_PALETTE[i % COLOR_PALETTE.length]} dot={false} strokeWidth={2.5} />
                          ))}
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </>
                )}

                {viewMode === "table" && (
                  <div style={{ overflowX: "auto" }}>
                    <div style={{ fontSize: 11, color: "#6B7280", marginBottom: 12, textTransform: "uppercase", letterSpacing: "0.06em" }}>
                      Full metrics table — {activeSplit} split
                    </div>
                    <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
                      <thead>
                        <tr>
                          <th style={{ textAlign: "left", padding: "6px 10px", color: "#6B7280", fontWeight: 500, fontSize: 11 }}>Model</th>
                          {METRIC_KEYS.map(k => (
                            <th key={k} style={{ textAlign: "center", padding: "6px 8px", color: "#6B7280", fontWeight: 500, fontSize: 11 }}>
                              {METRIC_LABELS[k]}
                            </th>
                          ))}
                          <th style={{ textAlign: "center", padding: "6px 8px", color: "#6B7280", fontWeight: 500, fontSize: 11 }}>N</th>
                        </tr>
                      </thead>
                      <tbody>
                        {results.sort((a, b) => (b[activeSplit]?.roc_auc || 0) - (a[activeSplit]?.roc_auc || 0))
                          .map((r, i) => {
                            const s = r[activeSplit] || {};
                            const color = COLOR_PALETTE[availableModels.indexOf(r.model) % COLOR_PALETTE.length];
                            return (
                              <tr key={r.model}
                                style={{ borderTop: "1px solid #1F2937", cursor: "pointer",
                                         background: activeModel === r.model ? "#111827" : "transparent" }}
                                onClick={() => setActiveModel(r.model)}>
                                <td style={{ padding: "8px 10px", display: "flex", alignItems: "center", gap: 8 }}>
                                  <div style={{ width: 8, height: 8, borderRadius: 2, background: color, flexShrink: 0 }} />
                                  <span style={{ color: "#E5E7EB" }}>{r.model}</span>
                                  {i === 0 && <span style={{ fontSize: 9, color: "#6EE7B7", background: "#0a1f15", padding: "1px 6px", borderRadius: 4 }}>best</span>}
                                </td>
                                {METRIC_KEYS.map(k => (
                                  <td key={k} style={{ textAlign: "center", padding: "8px 8px",
                                    color: k === activeMetric ? color : "#9CA3AF",
                                    fontFamily: "monospace", fontWeight: k === activeMetric ? 700 : 400 }}>
                                    {s[k] != null ? `${s[k]}%` : "—"}
                                  </td>
                                ))}
                                <td style={{ textAlign: "center", color: "#4B5563", fontFamily: "monospace", fontSize: 11 }}>
                                  {s.n_samples?.toLocaleString()}
                                </td>
                              </tr>
                            );
                          })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              {/* Model detail cards */}
              <div style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fill, minmax(200px, 1fr))",
                gap: 12
              }}>
                {results.map((r, i) => {
                  const s = r[activeSplit] || {};
                  const color = COLOR_PALETTE[availableModels.indexOf(r.model) % COLOR_PALETTE.length];
                  const isActive = activeModel === r.model;
                  return (
                    <div key={r.model}
                      onClick={() => setActiveModel(isActive ? null : r.model)}
                      style={{
                        background: "#0D1117",
                        border: `1px solid ${isActive ? color : "#1F2937"}`,
                        borderRadius: 12, padding: "14px 14px", cursor: "pointer",
                        transition: "border-color 0.15s"
                      }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 10 }}>
                        <div style={{ width: 8, height: 8, borderRadius: 2, background: color, flexShrink: 0 }} />
                        <span style={{ fontSize: 12, fontWeight: 600, color: "#E5E7EB" }}>{r.model}</span>
                      </div>
                      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                        <Pill label="ROC-AUC"   value={s.roc_auc}   color={color} />
                        <Pill label="F1"        value={s.f1}        color={color} />
                        <Pill label="Precision" value={s.precision} color={color} />
                        <Pill label="Recall"    value={s.recall}    color={color} />
                      </div>
                      {isActive && (
                        <ConfMatrix cm={s.confusion_matrix} label={activeSplit} />
                      )}
                    </div>
                  );
                })}
              </div>

            </div>
          )}
        </div>
      </div>
      )}
    </div>
  );
}
