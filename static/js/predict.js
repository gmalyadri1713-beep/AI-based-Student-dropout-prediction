/* What-if prediction: sends the form values and shows the model's answer. */
(function () {
  "use strict";
  const form = document.getElementById("simulate"), out = document.getElementById("outcome");
  if (!form) return;
  const start = Object.fromEntries(new FormData(form));
  let baseline = null, timer, turn = 0;
  const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
  const colors = { Low: "#0aac23", Medium: "#fbb315", High: "#dc3c3d" };

  function show(r) {
    out.hidden = false;
    document.getElementById("waiting").hidden = true;
    const pct = 100 * r.probability;
    document.getElementById("arc").setAttribute("stroke-dasharray", `${r.probability * 282.7} 400`);
    document.getElementById("arc").setAttribute("stroke", colors[r.risk_level]);
    document.getElementById("pct").textContent = pct.toFixed(1) + "%";
    const risk = document.getElementById("level");
    risk.className = "risk " + r.risk_level; risk.textContent = r.risk_level + " risk";
    if (baseline === null) baseline = pct;
    const change = pct - baseline;
    document.getElementById("delta").textContent = Math.abs(change) < .05 ? "Same as the starting values" : `${Math.abs(change).toFixed(1)} points ${change > 0 ? "higher" : "lower"} than the starting values`;
    document.getElementById("used").textContent = r.model;

    const box = document.getElementById("factors"); box.replaceChildren();
    const top = Math.max(...r.factors.map(f => Math.abs(f.impact)), 1e-9);
    r.factors.forEach(f => {
      const row = el("div", "factor"), axis = el("div", "axis"), bar = el("i", f.impact > 0 ? "up" : "down");
      bar.style.width = 48 * Math.abs(f.impact) / top + "%"; axis.append(bar);
      axis.title = (f.impact > 0 ? "Raises" : "Lowers") + " the risk, SHAP " + f.impact;
      row.append(el("span", "", f.label), el("span", "nums muted", f.value ?? "–"), axis); box.append(row);
    });
    const list = document.getElementById("recos"); list.replaceChildren();
    if (!r.recommendations.length) list.append(el("p", "muted mb-0", "No action suggested for these values."));
    r.recommendations.forEach(i => {
      const card = el("div", "reco"); card.append(el("h3", "", i.title), el("p", "small", i.detail), el("div", "why mb-0", "Why: " + i.evidence)); list.append(card);
    });
  }

  async function run() {
    const mine = ++turn, error = document.getElementById("simerror");
    try {
      const response = await fetch(form.action, { method: "POST", body: new FormData(form), headers: { Accept: "application/json" } });
      const data = await response.json();
      if (mine !== turn) return;
      error.hidden = !data.error; error.textContent = data.error || "";
      if (!data.error) show(data);
    } catch (e) {
      error.hidden = false; error.textContent = "The prediction could not be completed. Check that the server is running.";
    }
  }
  form.addEventListener("submit", e => { e.preventDefault(); run(); });
  form.addEventListener("input", () => { if (baseline !== null) { clearTimeout(timer); timer = setTimeout(run, 350); } });
  form.elements.model.addEventListener("change", () => { baseline = null; run(); });
  document.getElementById("resetform").addEventListener("click", () => {
    Object.entries(start).forEach(([k, v]) => { if (k !== "csrf" && form.elements[k]) { form.elements[k].value = v; form.elements[k].dispatchEvent(new Event("input")); } });
    baseline = null; run();
  });
  if (form.dataset.ready) run();
})();
