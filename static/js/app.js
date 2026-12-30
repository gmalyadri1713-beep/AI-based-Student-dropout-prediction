/* Shared behaviour: menu, confirmations, tabs, sliders and Chart.js charts. */
(function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];

  const side = $(".side");
  $("[data-menu]")?.addEventListener("click", () => side.classList.toggle("open"));
  $(".shade")?.addEventListener("click", () => side.classList.remove("open"));

  /* delete buttons ask once more in place, instead of a browser pop-up */
  $$("[data-confirm]").forEach(button => button.addEventListener("click", event => {
    if (button.dataset.armed) return;
    event.preventDefault();
    const old = button.innerHTML;
    button.dataset.armed = "1";
    button.textContent = button.dataset.confirm;
    setTimeout(() => { delete button.dataset.armed; button.innerHTML = old; }, 4000);
  }));

  $$("form[data-busy]").forEach(form => form.addEventListener("submit", () => {
    const button = form.querySelector("button[type=submit],button:not([type])");
    if (button) setTimeout(() => { button.disabled = true; button.textContent = form.dataset.busy; }, 0);
  }));

  $$("select[data-submit]").forEach(el => el.addEventListener("change", () => el.form.submit()));

  /* open the tab named in the address */
  function openTab() {
    const link = location.hash && $(`[data-bs-target="${CSS.escape(location.hash).replace("\\#", "#")}"]`);
    if (link) bootstrap.Tab.getOrCreateInstance(link).show();
  }
  openTab();
  addEventListener("hashchange", openTab);

  /* number box and slider stay equal */
  $$(".slider").forEach(row => {
    const range = $("input[type=range]", row), box = $("input[type=number]", row);
    range.addEventListener("input", () => { box.value = range.value; box.dispatchEvent(new Event("input", { bubbles: true })); });
    box.addEventListener("input", () => { if (box.value !== "") range.value = box.value; });
  });

  /* ---------- charts ---------- */
  if (!window.Chart) return;
  const RISK = { Low: "#0aac23", Medium: "#fbb315", High: "#dc3c3d" }, BLUE = "#257de0", ORANGE = "#f47230", AQUA = "#00b894", GRID = "#e7ebf1";
  Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
  Chart.defaults.font.size = 12;
  Chart.defaults.color = "#5b6778";
  Chart.defaults.maintainAspectRatio = false;
  Chart.defaults.animation = matchMedia("(prefers-reduced-motion: reduce)").matches ? false : { duration: 400 };
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
  Chart.defaults.plugins.legend.labels.boxHeight = 7;
  Chart.defaults.plugins.legend.align = "start";
  Chart.defaults.plugins.tooltip.backgroundColor = "#0f2a52";
  Chart.defaults.plugins.tooltip.padding = 10;
  Chart.defaults.plugins.tooltip.usePointStyle = true;

  const axis = (title, extra = {}) => ({ title: { display: !!title, text: title }, grid: { color: GRID }, border: { display: false }, beginAtZero: true, ...extra });
  const cat = (title) => ({ title: { display: !!title, text: title }, grid: { display: false }, border: { color: "#c2cad6" } });
  const levels = ["Low", "Medium", "High"], shapes = { Low: "circle", Medium: "triangle", High: "rectRot" };
  const month = m => new Date(m + "-01T00:00:00").toLocaleDateString("en-GB", { month: "short", year: "2-digit" });
  const line = (label, data, color, more = {}) => ({ label, data, borderColor: color, backgroundColor: color, borderWidth: 2, pointRadius: 3, pointHoverRadius: 6, tension: .25, ...more });
  const hover = { mode: "index", intersect: false };

  const kinds = {
    riskStack: (d, o) => ({
      type: "bar",
      data: { labels: d.map(r => (o.prefix || "") + r.name), datasets: levels.map(l => ({ label: l + " risk", data: d.map(r => r[l.toLowerCase()]), backgroundColor: RISK[l], borderColor: "#fff", borderWidth: 1, maxBarThickness: 42, pointStyle: shapes[l] })) },
      options: { interaction: hover, scales: { x: { ...cat(o.x), stacked: true }, y: axis("Students", { stacked: true, ticks: { precision: 0 } }) } },
      table: [["", "Low", "Medium", "High", "Average probability"], d.map(r => [(o.prefix || "") + r.name, r.low, r.medium, r.high, r.average + "%"])]
    }),
    riskLines: d => ({
      type: "line",
      data: { labels: d.map(r => month(r.month)), datasets: levels.map(l => line(l + " risk", d.map(r => r[l.toLowerCase()]), RISK[l], { pointStyle: shapes[l], pointRadius: 5 })) },
      options: { interaction: hover, scales: { x: cat(), y: axis("Students", { ticks: { precision: 0 } }) } },
      table: [["Month", "Low", "Medium", "High", "Average probability"], d.map(r => [month(r.month), r.low, r.medium, r.high, r.average + "%"])]
    }),
    scatter: (d, o) => ({
      type: "scatter",
      data: { datasets: levels.map(l => ({ label: l + " risk", data: d.filter(r => r.level === l), backgroundColor: RISK[l] + "b8", borderColor: "#fff", borderWidth: 1, pointStyle: shapes[l], radius: 5, hoverRadius: 8 })) },
      options: {
        scales: { x: axis(o.x, { beginAtZero: false, max: 100 }), y: axis("Dropout probability (%)", { max: 100 }) },
        plugins: { tooltip: { callbacks: { label: c => `${c.raw.name}: ${c.raw.x}%, probability ${c.raw.y}%` } } },
        onClick: (e, hit, chart) => { if (hit.length) location.href = "/students/" + chart.data.datasets[hit[0].datasetIndex].data[hit[0].index].id; }
      },
      table: [["Student", o.x, "Probability", "Risk"], d.map(r => [r.name, r.x, r.y + "%", r.level])]
    }),
    hbar: (d, o) => ({
      type: "bar",
      data: { labels: d.map(r => r.label), datasets: [{ label: o.x, data: d.map(r => r.value), backgroundColor: BLUE, borderRadius: 4, borderSkipped: "start", maxBarThickness: 20 }] },
      options: { indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: axis(o.x), y: { ...cat(), ticks: { autoSkip: false } } } },
      table: [["", o.x], d.map(r => [r.label, r.value])]
    }),
    lines: (d, o) => ({
      type: "line",
      data: { labels: d.labels, datasets: d.series.map((s, i) => line(s.name, s.data, [BLUE, ORANGE, AQUA][i], { pointStyle: ["circle", "rect", "triangle"][i], pointRadius: d.labels.length > 14 ? 0 : 4, spanGaps: true })) },
      options: { interaction: hover, plugins: { legend: { display: d.series.length > 1 } }, scales: { x: cat(o.x), y: axis(o.y, o.max ? { max: +o.max } : { beginAtZero: !o.free }) } },
      table: [[o.x || "", ...d.series.map(s => s.name)], d.labels.map((l, i) => [l, ...d.series.map(s => s.data[i])])]
    }),
    models: d => ({
      type: "line",
      data: { labels: d.map(r => r.label.replace(/ \((ANN|DNN)\)/, "").replace("Artificial Neural Network", "ANN").replace("Deep Neural Network", "DNN")), datasets: [["ROC-AUC", "roc_auc", BLUE, "circle"], ["Accuracy", "accuracy", ORANGE, "rect"], ["F1-score", "f1", AQUA, "triangle"]].map(([label, key, color, pointStyle]) => ({ label, data: d.map(r => r[key]), borderColor: color, backgroundColor: color, showLine: false, pointStyle, radius: 6, hoverRadius: 8 })) },
      options: { interaction: hover, scales: { x: { ...cat(), ticks: { autoSkip: false, maxRotation: 45 } }, y: axis("Score on test data", { beginAtZero: false, suggestedMin: .6, max: 1 }) } },
      table: [["Model", "ROC-AUC", "Accuracy", "F1"], d.map(r => [r.label, r.roc_auc, r.accuracy, r.f1])]
    }),
    curve: (d, o) => ({
      type: "scatter",
      data: { datasets: [{ label: o.name, data: d.map(p => ({ x: p[0], y: p[1] })), showLine: true, borderColor: BLUE, backgroundColor: BLUE, borderWidth: 2, pointRadius: o.points ? 4 : 0 }, { label: o.base, data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], showLine: true, borderColor: "#9aa7b8", borderDash: [5, 5], borderWidth: 1.5, pointRadius: 0 }] },
      options: { scales: { x: axis(o.x, { max: 1 }), y: axis(o.y, { max: 1 }) } },
      table: [[o.x, o.y], d.map(p => [p[0], p[1]])]
    })
  };

  function addTable(canvas, [head, rows]) {
    const box = document.createElement("details"), summary = document.createElement("summary"), wrap = document.createElement("div"), table = document.createElement("table");
    box.className = "datatable"; summary.textContent = "View as table"; table.className = "table table-sm";
    const fill = (tag, cells) => { const tr = document.createElement("tr"); cells.forEach(c => { const el = document.createElement(tag); el.textContent = c ?? "–"; tr.append(el); }); return tr; };
    const thead = document.createElement("thead"), tbody = document.createElement("tbody");
    thead.append(fill("th", head)); rows.forEach(r => tbody.append(fill("td", r)));
    table.append(thead, tbody); wrap.append(table); box.append(summary, wrap);
    canvas.closest(".chartbox").after(box);
  }

  function draw(canvas) {
    if (canvas.dataset.done) return;
    canvas.dataset.done = "1";
    const data = JSON.parse(canvas.dataset.rows);
    if (!(data.length || data.labels?.length)) {
      const box = canvas.closest(".chartbox"); box.style.height = "auto";
      box.innerHTML = '<div class="empty"><i class="bi bi-bar-chart"></i>No data yet.</div>';
      return;
    }
    const config = kinds[canvas.dataset.chart](data, canvas.dataset);
    canvas.setAttribute("role", "img");
    new Chart(canvas, { type: config.type, data: config.data, options: config.options });
    addTable(canvas, config.table);
  }
  /* a chart in a hidden tab has no size, so it is drawn when the tab opens */
  $$("canvas[data-chart]").filter(c => c.offsetParent).forEach(draw);
  document.addEventListener("shown.bs.tab", () => $$("canvas[data-chart]").filter(c => c.offsetParent).forEach(draw));
})();
