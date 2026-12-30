/* Shows the progress of a training job. */
(function () {
  "use strict";
  const box = document.getElementById("job");
  if (!box) return;
  async function poll() {
    try {
      const s = await (await fetch(box.dataset.url)).json();
      box.hidden = !s.running && !s.finished;
      box.querySelector("[data-message]").textContent = s.error || s.message;
      box.querySelector("[data-percent]").textContent = s.percent + "%";
      box.querySelector(".meter i").style.width = s.percent + "%";
      box.querySelector("a").hidden = !(s.finished && !s.error);
      document.querySelectorAll("[data-train]").forEach(b => { b.disabled = s.running; });
      if (s.running) setTimeout(poll, 1000);
    } catch (e) { setTimeout(poll, 3000); }
  }
  poll();
  document.querySelectorAll("[data-pick]").forEach(b => b.addEventListener("click", () => {
    document.querySelectorAll("input[name=models]").forEach(i => { i.checked = b.dataset.pick === "all" || i.dataset.family === b.dataset.pick; });
  }));
})();
