// The home page: the moving sand, the name finder and the model picker.

// The sand moves where motion is on. The still under it is its first frame.
(() => {
  const dunes = document.querySelector(".dunes");
  let video = null;
  const paint = () => {
    const on = document.documentElement.dataset.motion === "on";
    if (on && !video) {
      video = Object.assign(document.createElement("video"), { src: "img/film/dunes.mp4", muted: true, loop: true, playsInline: true });
      video.setAttribute("aria-hidden", "true");
      video.hidden = true;
      video.addEventListener("playing", () => (video.hidden = false), { once: true });
      dunes.querySelector("img").after(video);
    }
    if (on) video.play().catch(() => {});
    else video?.pause();
  };
  addEventListener("rusmlai-motion", paint);
  paint();
})();

// The name finder: every pair of docs/names.html, filtered as you type
(() => {
  const input = document.querySelector("#find-name");
  const list = document.querySelector(".pairs tbody");
  if (!input || !list) return;
  const first = list.innerHTML;
  const status = document.querySelector("#find-status");
  let rows = null;
  const load = async () => {
    if (rows) return rows;
    const page = await (await fetch("docs/names.html")).text();
    const doc = new DOMParser().parseFromString(page, "text/html");
    rows = [...doc.querySelectorAll(".article tbody tr")].map((tr) => ({ html: tr.innerHTML, text: tr.textContent.toLowerCase(), py: tr.cells[0].textContent.toLowerCase() }));
    return rows;
  };
  const find = async () => {
    const q = input.value.trim().toLowerCase();
    if (!q) {
      list.innerHTML = first;
      status.textContent = "";
      return;
    }
    let all;
    try {
      all = await load();
    } catch {
      status.textContent = "The list of names did not load. It is on the Python names page.";
      return;
    }
    if (q !== input.value.trim().toLowerCase()) return;
    const hits = all.filter((r) => r.text.includes(q)).sort((a, b) => (b.py.includes(q) - a.py.includes(q)) || a.py.length - b.py.length);
    list.innerHTML = hits.slice(0, 8).map((r) => `<tr>${r.html}</tr>`).join("");
    dressTable(list.closest("table"));
    status.textContent = hits.length ? `${hits.length} ${hits.length === 1 ? "match" : "matches"}` : `Nothing on the page for “${input.value.trim()}”. Try a shorter word, such as groupby or scaler.`;
  };
  input.addEventListener("focus", () => load().catch(() => {}), { once: true });
  input.addEventListener("input", find);
  for (const b of document.querySelectorAll("[data-find]")) {
    b.addEventListener("click", () => {
      input.value = b.dataset.find;
      find();
    });
  }
})();

// The model picker: the name changes, the line stays
(() => {
  const wall = document.querySelector(".wall");
  if (!wall) return;
  const buttons = [...wall.querySelectorAll("button")];
  const link = document.querySelector(".wall-line a");
  const pick = (b) => {
    for (const x of buttons) x.setAttribute("aria-pressed", String(x === b));
    const name = b.textContent;
    const rank = b.dataset.kind === "rank";
    const inner = name.startsWith("Bagging") ? "…" : "";
    for (const el of document.querySelectorAll("[data-model]")) el.textContent = `${name}::new(${rank ? '"query"' : inner})`;
    for (const el of document.querySelectorAll("[data-model-py]")) el.textContent = `${name}(${/^(Bagging|Stacking)/.test(name) ? "…" : ""})`;
    for (const el of document.querySelectorAll("[data-target]")) el.textContent = rank ? '"relevance"' : b.dataset.kind === "class" ? '"attrition"' : '"monthly_income"';
    link.href = b.dataset.href;
    link.textContent = `Read about ${b.textContent}`;
  };
  for (const b of buttons) b.addEventListener("click", () => pick(b));
})();
