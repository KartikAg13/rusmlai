// Every page of rusmlai's site: code colors, copy buttons, the theme and language switches, tabs, the
// table of contents, search, live charts and the sticky notes. No dependencies.

const escapeHtml = (text) =>
  text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");

const RUST_RE =
  /(\/\/[^\n]*)|("(?:\\.|[^"\\])*")|\b(fn|let|mut|use|pub|struct|impl|for|in|if|else|match|return|mod|as|where|const|static|enum|trait|type|move|ref|true|false|self|Self|crate|Some|None|Ok|Err)\b|\b([A-Z][A-Za-z0-9_]*)\b|\b(\d[\d_]*(?:\.\d+)?)\b|\b([a-z_][a-z0-9_]*!)/g;
const RUST_KINDS = ["c", "s", "k", "t", "n", "m"];

const PY_RE =
  /(#[^\n]*)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|\b(import|from|as|def|return|for|in|if|else|elif|with|True|False|None|and|or|not|assert|print)\b|\b([A-Z][A-Za-z][A-Za-z0-9_]*)\b|\b(\d[\d_]*(?:\.\d+)?(?:e[+-]?\d+)?)\b/g;
const PY_KINDS = ["c", "s", "k", "t", "n"];

function highlight(code, regex, kinds) {
  const src = code.textContent;
  let html = "";
  let last = 0;
  for (const match of src.matchAll(regex)) {
    const kind = kinds[match.slice(1).findIndex((g) => g !== undefined)];
    html += escapeHtml(src.slice(last, match.index)) + `<span class="${kind}">${escapeHtml(match[0])}</span>`;
    last = match.index + match[0].length;
  }
  code.innerHTML = html + escapeHtml(src.slice(last));
}

for (const code of document.querySelectorAll("pre code.rust")) {
  highlight(code, RUST_RE, RUST_KINDS);
}
for (const code of document.querySelectorAll("pre code.python")) {
  highlight(code, PY_RE, PY_KINDS);
}

const root = document.documentElement;
const store = (key, value) => {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Storage blocked: the choice lasts for this page
  }
};

// Copy
async function copyText(text, button, label) {
  const before = label.dataset.label ?? (label.dataset.label = label.textContent);
  try {
    await navigator.clipboard.writeText(text);
    label.textContent = "Copied";
  } catch {
    label.textContent = "Select it";
  }
  button.dataset.done = "";
  setTimeout(() => {
    label.textContent = before;
    delete button.dataset.done;
  }, 1600);
}
for (const button of document.querySelectorAll("[data-copy]")) {
  button.addEventListener("click", () => copyText(button.dataset.copy, button, button.querySelector("span") || button));
}
function copyButton(source) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "copy";
  button.textContent = "Copy";
  button.addEventListener("click", () => copyText(source().querySelector("code").textContent, button, button));
  return button;
}

// Rust | Python: a Python twin (pre.py) follows each Rust example. The switch in the bar and the one
// on every example are the same switch.
const LANG_KEY = "rusmlai-lang";
const langSwitch = '<button type="button" data-lang="rust">Rust</button><button type="button" data-lang="python">Python</button>';
function setLang(lang, keep) {
  root.dataset.lang = lang;
  for (const b of document.querySelectorAll("[data-lang]")) if (b !== root) b.setAttribute("aria-pressed", String(b.dataset.lang === lang));
  if (keep) store(LANG_KEY, lang);
}
for (const pre of document.querySelectorAll("pre")) {
  pre.tabIndex = 0;
  const py = pre.nextElementSibling;
  if (pre.classList.contains("py") || pre.hasAttribute("data-nocopy")) continue;
  const wrap = document.createElement("div");
  pre.before(wrap);
  if (py?.matches("pre.py")) {
    wrap.className = "code-pair";
    const bar = document.createElement("div");
    bar.className = "pair-bar";
    bar.innerHTML = `<div class="seg" role="group" aria-label="Language of this example">${langSwitch}</div>`;
    bar.append(copyButton(() => (root.dataset.lang === "python" ? py : pre)));
    wrap.append(bar, pre, py);
  } else {
    wrap.className = "solo";
    wrap.append(pre, copyButton(() => pre));
  }
}
if (!document.querySelector("pre.py, .one-py")) document.querySelector(".lang-toggle")?.remove();
setLang(root.dataset.lang === "python" ? "python" : "rust", false);
document.addEventListener("click", (event) => {
  const b = event.target.closest(".seg [data-lang]");
  if (!b || b.dataset.lang === root.dataset.lang) return;
  // What was clicked stays under the pointer: the examples above it change height
  const before = b.getBoundingClientRect().top;
  setLang(b.dataset.lang, true);
  if (!b.closest(".bar")) scrollBy({ top: b.getBoundingClientRect().top - before, behavior: "instant" });
});

// Theme: the new one spreads from the button
const THEME_KEY = "rusmlai-theme";
const themeButton = document.querySelector(".theme-toggle");
function setTheme(theme) {
  root.dataset.theme = theme;
  document.querySelector('meta[name="theme-color"]').content = theme === "light" ? "#FFFFFF" : "#15171C";
  themeButton?.setAttribute("aria-label", `Switch to the ${theme === "light" ? "dark" : "light"} theme`);
  dispatchEvent(new Event("rusmlai-theme"));
}
setTheme(root.dataset.theme === "light" ? "light" : "dark");
themeButton?.addEventListener("click", () => {
  const next = root.dataset.theme === "light" ? "dark" : "light";
  store(THEME_KEY, next);
  if (!document.startViewTransition || root.dataset.motion !== "on") {
    setTheme(next);
    return;
  }
  const box = themeButton.getBoundingClientRect();
  root.style.setProperty("--tx", `${box.x + box.width / 2}px`);
  root.style.setProperty("--ty", `${box.y + box.height / 2}px`);
  root.classList.add("theming");
  document.startViewTransition(() => setTheme(next)).finished.finally(() => root.classList.remove("theming"));
});
// Motion: the system's setting, unless the reader picked one here
const MOTION_KEY = "rusmlai-motion";
document.querySelector(".foot")?.insertAdjacentHTML("beforeend", '<button type="button" data-motion-button></button>');
function setMotion(on, keep) {
  root.dataset.motion = on ? "on" : "off";
  for (const b of document.querySelectorAll("[data-motion-button]")) {
    b.hidden = false;
    b.textContent = b.closest(".foot") ? `Turn motion ${on ? "off" : "on"}` : on ? "Pause" : "Play";
    if (!b.closest(".foot")) b.setAttribute("aria-label", `${on ? "Pause" : "Play"} the moving sand`);
  }
  if (keep) store(MOTION_KEY, on ? "on" : "off");
  dispatchEvent(new Event("rusmlai-motion"));
}
setMotion(root.dataset.motion === "on", false);
document.addEventListener("click", (event) => {
  if (event.target.closest("[data-motion-button]")) setMotion(root.dataset.motion !== "on", true);
});
addEventListener("storage", (event) => {
  if (event.key === THEME_KEY) setTheme(event.newValue === "light" ? "light" : "dark");
});

// Accessible ARIA Tabs (with hidden="until-found", beforematch, and keyboard navigation)
for (const container of document.querySelectorAll(".code-tabs")) {
  const tablist = container.querySelector('[role="tablist"]');
  if (!tablist) continue;
  const tabs = [...tablist.querySelectorAll('[role="tab"]')];
  const panels = [...container.querySelectorAll('[role="tabpanel"]')];

  function selectTab(nextTab, moveFocus = false) {
    tabs.forEach((tab, idx) => {
      const active = tab === nextTab;
      tab.setAttribute("aria-selected", String(active));
      tab.setAttribute("tabindex", active ? "0" : "-1");
      const panel = panels[idx];
      if (panel) {
        if (active) {
          panel.removeAttribute("hidden");
          panel.setAttribute("tabindex", "0");
        } else {
          panel.hidden = "until-found";
          panel.removeAttribute("tabindex");
        }
      }
    });
    if (moveFocus) {
      nextTab.focus();
    }
    tablist.scrollTo?.({ left: nextTab.offsetLeft - 20, behavior: "instant" });
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => selectTab(tab, false));
    tab.addEventListener("keydown", (event) => {
      let nextIdx = idx;
      if (event.key === "ArrowRight" || event.key === "ArrowDown") nextIdx = (idx + 1) % tabs.length;
      else if (event.key === "ArrowLeft" || event.key === "ArrowUp") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (event.key === "Home") nextIdx = 0;
      else if (event.key === "End") nextIdx = tabs.length - 1;
      else return;
      event.preventDefault();
      selectTab(tabs[nextIdx], true);
    });
  });

  panels.forEach((panel, idx) => {
    panel.addEventListener("beforematch", () => {
      if (tabs[idx]) selectTab(tabs[idx], false);
    });
  });
}

// The guide: a link on every heading, and the page's contents beside it
const article = document.querySelector(".article");
if (article) {
  const headings = [...article.querySelectorAll("h2[id], h3[id]")];
  const labels = headings.map((h) => h.textContent.replace(/\s+/g, " ").trim());
  const items = headings
    .map((h, i) => `<li><a${h.tagName === "H3" ? ' class="toc-sub"' : ""} href="#${h.id}">${escapeHtml(labels[i]).replace(/([a-z])(?=[A-Z])/g, "$1<wbr>")}</a></li>`)
    .join("");
  headings.forEach((h, i) => {
    const a = document.createElement("a");
    a.className = "anchor-link";
    a.href = `#${h.id}`;
    a.setAttribute("aria-label", `Link to ${labels[i]}`);
    a.textContent = "#";
    h.append(a);
  });
  if (headings.length > 2) {
    const toc = document.createElement("nav");
    toc.className = "toc";
    toc.setAttribute("aria-label", "On this page");
    toc.innerHTML = `<p>On this page</p><ul>${items}</ul>`;
    document.querySelector(".docs").append(toc);
    const small = document.createElement("details");
    small.className = "mobile-toc";
    small.innerHTML = `<summary>On this page</summary><ul>${items}</ul>`;
    small.addEventListener("click", (event) => event.target.closest("a") && (small.open = false));
    article.querySelector(".chapter").after(small);
    const links = [...toc.querySelectorAll("a")];
    const mark = () => {
      let at = 0;
      headings.forEach((h, i) => h.getBoundingClientRect().top < innerHeight * 0.3 && (at = i));
      links.forEach((a, i) => a.classList.toggle("is-active", i === at));
      const box = links[at].getBoundingClientRect();
      const frame = toc.getBoundingClientRect();
      if (box.bottom > frame.bottom - 40 || box.top < frame.top + 40) toc.scrollTop += box.top - frame.top - frame.height / 2;
    };
    let queued = false;
    addEventListener("scroll", () => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => {
        queued = false;
        mark();
      });
    }, { passive: true });
    mark();
  }
}

// Phone tables: every cell says which column it is
function dressTable(table) {
  const heads = [...table.querySelectorAll("thead th")].map((th) => th.textContent.trim());
  // A long call breaks after a dot or a bracket, not inside a name
  for (const code of table.querySelectorAll("td code")) code.innerHTML = code.innerHTML.replace(/(?:::|[.(,])(?=\w|\[|&quot;|")/g, "$&<wbr>");
  for (const row of table.querySelectorAll("tbody tr")) {
    [...row.children].forEach((cell, i) => heads[i] && cell.setAttribute("data-label", heads[i]));
  }
}
document.querySelectorAll(".table-wrap table").forEach(dressTable);

// Charts: near the screen an <img> becomes the SVG itself, whose marks carry their numbers. The
// colors of the library's dark card become this page's, so a chart follows the theme as
// `.theme("light")` would. A chart that was drawn light, or with colors of its own, keeps them.
const CARD = {
  "#516C4A": "--c1", "#F6E1C0": "--c2", "#BB3402": "--c3", "#4371BD": "--c4", "#3AAADB": "--c5", "#D79B3F": "--c6", "#965A88": "--c7", "#8ED09B": "--c8",
  "#15171C": "--ground", "#24272E": "--grid", "#353942": "--axis", "#8B8F9A": "--quiet", "#F2F3F5": "--title", "#E8C547": "--fit",
};
const chartTip = document.createElement("div");
chartTip.className = "chart-tip";
chartTip.setAttribute("aria-hidden", "true");
document.body.append(chartTip);

async function inlineChart(img) {
  if (img.dataset.live) return;
  img.dataset.live = "1";
  try {
    const response = await fetch(img.currentSrc || img.src);
    if (!response.ok) return;
    let text = await response.text();
    if (text.includes("background-color:#15171C")) {
      text = text.replace(/#[0-9A-F]{6}\b/g, (hex) => (CARD[hex] ? `var(${CARD[hex]})` : hex));
    }
    const svg = new DOMParser().parseFromString(text, "image/svg+xml").documentElement;
    if (svg.nodeName !== "svg") return;
    for (const title of svg.querySelectorAll("title")) {
      title.parentElement.dataset.tip = title.textContent;
      title.remove();
    }
    // White numbers sit on a bar or a cell, except those above a bar: these are on the page
    const cells = svg.querySelector("rect[data-tip], linearGradient") && img.src.match(/heatmap|corrplot|confusion/);
    if (!cells) for (const el of svg.querySelectorAll('text[fill="#FFFFFF"], line[stroke="#FFFFFF"]')) el.setAttribute(el.nodeName === "text" ? "fill" : "stroke", "var(--title)");
    svg.removeAttribute("width");
    svg.removeAttribute("height");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", img.alt);
    svg.classList.add("chart-svg");
    img.replaceWith(document.importNode(svg, true));
  } catch {
    // Keep the image: the same picture, without the numbers on hover
  }
}
const charts = new IntersectionObserver(
  (entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      charts.unobserve(entry.target);
      inlineChart(entry.target);
    }
  },
  { rootMargin: "500px 0px" },
);
for (const img of document.querySelectorAll("figure.chart > img")) charts.observe(img);
// The chart behind a tab is ready when the pointer is on the tab
document.addEventListener("pointerover", (event) => {
  const tab = event.target.closest?.('[role="tab"][aria-selected="false"]');
  const img = tab && document.getElementById(tab.getAttribute("aria-controls")).querySelector("figure.chart > img");
  if (img) inlineChart(img);
});

let hot = null;
function showTip(event) {
  const mark = event.target.closest?.(".chart-svg [data-tip]") ?? null;
  if (mark !== hot) {
    hot?.classList.remove("hot");
    hot?.closest(".chart-svg")?.classList.remove("hovering");
    hot = mark;
    chartTip.classList.toggle("on", !!mark);
    if (!mark) return;
    mark.classList.add("hot");
    if (mark.nodeName !== "text") mark.closest(".chart-svg").classList.add("hovering");
    chartTip.textContent = mark.dataset.tip;
  }
  if (!mark) return;
  const half = chartTip.offsetWidth / 2 + 8;
  chartTip.style.left = `${Math.min(Math.max(event.clientX, half), innerWidth - half)}px`;
  chartTip.style.top = `${event.clientY}px`;
  chartTip.classList.toggle("below", event.clientY < chartTip.offsetHeight + 24);
}
document.addEventListener("pointermove", showTip, { passive: true });
document.addEventListener("pointerdown", showTip, { passive: true });
addEventListener("scroll", () => hot && showTip({ target: document.body }), { passive: true });

// Search: every heading of the guide and every row of the names page, read when it first opens
const searchButton = document.querySelector("[data-search]");
let finder = null;
let index = null;
async function readIndex() {
  const pages = [...new Set([...document.querySelectorAll("#site-menu a")].map((a) => new URL(a.href).href.split("#")[0]))];
  const all = await Promise.all(
    pages.map(async (url) => {
      const doc = new DOMParser().parseFromString(await (await fetch(url)).text(), "text/html");
      const page = doc.querySelector("h1").textContent.trim();
      const out = [{ text: page, sub: "Page", url, rank: 0 }];
      let under = page;
      for (const el of doc.querySelectorAll(".article h2[id], .article h3[id], .article tbody tr")) {
        if (el.nodeName === "TR") {
          if (!url.endsWith("names.html")) continue;
          out.push({ text: el.cells[0].textContent.trim(), sub: el.cells[1].textContent.trim(), url: `${url}#${under.id}`, rank: 2 });
        } else {
          under = el;
          out.push({ text: el.textContent.replace(/\s+/g, " ").trim(), sub: page, url: `${url}#${el.id}`, rank: 1 });
        }
      }
      return out;
    }),
  );
  return all.flat();
}
function makeFinder() {
  finder = document.createElement("dialog");
  finder.className = "finder-dialog";
  finder.setAttribute("aria-label", "Search the guide");
  finder.innerHTML =
    '<input type="text" role="combobox" aria-label="Search the guide" aria-expanded="true" aria-controls="found" aria-autocomplete="list" placeholder="A chart, a model or a Python call" autocomplete="off" spellcheck="false">' +
    '<ul id="found" role="listbox" aria-label="Results"></ul><p role="status"></p>';
  document.body.append(finder);
  const input = finder.querySelector("input");
  const list = finder.querySelector("ul");
  const status = finder.querySelector("p");
  let at = 0;
  const mark = () => {
    [...list.children].forEach((li, i) => li.setAttribute("aria-selected", String(i === at)));
    input.setAttribute("aria-activedescendant", list.children[at]?.id ?? "");
    list.children[at]?.scrollIntoView({ block: "nearest", behavior: "instant" });
  };
  const find = async () => {
    try {
      index ??= await readIndex();
    } catch {
      status.textContent = "Search could not read the guide's pages. They open from the menu.";
      return;
    }
    const q = input.value.trim().toLowerCase();
    const hits = q
      ? index
          .map((e) => {
            const text = e.text.toLowerCase();
            const i = text.indexOf(q);
            const j = i < 0 ? e.sub.toLowerCase().indexOf(q) : -1;
            if (i < 0 && (j < 0 || e.rank < 2)) return null;
            return { ...e, score: (i < 0 ? 50 : i === 0 ? 0 : 12) + e.rank * 3 + text.length / 40 };
          })
          .filter(Boolean)
          .sort((a, b) => a.score - b.score)
          .slice(0, 12)
      : index.filter((e) => e.rank === 0);
    list.innerHTML = hits
      .map((e, i) => `<li role="option" id="found-${i}"><a tabindex="-1" href="${escapeHtml(e.url)}">${e.rank ? `<code>${escapeHtml(e.text)}</code>` : escapeHtml(e.text)}<small>${escapeHtml(e.sub)}</small></a></li>`)
      .join("");
    status.textContent = hits.length ? "" : `Nothing found for “${input.value.trim()}”.`;
    at = 0;
    mark();
  };
  input.addEventListener("input", find);
  input.addEventListener("keydown", (event) => {
    const n = list.children.length;
    if (event.key === "ArrowDown" && n) at = (at + 1) % n;
    else if (event.key === "ArrowUp" && n) at = (at - 1 + n) % n;
    else if (event.key === "Enter" && n) return list.children[at].querySelector("a").click();
    else return;
    event.preventDefault();
    mark();
  });
  finder.addEventListener("click", (event) => {
    if (event.target === finder || event.target.closest("a")) finder.close();
  });
  finder.open_ = () => {
    finder.showModal();
    input.select();
    find();
  };
}
function openFinder() {
  if (!finder) makeFinder();
  if (!finder.open) finder.open_();
}
searchButton?.addEventListener("click", openFinder);
addEventListener("keydown", (event) => {
  const typing = event.target.closest?.("input, textarea, [contenteditable]");
  if ((event.key === "/" && !typing && !event.ctrlKey && !event.metaKey && !event.altKey) || (event.key.toLowerCase() === "k" && (event.ctrlKey || event.metaKey))) {
    event.preventDefault();
    openFinder();
  }
});

// The menu closes when one of its links stays on this page
document.getElementById("site-menu")?.addEventListener("click", (event) => event.target.closest("a") && event.currentTarget.hidePopover?.());

// Sticky notes: tabs on the right edge of every page, saved in localStorage
const NOTE_KEY = "rusmlai-notes";
const NOTE_COLORS = [
  ["c1", "Olive", "#ffffff"],
  ["c2", "Cream", "#15171c"],
  ["c3", "Rust", "#ffffff"],
  ["c4", "Navy", "#ffffff"],
  ["c5", "Sky", "#15171c"],
  ["c6", "Gold", "#15171c"],
  ["c7", "Plum", "#ffffff"],
  ["c8", "Sage", "#15171c"],
];
const MAX_NOTES = 50;
// An id per note: another tab may delete or add notes before this one, so an index would point at the wrong one.
const newId = () => Math.random().toString(36).slice(2) + Date.now().toString(36);
const blankNote = (i) => ({ id: newId(), title: "", text: "", color: NOTE_COLORS[i % 8][0] });
const isEmptyNote = (note) => !note.title.trim() && !note.text.trim();

function tidyNotes(list) {
  const notes = list.slice();
  while (notes.length > 3 && isEmptyNote(notes.at(-1)) && isEmptyNote(notes.at(-2))) notes.pop();
  // Never past what loadNotes reads back: a 51st note was saved and then dropped.
  if (notes.length && notes.length < MAX_NOTES && !isEmptyNote(notes.at(-1))) notes.push(blankNote(notes.length));
  while (notes.length < 3) notes.push(blankNote(notes.length));
  return notes;
}

function loadNotes() {
  try {
    const saved = JSON.parse(localStorage.getItem(NOTE_KEY) || "[]");
    if (!Array.isArray(saved)) return tidyNotes([]);
    const ids = NOTE_COLORS.map(([id]) => id);
    const kept = saved.slice(0, MAX_NOTES);
    const loaded = kept.map((note, i) => ({
      id: typeof note?.id === "string" ? note.id : newId(),
      title: typeof note?.title === "string" ? note.title.slice(0, 40) : "",
      text: typeof note?.text === "string" ? note.text.slice(0, 1000) : "",
      color: ids.includes(note?.color) ? note.color : blankNote(i).color,
    }));
    // Notes saved before ids existed get theirs now and keep them: a new id on every read would
    // make an edit look like a note that another tab deleted.
    // The blank notes tidyNotes adds too, or each read would give them new ids.
    const tidy = tidyNotes(loaded);
    if (kept.length && (tidy.length !== kept.length || kept.some((note) => typeof note?.id !== "string"))) saveNotes(tidy);
    return tidy;
  } catch {
    return tidyNotes([]);
  }
}

function saveNotes(notes) {
  try {
    localStorage.setItem(NOTE_KEY, JSON.stringify(notes));
    return "Saved";
  } catch {
    return "Not saved: storage is blocked";
  }
}

const noteRail = document.createElement("aside");
noteRail.className = "notes";
noteRail.setAttribute("aria-label", "Your notes");
const noteList = document.createElement("ul");
noteRail.append(noteList);
// The home page has no notes: they are for reading the guide
if (!document.body.classList.contains("landing")) {
  document.body.append(noteRail);
  document.body.classList.add("has-notes");
}

let notes = loadNotes();
let openNote = -1;
let hoverNote = -1;
let confirmDelete = false;
let noteStatus = "Saved";

function makeTab(i) {
  const li = document.createElement("li");
  li.style.setProperty("--i", i);
  li.innerHTML =
    '<button class="note-tab" type="button"><span class="note-face"><span></span></span>' +
    '<span class="note-peek" aria-hidden="true"><b></b><span></span><small>Click to edit</small></span></button>';
  const tab = li.querySelector(".note-tab");
  const peek = (on) => {
    hoverNote = on ? i : hoverNote === i ? -1 : hoverNote;
    renderNotes();
  };
  li.addEventListener("mouseenter", () => peek(true));
  li.addEventListener("mouseleave", () => peek(false));
  tab.addEventListener("focus", () => tab.matches(":focus-visible") && peek(true));
  tab.addEventListener("blur", () => peek(false));
  tab.addEventListener("click", () => {
    openNote = i;
    hoverNote = -1;
    confirmDelete = false;
    renderNotes();
    li.querySelector(".note-editor input").focus({ preventScroll: true });
  });
  li.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && openNote === i) closeNote();
  });
  return li;
}

function makeEditor(i, note) {
  const editor = document.createElement("div");
  editor.className = "note-editor";
  editor.setAttribute("role", "group");
  editor.setAttribute("aria-label", "Edit note");
  editor.innerHTML =
    '<label for="note-title">Title</label><input id="note-title" type="text" maxlength="40">' +
    '<label for="note-text">Note</label><textarea id="note-text" maxlength="1000" rows="6"></textarea>' +
    '<fieldset><legend>Color</legend><div class="note-swatches"></div></fieldset>' +
    '<div class="note-foot"><span aria-live="polite"></span><span class="note-actions">' +
    '<button type="button" data-delete>Delete</button><button type="button" data-close>Close</button></span></div>' +
    "<p>Kept in this browser only. No account, and nothing is sent anywhere.</p>";
  const title = editor.querySelector("input");
  const text = editor.querySelector("textarea");
  title.value = note.title;
  text.value = note.text;
  title.addEventListener("input", () => updateNote(i, { title: title.value }));
  text.addEventListener("input", () => updateNote(i, { text: text.value }));
  const swatches = editor.querySelector(".note-swatches");
  for (const [id, name] of NOTE_COLORS) {
    const swatch = document.createElement("button");
    swatch.type = "button";
    swatch.dataset.color = id;
    swatch.setAttribute("aria-label", name);
    swatch.style.setProperty("--c", `var(--${id})`);
    swatch.addEventListener("click", () => updateNote(i, { color: id }));
    swatches.append(swatch);
  }
  editor.querySelector("[data-delete]").addEventListener("click", () => deleteNote(i));
  editor.querySelector("[data-close]").addEventListener("click", closeNote);
  return editor;
}

function renderNotes() {
  while (noteList.children.length < notes.length) noteList.append(makeTab(noteList.children.length));
  while (noteList.children.length > notes.length) noteList.lastElementChild.remove();
  const height = Math.max(44, Math.min(140, Math.floor((560 - 4 * (notes.length - 1)) / notes.length)));
  notes.forEach((note, i) => {
    const li = noteList.children[i];
    const fg = NOTE_COLORS.find(([id]) => id === note.color)[2];
    const label = note.title.trim() || `Note ${i + 1}`;
    li.dataset.state = i === openNote ? "edit" : openNote < 0 && i === hoverNote ? "peek" : "closed";
    li.classList.toggle("empty", isEmptyNote(note));
    li.style.setProperty("--h", `${height}px`);
    li.style.setProperty("--bg", `var(--${note.color})`);
    li.style.setProperty("--fg", fg);
    const tab = li.querySelector(".note-tab");
    tab.setAttribute("aria-label", (isEmptyNote(note) ? "Empty note: " : "Note: ") + label);
    tab.setAttribute("aria-expanded", String(i === openNote));
    li.querySelector(".note-face span").textContent = label;
    li.querySelector(".note-peek b").textContent = label;
    li.querySelector(".note-peek span").textContent = note.text.trim() || "Empty. Click to write.";
    let editor = li.querySelector(".note-editor");
    if (i !== openNote) {
      editor?.remove();
      return;
    }
    if (!editor) li.append((editor = makeEditor(i, note)));
    editor.querySelector(".note-foot span").textContent = `${note.text.length} / 1000 · ${noteStatus}`;
    editor.querySelector("[data-delete]").textContent = confirmDelete ? "Delete it?" : "Delete";
    for (const swatch of editor.querySelectorAll("[data-color]")) {
      swatch.setAttribute("aria-pressed", String(swatch.dataset.color === note.color));
    }
  });
}

// What is saved now, which another tab may have changed since this one loaded (the notes in
// memory when nothing is saved or storage is blocked).
function freshNotes() {
  try {
    return localStorage.getItem(NOTE_KEY) === null ? notes : loadNotes();
  } catch {
    return notes;
  }
}

// The place of note `i` of this tab in the saved list, which another tab may have reordered:
// a note deleted there is added again at the end, so what is being typed is not lost.
function placeOf(i, list) {
  const at = list.findIndex((note) => note.id === notes[i]?.id);
  if (at >= 0) return at;
  if (list.length >= MAX_NOTES && isEmptyNote(list.at(-1))) list.pop(); // room, or loadNotes drops it
  list.push(notes[i] ?? blankNote(list.length));
  return list.length - 1;
}

function updateNote(i, patch) {
  const list = freshNotes().slice();
  const at = placeOf(i, list);
  if (openNote === i) openNote = at;
  list[at] = { ...list[at], ...patch };
  notes = tidyNotes(list);
  noteStatus = saveNotes(notes);
  confirmDelete = false;
  renderNotes();
}

function deleteNote(i) {
  if (!confirmDelete) {
    confirmDelete = true;
    renderNotes();
    return;
  }
  const list = freshNotes().slice();
  const at = list.findIndex((note) => note.id === notes[i]?.id);
  if (at >= 0) list.splice(at, 1);
  notes = tidyNotes(list);
  noteStatus = saveNotes(notes);
  closeNote();
}

function closeNote() {
  const tab = noteList.children[openNote]?.querySelector(".note-tab");
  openNote = -1;
  hoverNote = -1;
  confirmDelete = false;
  renderNotes();
  tab?.focus({ preventScroll: true });
}

addEventListener("storage", (event) => {
  if (event.key === NOTE_KEY) {
    // Every keystroke is saved already, so an open editor can close: its index may be another
    // note's now (a note deleted or added in the other tab).
    notes = loadNotes();
    if (openNote >= 0) closeNote();
    else renderNotes();
  }
});

renderNotes();

