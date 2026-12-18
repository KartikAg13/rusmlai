// rusmlai site: syntax highlighting, copy buttons, theme switcher, responsive nav,
// scroll-progress/reveal fallbacks, ARIA tabs, dynamic section/subsection TOC,
// interactive notebook cell, and sticky notes.

const escapeHtml = (text) =>
  text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

const RUST_RE =
  /(\/\/[^\n]*)|("(?:\\.|[^"\\])*")|\b(fn|let|mut|use|pub|struct|impl|for|in|if|else|match|return|mod|as|where|const|static|enum|trait|type|move|ref|true|false|self|Self|crate|Some|None|Ok|Err)\b|\b([A-Z][A-Za-z0-9_]*)\b|\b(\d[\d_]*(?:\.\d+)?)\b|\b([a-z_][a-z0-9_]*!)/g;
const RUST_KINDS = ["c", "s", "k", "t", "n", "m"];

const PY_RE =
  /(#[^\n]*)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|\b(import|from|as|def|return|for|in|if|else|elif|with|True|False|None|and|or|not|assert|print)\b|\b([A-Z][A-Za-z0-9_]*)\b|\b(\d[\d_]*(?:\.\d+)?(?:e[+-]?\d+)?)\b/g;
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

// Accessible scrollable code regions + Copy buttons
async function copyText(text, button, label) {
  try {
    await navigator.clipboard.writeText(text);
    label.textContent = "Copied";
  } catch {
    label.textContent = "Select and copy";
  }
  button.dataset.done = "";
  setTimeout(() => {
    label.textContent = "Copy";
    delete button.dataset.done;
  }, 1600);
}

let preIndex = 0;
for (const pre of document.querySelectorAll("pre:not([data-nocopy])")) {
  preIndex += 1;
  pre.setAttribute("tabindex", "0");
  if (!pre.hasAttribute("aria-label") && !pre.hasAttribute("aria-labelledby")) {
    const lang = pre.querySelector("code")?.className || "code";
    pre.setAttribute("role", "region");
    pre.setAttribute("aria-label", `${lang} snippet ${preIndex}`);
  }
  const button = document.createElement("button");
  button.type = "button";
  button.className = "copy";
  button.textContent = "Copy";
  button.addEventListener("click", () => {
    const target = pre.querySelector("code");
    copyText(target ? target.textContent : pre.textContent, button, button);
  });
  pre.append(button);
}

for (const button of document.querySelectorAll("[data-copy]")) {
  button.addEventListener("click", () =>
    copyText(button.dataset.copy, button, button.querySelector("span") || button),
  );
}

// Theme toggle (Obsidian dark vs Archival Vellum light)
const THEME_KEY = "rusmlai-theme";
const themeBtn = document.querySelector(".theme-toggle");

function currentTheme() {
  return document.documentElement.dataset.theme === "light" ? "light" : "dark";
}

function applyTheme(theme, persist = false) {
  document.documentElement.dataset.theme = theme;
  if (persist) {
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      // Ignore blocked storage
    }
  }
  if (themeBtn) {
    const isLight = theme === "light";
    themeBtn.setAttribute("aria-pressed", String(isLight));
    const label = themeBtn.querySelector(".theme-label");
    if (label) label.textContent = isLight ? "Vellum" : "Obsidian";
    themeBtn.setAttribute(
      "aria-label",
      isLight ? "Switch to Obsidian dark theme" : "Switch to Vellum light theme",
    );
  }
}

if (themeBtn) {
  applyTheme(currentTheme(), false);
  themeBtn.addEventListener("click", () => {
    applyTheme(currentTheme() === "light" ? "dark" : "light", true);
  });
}

// Responsive navigation bar (measures natural inline width; toggles native popover on narrow)
const header = document.querySelector(".site-header");
const headerInner = header?.querySelector(".header-inner");
const siteMenu = document.getElementById("site-menu");

if (header && headerInner && siteMenu) {
  let lastWidth = 0;

  function syncNavLayout() {
    let wasOpen = false;
    try {
      wasOpen = siteMenu.matches(":is(:popover-open, .\\:popover-open)");
    } catch {
      wasOpen = false;
    }
    header.classList.add("is-measuring", "is-wide");
    siteMenu.removeAttribute("popover");
    const fits = headerInner.scrollWidth <= headerInner.clientWidth + 1;
    header.classList.toggle("is-wide", fits);
    if (!fits) {
      siteMenu.setAttribute("popover", "auto");
      if (wasOpen) {
        try {
          siteMenu.showPopover();
        } catch {
          // Ignore if unsupported
        }
      }
    }
    requestAnimationFrame(() => header.classList.remove("is-measuring"));
    lastWidth = headerInner.clientWidth;
  }

  syncNavLayout();
  let navRaf = 0;
  const ro = new ResizeObserver(() => {
    if (navRaf) return;
    navRaf = requestAnimationFrame(() => {
      navRaf = 0;
      const isWide = header.classList.contains("is-wide");
      const nowWidth = headerInner.clientWidth;
      if (isWide || nowWidth > lastWidth) {
        syncNavLayout();
      } else {
        lastWidth = nowWidth;
      }
    });
  });
  ro.observe(headerInner);
  ro.observe(siteMenu);
}

// Scroll progress fallback (only if native scroll() timeline is unsupported)
const progressEl = document.querySelector(".scroll-progress");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

if (progressEl && !reducedMotion && !CSS.supports("animation-timeline", "scroll()")) {
  const updateProgress = () => {
    const max = document.documentElement.scrollHeight - window.innerHeight;
    const ratio = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
    progressEl.style.transform = `scaleX(${ratio})`;
  };
  updateProgress();
  window.addEventListener("scroll", updateProgress, { passive: true });
  window.addEventListener("resize", updateProgress, { passive: true });
}

// Scroll-entry reveal fallback (only when CSS view() + entry range aren't supported)
if (
  !reducedMotion &&
  !CSS.supports("(animation-timeline: view()) and (animation-range: entry)") &&
  "IntersectionObserver" in window
) {
  document.documentElement.classList.add("js-io");
  const revealTargets = document.querySelectorAll(
    ".section > h2, .section > p, .sub-card, .table-wrap, .gallery figure, .split > div, .doc-section > h2, .doc-section > h3, .doc-section > pre, .doc-section > .code-pair, .doc-section > .morph, .doc-section > .note, .doc-section > .callout, .doc-section > details.ref-panel, .doc-section > .code-tabs, figure.chart-figure",
  );
  const fillTargets = document.querySelectorAll(".speed .fill");

  const io = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          if (entry.target.classList.contains("fill")) {
            entry.target.classList.remove("fill-pending");
            entry.target.classList.add("fill-visible");
          } else {
            entry.target.classList.remove("reveal-pending");
            entry.target.classList.add("reveal-visible");
          }
          io.unobserve(entry.target);
        }
      }
    },
    { threshold: 0.06, rootMargin: "0px 0px -24px 0px" },
  );

  revealTargets.forEach((el) => {
    const rect = el.getBoundingClientRect();
    if (rect.top > window.innerHeight * 0.94) {
      el.classList.add("reveal-pending");
      io.observe(el);
    }
  });

  fillTargets.forEach((el, idx) => {
    const rect = el.getBoundingClientRect();
    if (rect.top > window.innerHeight * 0.95) {
      el.classList.add("fill-pending");
      el.style.animationDelay = `${(idx % 6) * 55}ms`;
      io.observe(el);
    }
  });
}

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
    nextTab.scrollIntoView({ block: "nearest", inline: "nearest" });
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => selectTab(tab, false));
    tab.addEventListener("keydown", (event) => {
      let nextIdx = idx;
      if (event.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (event.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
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

// Docs chapter enhancements: heading anchor links, right-hand "On this page" TOC & scroll-spy
const article = document.querySelector(".article");
const docsContainer = document.querySelector(".docs");
const railItems = document.querySelectorAll(".rail li");
railItems.forEach((li, i) => li.style.setProperty("--i", i));

if (article && docsContainer) {
  const headings = [...article.querySelectorAll("h2[id], h3[id]")];

  headings.forEach((h) => {
    if (!h.querySelector(".anchor-link")) {
      const a = document.createElement("a");
      a.className = "anchor-link";
      a.href = `#${h.id}`;
      a.setAttribute("aria-label", `Link to ${h.textContent.trim()}`);
      a.textContent = "#";
      h.append(a);
    }
  });

  const getHeadingLabel = (h) => {
    const clone = h.cloneNode(true);
    clone.querySelector(".anchor-link")?.remove();
    return clone.textContent.replace(/\s+/g, " ").trim();
  };

  if (headings.length > 0) {
    const tocListHtml = headings
      .map((h) => {
        const label = getHeadingLabel(h);
        const cls = h.tagName === "H3" ? ' class="toc-sub"' : "";
        return `<li><a${cls} href="#${h.id}" data-toc-id="${h.id}">${escapeHtml(label)}</a></li>`;
      })
      .join("");

    // Desktop right-rail TOC
    const tocAside = document.createElement("aside");
    tocAside.className = "toc";
    tocAside.setAttribute("aria-label", "On this page");
    tocAside.innerHTML = `<p class="toc-title">On this page</p><ul>${tocListHtml}</ul>`;
    docsContainer.append(tocAside);

    // Tablet/Mobile inline collapsible TOC right after .intro
    const mobileToc = document.createElement("details");
    mobileToc.className = "ref-panel mobile-toc";
    mobileToc.innerHTML = `<summary>On this page (${headings.length} sections)</summary><div class="ref-body"><ul style="margin:0.5rem 0 0;padding-left:1.1rem;line-height:1.8">${headings
      .map((h) => {
        const label = getHeadingLabel(h);
        const indent = h.tagName === "H3" ? ' style="margin-left:1rem;list-style:circle"' : "";
        return `<li${indent}><a href="#${h.id}">${escapeHtml(label)}</a></li>`;
      })
      .join("")}</ul></div>`;
    const intro = article.querySelector(".intro");
    if (intro) intro.after(mobileToc);

    // Scroll-spy for right-rail TOC
    const tocLinks = new Map(
      [...tocAside.querySelectorAll("[data-toc-id]")].map((a) => [a.dataset.tocId, a]),
    );
    let activeId = headings[0].id;

    const setActiveToc = (id) => {
      if (!id || !tocLinks.has(id)) return;
      activeId = id;
      for (const [key, link] of tocLinks) {
        link.classList.toggle("is-active", key === id);
      }
    };
    setActiveToc(activeId);

    const spy = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length > 0) {
          setActiveToc(visible[0].target.id);
        }
      },
      { rootMargin: "-80px 0px -68% 0px", threshold: 0 },
    );
    headings.forEach((h) => spy.observe(h));
  }
}

// Landing notebook cell animation
const cell = document.querySelector(".cell");
if (cell) {
  const bars = [...cell.querySelectorAll(".bar path")];
  const values = [...cell.querySelectorAll(".value")];
  const status = cell.querySelector(".cell-status");
  const counter = cell.querySelector("[data-run]");
  const ease = "cubic-bezier(0.16, 1, 0.3, 1)";
  let runs = 0;

  const grow = (delay, stagger, duration) => {
    if (reducedMotion) return;
    bars.forEach((bar, i) =>
      bar.animate([{ transform: "scaleY(0)" }, { transform: "scaleY(1)" }], {
        duration,
        delay: delay + i * stagger,
        easing: ease,
        fill: "backwards",
      }),
    );
    values.forEach((value, i) =>
      value.animate([{ opacity: 0 }, { opacity: 1 }], {
        duration: 300,
        delay: delay + i * stagger + duration * 0.6,
        fill: "backwards",
      }),
    );
  };

  const run = () => {
    cell.classList.add("ran");
    runs += 1;
    counter.textContent = runs;
    if (runs === 1) {
      status.textContent = "read_csv: parsing 630,000 rows…";
      setTimeout(() => {
        status.innerHTML =
          "<b>read_csv</b> parsed 630,000 rows, computed stats for 13 columns and saved them to metadata/train.json. count() drew from those stats.";
      }, 120);
      grow(120, 70, 700);
    } else {
      status.innerHTML =
        "<b>read_csv</b> parsed the file and loaded the stats from metadata/train.json. Nothing was computed again.";
      grow(0, 0, 220);
    }
  };

  cell.querySelector(".run").addEventListener("click", run);
  const seen = new IntersectionObserver(
    (entries) => {
      if (entries.some((entry) => entry.isIntersecting)) {
        seen.disconnect();
        run();
      }
    },
    { threshold: 0.3 },
  );
  seen.observe(cell);
}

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
document.body.append(noteRail);
document.body.classList.add("has-notes");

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

// Rust / Python switch: each Rust example has a Python twin (pre.py) right after it. The header
// switch and the small bar on every pair set the same choice, so every example follows it.
const LANG_KEY = "rusmlai-lang";
function setLang(lang, persist) {
  document.documentElement.dataset.lang = lang;
  for (const b of document.querySelectorAll(".lang-toggle button, .lang-seg button")) {
    b.setAttribute("aria-pressed", String(b.dataset.lang === lang));
  }
  if (persist) {
    try {
      localStorage.setItem(LANG_KEY, lang);
    } catch {
      // Ignore blocked storage
    }
  }
}

for (const py of document.querySelectorAll("pre.py")) {
  const rust = py.previousElementSibling;
  if (rust?.tagName !== "PRE") continue;
  const pair = document.createElement("div");
  pair.className = "code-pair";
  pair.innerHTML =
    '<div class="code-pair-bar"><span class="lang-seg" role="group" aria-label="Language of the examples">' +
    '<button type="button" data-lang="rust">Rust</button><button type="button" data-lang="python">Python</button></span></div>';
  rust.before(pair);
  pair.append(rust, py);
}

const headerControls = document.querySelector(".header-controls");
if (headerControls && document.querySelector("pre.py")) {
  const group = document.createElement("div");
  group.className = "lang-toggle";
  group.setAttribute("role", "group");
  group.setAttribute("aria-label", "Language of the examples");
  group.title = "Show every example in Rust or as the pandas / scikit-learn / seaborn version";
  group.innerHTML =
    '<button type="button" data-lang="rust">Rust</button><button type="button" data-lang="python">Python</button>';
  headerControls.prepend(group);
}
setLang(document.documentElement.dataset.lang === "python" ? "python" : "rust", false);

document.addEventListener("click", (event) => {
  const b = event.target.closest(".lang-toggle button, .lang-seg button");
  if (!b || b.dataset.lang === document.documentElement.dataset.lang) return;
  // Keep the block that was clicked where it is: blocks above it change height.
  const anchor = b.closest(".code-pair");
  const before = anchor?.getBoundingClientRect().top;
  setLang(b.dataset.lang, true);
  if (anchor) scrollBy({ top: anchor.getBoundingClientRect().top - before, behavior: "instant" });
});

// Charts: each starts as an <img>; near the viewport it becomes the inline SVG, whose marks carry
// their value (the library's <title>), shown in a tooltip as in a notebook.
const chartTip = document.createElement("div");
chartTip.className = "chart-tip";
chartTip.setAttribute("aria-hidden", "true");
document.body.append(chartTip);

async function inlineChart(img) {
  try {
    const response = await fetch(img.currentSrc || img.src);
    if (!response.ok) return;
    const svg = new DOMParser().parseFromString(await response.text(), "image/svg+xml").documentElement;
    if (svg.nodeName !== "svg") return;
    for (const title of svg.querySelectorAll("title")) {
      title.parentElement.dataset.tip = title.textContent;
      title.remove();
    }
    svg.removeAttribute("width");
    svg.removeAttribute("height");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", img.alt);
    svg.classList.add("chart-svg");
    img.replaceWith(document.importNode(svg, true));
  } catch {
    // Keep the image: no hover, same picture (file:// pages can't fetch)
  }
}

const chartImages = document.querySelectorAll("figure.chart > img");
if (chartImages.length && "IntersectionObserver" in window) {
  const chartObserver = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        chartObserver.unobserve(entry.target);
        inlineChart(entry.target);
      }
    },
    { rootMargin: "300px 0px" },
  );
  for (const img of chartImages) chartObserver.observe(img);
}

let hotMark = null;
function showTip(event) {
  const mark = event.target.closest?.(".chart-svg [data-tip]") ?? null;
  if (mark !== hotMark) {
    hotMark?.classList.remove("hot");
    hotMark?.closest(".chart-svg")?.classList.remove("hovering");
    hotMark = mark;
    chartTip.classList.toggle("on", !!mark);
    if (!mark) return;
    mark.classList.add("hot");
    mark.closest(".chart-svg").classList.add("hovering");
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
addEventListener("scroll", () => hotMark && showTip({ target: document.body }), { passive: true });

// Phone tables stack each row as a card: label every cell with its column's heading (style.css)
for (const table of document.querySelectorAll(".table-wrap table, table.names")) {
  const heads = [...table.querySelectorAll("thead th")].map((th) => th.textContent.trim());
  for (const row of table.querySelectorAll("tbody tr")) {
    [...row.children].forEach((cell, i) => heads[i] && cell.setAttribute("data-label", heads[i]));
  }
}
