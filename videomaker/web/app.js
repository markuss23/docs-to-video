"use strict";

const STATUS = { running: "Pracuje se", review: "Čeká na vás", failed: "Selhalo", done: "Hotovo" };
const STEPS = {
  ingest: "Čtu dokumenty",
  storyboard: "Píšu scénář",
  narrate: "Namlouvám komentář",
  build_scene: "Tvořím scény",
  preview_scene: "Renderuji scény",
  render: "Spojuji video",
};
// The stepper: a stage and the graph steps that belong to it.
const STAGES = [
  ["Dokumenty", ["ingest"]],
  ["Scénář", ["storyboard"]],
  ["Hlas", ["narrate"]],
  ["Scény", ["build_scene", "preview_scene"]],
  ["Video", ["render"]],
];

const voiced = (p) => p.settings.voice !== "none";
const stagesOf = (p) => (voiced(p) ? STAGES : STAGES.filter(([, steps]) => !steps.includes("narrate")));
const stageIndex = (p, step) => Math.max(0, stagesOf(p).findIndex(([, steps]) => steps.includes(step)));

const $ = (id) => document.getElementById(id);
const view = $("view");

let projects = null; // null = not loaded yet
let project = null;
let shownKey = null;
let focusHeading = false;
let offline = false;
let listRequest = 0;
let projectRequest = 0;
const reviews = new Map(); // project id -> {askId, node}: switching projects must not lose typed text

// The address is #<project id> for a video and #doc-<document id> for the videos of a document.
const selectedDocument = () => (location.hash.startsWith("#doc-") ? location.hash.slice(5) : null);
const selectedId = () => (selectedDocument() ? "" : location.hash.slice(1));
const projectPath = (id) => `/${encodeURIComponent(id)}`;

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((child) => child != null));
  return node;
}

const button = (text, onclick, className = "btn-plain") =>
  el("button", { type: "button", onclick, className: `btn ${className}` }, text);

// Live regions announce every write, even of the same text.
function setText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

function showMessage(text) {
  offline = false;
  setText($("message"), text);
}

// ---------- API ----------

async function api(path = "", options) {
  let response;
  try {
    response = await fetch(path.startsWith("/api/") ? path : `/api/projects${path}`, options);
  } catch {
    throw new Error("Server neodpovídá. Zkontrolujte, že aplikace běží.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof body?.detail === "string" ? `: ${body.detail}` : "";
    throw Object.assign(new Error(`Server vrátil chybu ${response.status}${detail}`), { status: response.status });
  }
  return body;
}

async function loadList() {
  const request = ++listRequest;
  const loaded = await api();
  if (request !== listRequest) return;
  const changed = JSON.stringify(loaded) !== JSON.stringify(projects);
  projects = loaded;
  if (changed) renderList();
}

async function loadProject() {
  const id = selectedId();
  const request = ++projectRequest;
  let loaded = null;
  if (id) {
    try {
      loaded = await api(projectPath(id));
    } catch (error) {
      if (error.status !== 404) throw error;
      loaded = { id, status: "missing" };
    }
  }
  if (request !== projectRequest || id !== selectedId()) return;
  project = loaded;
  render();
}

async function tick() {
  try {
    if (!projects || projects.some((p) => p.status === "running")) await loadList();
    const id = selectedId();
    const listed = projects.find((p) => p.id === id);
    if ((project?.id ?? "") !== id || project?.status === "running" || (listed && listed.status !== project?.status)) {
      await loadProject();
    }
    if (offline) showMessage("");
  } catch (error) {
    showMessage(`${error.message} Zkouším to znovu.`);
    offline = true;
  }
  setTimeout(tick, 1000);
}

// Runs one user action with the buttons of its area disabled.
async function act(area, action) {
  const buttons = [...area.querySelectorAll("button:enabled")];
  buttons.forEach((b) => (b.disabled = true));
  showMessage("");
  try {
    await action();
  } catch (error) {
    showMessage(error.message);
  } finally {
    buttons.forEach((b) => (b.disabled = false));
  }
}

function post(id, action, body) {
  return act(view, async () => {
    let conflict = false;
    try {
      await api(`${projectPath(id)}/${action}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    } catch (error) {
      if (error.status !== 409) throw error;
      conflict = true;
      showMessage("Projekt se mezitím změnil. Zobrazuji jeho aktuální stav.");
    }
    focusHeading = !conflict && id === selectedId();
    await Promise.all([loadList(), loadProject()]);
  });
}

const resume = (p, answer) => post(p.id, "resume", { ask_id: p.ask_id, answer });

function deleteProject(p) {
  const last = !projects.some((other) => other.id !== p.id && other.document === p.document);
  if (!confirm(`Smazat video „${p.title || p.name}“? I se scénářem a hlasem se nenávratně odstraní.${last ? " Je u dokumentu poslední, proto se smaže i dokument." : ""}`)) return;
  act(view, async () => {
    await api(projectPath(p.id), { method: "DELETE" });
    reviews.delete(p.id);
    await loadList();
    if (selectedId() === p.id) location.hash = projects.some((other) => other.document === p.document) ? `doc-${p.document}` : "";
  });
}

// ---------- Settings ----------

// The form holds the wording of every choice, so the settings of a video always read the same as there.
const choice = (settings, name) => $(name).querySelector(`option[value="${settings[name]}"]`).text;

function voiceText({ voice, voice_name: name }) {
  if (voice === "none") return "Bez dabingu";
  return `${voice === "openai" ? "OpenAI" : "ElevenLabs"}, ${name || (voice === "openai" ? "Marin" : "výchozí hlas")}`;
}

const settingsText = (s) =>
  [choice(s, "length"), choice(s, "format"), s.look !== "auto" && choice(s, "look"), voiceText(s)].filter(Boolean).join(" | ");

function settingsView({ settings: s }) {
  const rows = ["format", "length", "look", "motion", "audience", "tone", "language"]
    .map((name) => [document.querySelector(`label[for=${name}]`).textContent, choice(s, name)]);
  if (s.color) {
    const swatch = el("span", { className: "swatch", ariaHidden: "true" });
    swatch.style.background = s.color;
    rows.push(["Hlavní barva", el("span", {}, swatch, s.color)]);
  }
  rows.push(["Dabing", voiceText(s)]);
  if (s.voice !== "none") rows.push(["Tempo řeči", choice(s, "tempo")]);
  rows.push(["Schvalování", s.auto ? "Automatické" : "Ruční"]);
  if (s.note.trim()) rows.push(["Další přání", s.note]);
  return el("details", { className: "settings mb-3" },
    el("summary", {}, "Nastavení videa"),
    el("dl", { className: "mt-2 mb-3" },
      ...rows.map(([name, value]) => el("div", {}, el("dt", {}, name), el("dd", {}, value)))));
}

// ---------- Costs ----------

const formatUsd = (usd) =>
  usd.toLocaleString("cs", { style: "currency", currency: "USD", maximumFractionDigits: usd && usd < 0.1 ? 4 : 2 });

function costsView() {
  return el("details", { className: "costs mb-4" },
    el("summary", {}),
    el("div", { className: "table-responsive mt-2" },
      el("table", { className: "table table-sm align-middle mb-2" },
        el("thead", {}, costRow("th", "Model", "Vstupní tokeny", "Výstupní tokeny", "Znaky", "Cena")),
        el("tbody"))),
    el("small", { className: "text-body-secondary" },
      "Odhad podle ceníku z 24. 12. 2026. Nezahrnuje volání, která skončila chybou spojení, slevy ani daně."));
}

const costRow = (tag, first, ...numbers) =>
  el("tr", {}, el(tag, {}, first), ...numbers.map((text) => el(tag, { className: "text-end" }, text)));

function updateCosts({ usd, models }) {
  const area = view.querySelector(".costs");
  setText(area.querySelector("summary"), `Cena: ${formatUsd(usd)}`);
  // ElevenLabs charges characters, the others tokens.
  const count = (n) => (n ? n.toLocaleString("cs") : "–");
  area.querySelector("tbody").replaceChildren(...models.map((m) =>
    costRow("td", m.model, count(m.input), count(m.output), count(m.characters), formatUsd(m.usd))));
}

// ---------- Home ----------

// The first frame is empty, because the scene has not come in yet.
const still = (url, second) => ({ src: `${url}#t=${second}`, muted: true, preload: "metadata", tabIndex: -1, ariaHidden: "true" });

// A finished video shows its picture, any other one its status in the same place.
const thumb = (p) =>
  p.video_url
    ? el("video", { ...still(p.video_url, 3), className: "thumb" })
    : el("span", { className: `thumb ${p.status}` }, STATUS[p.status]);

const sumUsd = (videos) => videos.reduce((sum, p) => sum + p.usd, 0);
const usdText = (videos) => (videos.every((p) => p.usd === null) ? "Cena neznámá" : formatUsd(sumUsd(videos)));

const card = (href, picture, name, usd, note) =>
  el("li", {},
    el("a", { href, className: "project" },
      picture,
      el("span", { className: "name clamp" }, name),
      el("span", { className: "text-body-secondary" }, usd),
      note && el("span", { className: "note" }, note)));

const videoCard = (p) => card(`#${p.id}`, thumb(p), p.title || "Zatím bez názvu", usdText([p]), settingsText(p.settings));

function documentCard(videos) {
  const count = `${videos.length} ${videos.length === 1 ? "video" : videos.length < 5 ? "videa" : "videí"}`;
  const open = new Set(videos.filter((p) => p.status !== "done").map((p) => STATUS[p.status].toLowerCase()));
  return card(`#doc-${videos[0].document}`, thumb(videos.find((p) => p.video_url) ?? videos[0]), videos[0].name,
    usdText(videos), [count, ...open].join(", "));
}

// Shows all documents, or the videos of the open one.
function renderList() {
  if (!projects) return;
  const open = selectedDocument();
  const shown = open ? projects.filter((p) => p.document === open) : projects;
  const missing = open && !shown.length;
  const items = open ? shown.map(videoCard) : [...Map.groupBy(shown, (p) => p.document).values()].map(documentCard);
  const focused = $("projects").contains(document.activeElement) ? document.activeElement.hash : null;

  $("home").classList.toggle("one-document", Boolean(open));
  $("upload").parentElement.hidden = missing;
  $("upload-files").hidden = $("files").disabled = Boolean(open);
  setText($("list-title"), missing ? "Dokument neexistuje" : open ? shown[0].name : "Dokumenty");
  setText($("total"), shown.length ? `Celkem ${formatUsd(sumUsd(shown))}` : "");
  $("projects").replaceChildren(...(items.length ? items
    : [el("li", { className: "text-body-secondary" }, missing ? "Vyberte jiný na úvodní stránce." : "Zatím žádné dokumenty.")]));
  if (focused) [...$("projects").querySelectorAll("a")].find((a) => a.hash === focused)?.focus();
}

// ---------- Project ----------

function render() {
  const p = project;
  $("home").hidden = Boolean(p);
  $("view").hidden = !p;
  $("back").hidden = !p && !selectedDocument();
  $("up").hidden = !p?.document;
  if (p?.document) {
    $("up").href = `#doc-${p.document}`;
    setText($("up"), p.name);
  }
  if (!p) renderList();
  const key = JSON.stringify([p?.id, p?.status, p?.ask_id, p?.status === "failed" && p.error]);
  if (key !== shownKey) {
    shownKey = key;
    view.querySelectorAll("video").forEach((video) => video.pause());
    view.replaceChildren(...(p ? projectView(p) : []));
  }
  if (p?.costs) updateCosts(p.costs);
  if (p?.status === "running") updateRunning(p);
  else setText($("live"), p && p.status !== "missing" ? `${p.name}: ${reviewTitle(p) ?? STATUS[p.status]}` : "");
  if (focusHeading) {
    (p ? view : $("home")).querySelector("h1").focus();
    scrollTo(0, 0);
  }
  focusHeading = false;
}

const heading = (text) => el("h1", { tabIndex: -1, className: "mb-0 clamp" }, text);

function reviewTitle(p) {
  if (p.status !== "review") return null;
  return p.ask.type === "storyboard" ? "Zkontrolujte scénář" : "Zkontrolujte scény";
}

function projectView(p) {
  if (p.status === "missing") {
    return [heading("Video neexistuje"), el("p", { className: "mt-3" }, "Vyberte jiné na úvodní stránce.")];
  }
  view.style.setProperty("--ratio", { wide: "16 / 9", tall: "9 / 16", square: "1 / 1" }[p.settings.format]);
  const steps = el("ol", { className: "steps list-unstyled mb-3" });
  if (p.status === "review") fillSteps(steps, p, stageIndex(p, p.ask.type === "storyboard" ? "storyboard" : "build_scene"));
  if (p.status === "done") fillSteps(steps, p, stagesOf(p).length);
  // After a failure nobody knows which step it was.
  steps.hidden = p.status === "failed";
  return [
    el("header", { className: "d-flex flex-wrap align-items-baseline column-gap-3 row-gap-2 mb-3" },
      heading(p.title || p.name), el("span", { className: "text-body-secondary" }, reviewTitle(p) ?? STATUS[p.status]),
      p.status === "running" ? null : button("Smazat video", () => deleteProject(p), "btn-sm btn-quiet ms-auto")),
    steps,
    settingsView(p),
    p.costs && costsView(),
    { running: runningView, review: reviewView, failed: failedView, done: doneView }[p.status](p),
  ].filter(Boolean);
}

function fillSteps(steps, p, current) {
  if (steps.dataset.current === String(current)) return;
  steps.dataset.current = current;
  steps.replaceChildren(...stagesOf(p).map(([name], i) =>
    el("li", { className: i < current ? "passed" : "", ariaCurrent: i === current ? "step" : null },
      name, i < current ? el("span", { className: "visually-hidden" }, " (hotovo)") : null)));
}

function runningView() {
  return el("div", { className: "running py-3" },
    el("p", { className: "step mb-1" }),
    el("progress", { ariaLabel: "Průběh" }),
    el("p", { className: "text-body-secondary mt-1" }, "Stránku můžete zavřít, práce běží dál."));
}

function updateRunning(p) {
  fillSteps(view.querySelector(".steps"), p, stageIndex(p, p.step));
  const count = p.progress && `Hotové scény: ${p.progress.done} z ${p.progress.total}`;
  const text = [STEPS[p.step] ?? STATUS.running, count].filter(Boolean).join(". ");
  setText(view.querySelector(".step"), text);
  const bar = view.querySelector("progress");
  // Without a value the bar only shows that something is going on.
  if (p.progress?.total) Object.assign(bar, { max: p.progress.total, value: p.progress.done });
  else bar.removeAttribute("value");
  setText($("live"), `${p.name}: ${text}`);
}

function failedView(p) {
  return el("div", { className: "col-lg-8" },
    el("p", { className: "error alert alert-danger" }, p.error || "Příčina není známá."),
    button("Zkusit znovu", () => post(p.id, "retry"), "btn-primary"));
}

function doneView(p) {
  return el("div", { className: "pb-5" },
    el("video", {
      src: p.video_url, controls: true, preload: "metadata", ariaLabel: "Hotové video", className: "player w-100 mb-3",
    }),
    el("a", { href: p.video_url, download: "video.mp4", className: "btn btn-primary" }, "Stáhnout video"));
}

// ---------- Reviews: a strip of scenes, the open scene and an action bar ----------

function reviewView(p) {
  let review = reviews.get(p.id);
  if (review?.askId !== p.ask_id) {
    const node = p.ask.type === "storyboard" ? storyboardReview(p) : scenesReview(p);
    if (p.ask.error) {
      node.prepend(el("p", { className: "error alert alert-danger" }, `Poslední krok se nepovedl: ${p.ask.error}`));
    }
    // A refused comment comes back with a new question; keep it, so that it can be rephrased.
    if (p.ask.error && node.feedback && review?.node.feedback) node.feedback.value = review.node.feedback.value;
    review = { askId: p.ask_id, node };
    reviews.set(p.id, review);
  }
  return review.node;
}

function field(label, control, column = "col-12") {
  control.classList.add("form-control", "mt-1");
  return el("div", { className: column }, el("label", { className: "form-label w-100 mb-0" }, label, control));
}

const reviewNode = (props, ...children) =>
  el("div", { className: "flex-grow-1 d-flex flex-column", ...props }, ...children);

const actionBar = (...children) =>
  el("div", { className: "actions" }, ...children);

const stripItem = (onclick) => el("button", { type: "button", onclick });

// Shows one scene of `scenes` ({item, panel}) and marks it in the strip.
function openScene(scenes, scene) {
  for (const other of scenes) {
    const open = other === scene;
    other.panel.hidden = !open;
    other.item.ariaCurrent = open ? "true" : null;
    if (!open) other.panel.querySelector("video")?.pause();
  }
  scene.item.scrollIntoView({ block: "nearest", inline: "nearest" });
}

function formatTime(seconds) {
  const s = Math.round(seconds);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

const formatSeconds = (seconds) => `${seconds.toLocaleString("cs", { maximumFractionDigits: 1 })} s`;

function storyboardReview(p) {
  const board = p.ask.storyboard;
  const title = el("input", { value: board.title });
  const style = el("textarea", { value: board.style, rows: 4 });
  const total = el("output", { className: "fw-semibold" });
  const list = el("div", { className: "scene-list timed", role: "group", ariaLabel: "Scény" });
  const panels = el("div", { className: "mb-5" });
  const feedback = el("textarea", { rows: 3 });
  let scenes = [];

  function createScene(data) {
    const fields = {
      title: el("input", { value: data.title }),
      duration: el("input", { type: "number", min: 3, max: 20, step: "any", required: true, value: data.duration }),
      text: el("textarea", { value: data.text, rows: 3 }),
      visual: el("textarea", { value: data.visual, rows: 3 }),
      narration: el("textarea", { value: data.narration, rows: 3 }),
    };
    const scene = { fields, item: stripItem(() => openScene(scenes, scene)), number: el("h2", { className: "mb-0" }) };
    scene.removeButton = button("Odebrat scénu", () => {
      if (!confirm(`Odebrat scénu „${fields.title.value}“?`)) return;
      const at = scenes.indexOf(scene);
      scenes = scenes.filter((other) => other !== scene);
      update();
      const next = scenes[Math.min(at, scenes.length - 1)];
      openScene(scenes, next);
      next.item.focus();
    }, "btn-sm btn-quiet");
    fields.text.className = "form-control";
    scene.panel = el("div", {},
      el("div", { className: "d-flex justify-content-between align-items-center mb-3" }, scene.number, scene.removeButton),
      el("div", { className: "row g-4" },
        el("div", { className: "col-lg-7" },
          el("label", { className: "form-label w-100 mb-0" }, "Text na obrazovce",
            el("div", { className: "on-screen mt-1" }, fields.text))),
        el("div", { className: "col-lg-5" },
          el("div", { className: "row g-3" },
            field("Název scény", fields.title, "col-7"),
            field("Délka (3–20 s)", fields.duration, "col-5"),
            voiced(p) ? field("Komentář, který se namluví (prázdný = bez hlasu)", fields.narration) : null,
            field("Co je vidět a jak se to hýbe", fields.visual)))));
    return scene;
  }

  function update() {
    let sum = 0;
    scenes.forEach((scene, i) => {
      const { duration, title: name } = scene.fields;
      const seconds = duration.valueAsNumber || 0;
      sum += seconds;
      setText(scene.number, `Scéna ${i + 1}`);
      scene.removeButton.disabled = scenes.length === 1;
      scene.item.style.flex = `${Math.max(seconds, 1)} 0 ${seconds * 0.8}rem`;
      scene.item.replaceChildren(
        el("span", { className: "clamp" }, `${i + 1}. ${name.value || "Bez názvu"}`),
        el("span", { className: duration.validity.valid ? "" : "bad" }, formatSeconds(seconds)));
    });
    // Moving nodes drops the focus, so touch them only when a scene was added or removed.
    if (scenes.length !== list.children.length || scenes.some((scene, i) => list.children[i] !== scene.item)) {
      list.replaceChildren(...scenes.map((scene) => scene.item));
      panels.replaceChildren(...scenes.map((scene) => scene.panel));
    }
    setText(total, `Celkem ${formatTime(sum)}`);
  }

  const collect = () => ({
    title: title.value,
    style: style.value,
    scenes: scenes.map(({ fields }) => ({
      title: fields.title.value,
      text: fields.text.value,
      visual: fields.visual.value,
      narration: fields.narration.value,
      duration: fields.duration.valueAsNumber,
    })),
  });

  scenes = board.scenes.map(createScene);
  update();
  openScene(scenes, scenes[0]);
  panels.addEventListener("input", update);
  const original = JSON.stringify(collect());

  const addButton = button("Přidat scénu", () => {
    const added = createScene({ title: "", text: "", visual: "", narration: "", duration: 5 });
    scenes.splice(scenes.findIndex((scene) => !scene.panel.hidden) + 1, 0, added);
    update();
    openScene(scenes, added);
    added.fields.title.focus();
  }, "btn-plain flex-shrink-0");

  const returnForm = el("div", { className: "mb-3", hidden: true },
    field("Připomínka k celému scénáři", feedback),
    button("Odeslat připomínku", () => {
      if (!feedback.value.trim()) {
        showMessage("Napište připomínku, podle které se má scénář přepsat.");
        return feedback.focus();
      }
      // The graph revises its own saved storyboard and never sees these edits.
      if (JSON.stringify(collect()) !== original
        && !confirm("Vrácením přijdete o úpravy ve formuláři, předá se jen připomínka. Pokračovat?")) return;
      resume(p, { action: "revise", feedback: feedback.value });
    }, "btn-primary mt-2"));

  const returnButton = button("Vrátit s připomínkou", () => {
    returnForm.hidden = !returnForm.hidden;
    returnButton.ariaExpanded = String(!returnForm.hidden);
    if (!returnForm.hidden) feedback.focus();
  }, "btn-plain");
  returnButton.ariaExpanded = "false";

  // Buttons act on click only: Enter in a text field must not start a paid run.
  const form = el("form", { onsubmit: () => false },
    el("details", { className: "mb-4" },
      el("summary", {}, "Název a společný styl videa"),
      el("div", { className: "row g-3 mt-1" }, field("Název videa", title), field("Společný styl všech scén", style))),
    el("div", { className: "d-flex gap-2 mb-4" }, list, addButton),
    panels);

  return reviewNode({ feedback },
    form,
    actionBar(
      returnForm,
      el("div", { className: "d-flex flex-wrap align-items-center gap-2" },
        total,
        voiced(p) ? el("small", { className: "text-body-secondary d-none d-md-inline" }, "Scéna kratší než její komentář se prodlouží.") : null,
        el("span", { className: "me-auto d-none d-md-inline" }),
        returnButton,
        button("Schválit scénář", () => {
          const invalid = scenes.find((scene) => !scene.fields.duration.validity.valid);
          if (invalid) {
            openScene(scenes, invalid); // a hidden field cannot show its error
            return invalid.fields.duration.reportValidity();
          }
          if (feedback.value.trim() && !confirm("Připomínka se neodešle. Přesto schválit?")) return;
          resume(p, { action: "approve", storyboard: collect() });
        }, "btn-primary"))));
}

function scenesReview(p) {
  const scenes = p.ask.scenes.map((data) => {
    const number = data.index + 1;
    const comment = el("textarea", { rows: 4 });
    const note = el("span", { className: "bad", hidden: true }, "Připomínka");
    const scene = { data, comment, note, item: stripItem(() => openScene(scenes, scene)) };
    scene.item.append(
      data.video_url
        ? el("video", { ...still(data.video_url, 2), className: "thumb" })
        : el("div", { className: "thumb bad" }, "Bez videa"),
      el("span", { className: "clamp mb-auto" }, `${number}. ${data.title}`),
      data.problems.length ? el("span", { className: "bad" }, "Problém") : "",
      note);
    scene.panel = el("div", { className: "row g-4" },
      el("div", { className: "col-lg-8" },
        data.video_url
          ? el("video", {
            src: data.video_url, controls: true, loop: true, preload: "metadata",
            ariaLabel: `Náhled scény ${number}`, className: "player w-100",
          })
          : el("p", { className: "alert alert-danger" }, "Scéna nemá video. Napište připomínku a nechte ji přegenerovat.")),
      el("div", { className: "col-lg-4" },
        el("h2", { }, `${number}. ${data.title}`),
        data.problems.length
          ? el("div", { className: "alert alert-danger" },
            el("strong", {}, "Nalezené problémy"),
            el("ul", { className: "mb-0 ps-3" }, ...data.problems.map((problem) => el("li", {}, problem))))
          : null,
        field(`Připomínka ke scéně ${number}`, comment)));
    return scene;
  });
  openScene(scenes, scenes[0]);

  const commented = () => scenes.filter((scene) => scene.comment.value.trim());

  const rebuild = button("", () => {
    const feedback = Object.fromEntries(commented().map(({ data, comment }) => [data.index, comment.value]));
    resume(p, { action: "revise", feedback });
  }, "btn-plain");

  function update() {
    const count = commented().length;
    for (const scene of scenes) scene.note.hidden = !scene.comment.value.trim();
    rebuild.disabled = !count;
    setText(rebuild, `Přegenerovat okomentované (${count})`);
  }
  update();

  const panels = el("div", { className: "mb-5", oninput: update }, ...scenes.map((scene) => scene.panel));
  const list = el("div", { className: "scene-list mb-4 flex-grow-0", role: "group", ariaLabel: "Scény" },
    ...scenes.map((scene) => scene.item));

  return reviewNode({},
    list,
    panels,
    actionBar(
      el("div", { className: "d-flex flex-wrap align-items-center gap-2" },
        el("small", { className: "text-body-secondary d-none d-md-inline" }, "Scény bez připomínky zůstanou, jak jsou."),
        el("span", { className: "me-auto d-none d-md-inline" }),
        rebuild,
        button("Schválit a spojit", () => {
          // The graph would only send the review back, without the comments typed here.
          const missing = scenes.find((scene) => !scene.data.video_url);
          if (missing) {
            showMessage(`Scéna ${missing.data.index + 1} nemá video, proto scény nejde spojit. Nechte ji přegenerovat.`);
            openScene(scenes, missing);
            return missing.comment.focus();
          }
          if (commented().length && !confirm("Připomínky se neodešlou. Přesto schválit a spojit?")) return;
          resume(p, { action: "approve" });
        }, "btn-primary"))));
}

// ---------- Start ----------

async function loadVoices() {
  const provider = $("voice").value;
  const silent = provider === "none";
  document.querySelectorAll("#upload .voiced").forEach((node) => (node.hidden = silent));
  $("voice_id").replaceChildren(new Option("Výchozí", ""));
  if (silent) return;
  const found = await api(`/api/voices/${provider}`);
  // The choice can change while ElevenLabs answers.
  if (provider === $("voice").value) $("voice_id").replaceChildren(...found.map(({ id, name }) => new Option(name, id)));
}
const updateVoices = () => loadVoices().catch((error) => showMessage(`Seznam hlasů se nenačetl, použije se výchozí. ${error.message}`));
const updateColor = () => ($("color").hidden = $("color").disabled = !$("own-color").checked);

$("voice").addEventListener("change", updateVoices);
$("own-color").addEventListener("change", updateColor);
// Browsers fill the form in again after a reload.
updateColor();
updateVoices();

$("upload").addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const body = new FormData(form);
  if ($("voice").value !== "none") body.append("voice_name", $("voice_id").selectedOptions[0].text);
  // Every video has its own copy of the files, so any of them will do.
  const source = selectedDocument() && projects.find((p) => p.document === selectedDocument());
  if (source) body.append("source", source.id);
  act(form, async () => {
    const { id } = await api("", { method: "POST", body });
    form.reset();
    updateColor();
    updateVoices();
    location.hash = id; // hashchange loads the project
    await loadList();
  });
});

window.addEventListener("hashchange", () => {
  showMessage("");
  focusHeading = true;
  loadProject().catch((error) => showMessage(error.message)); // tick() retries
});

if (!selectedId()) render();
tick();
