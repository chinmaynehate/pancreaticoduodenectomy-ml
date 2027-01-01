"use strict";

const TITLE = "Major complication";
const EXAMPLE = {
  "Age (at time of surgery) (years)": 72, "Sex (M/F)": 1, "BMI (kg/m^2)": 27.4,
  "ASA Classification": 3, "Diabetes (Y/N)": 0, "Hypertension": 1,
  "Pre-op Tumor Size (cm)": 1.8, "Dilation of Pancreatic Duct (mm)": 3, "T. Bili": 4.2,
};
const $ = (id) => document.getElementById(id);
const fields = new Map();
const state = { values: {}, result: null, rows: [] };

const percent = (share) => `${Math.round(share * 100)}%`;
const points = (share) => {
  const value = Math.abs(share * 100).toFixed(1);
  if (value === "0.0") return "0";
  return `${share > 0 ? "+" : "−"}${value}`;
};

function element(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (value !== false && value != null) node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.filter((child) => child != null));
  return node;
}

function drawing(tag, attributes = {}, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

function styled(node, styles) {
  Object.assign(node.style, styles);
  return node;
}

async function request(path, options) {
  const response = await fetch(path, { ...options, signal: AbortSignal.timeout(20000) });
  const body = await response.json();
  if (!response.ok) throw new Error(body.error);
  return body;
}

function explain(error) {
  const unreachable = error instanceof TypeError || error.name === "TimeoutError";
  return unreachable ? "The app is not answering. Start it again with pd-outcomes app." : error.message;
}

/* Patient details */

function setValue(column, value) {
  if (value == null) delete state.values[column];
  else state.values[column] = value;
  fields.get(column)?.node.classList.toggle("blank", value == null);
}

function changed(column, value) {
  setValue(column, value);
  forgetResult();
  clearTimeout(timer);
  timer = setTimeout(estimate, 180);
}

function choiceField(field, id) {
  const options = field.options ?? [["No", 0], ["Yes", 1]];
  const buttons = options.map(([label, value]) => element("button", {
    type: "button", "aria-pressed": "false",
    onclick: () => {
      const next = state.values[field.column] === value ? null : value;
      show(next);
      changed(field.column, next);
    },
  }, label));
  const show = (value) => buttons.forEach((button, index) =>
    button.setAttribute("aria-pressed", String(options[index][1] === value)));
  const group = element("div", { class: "choice", role: "group", "aria-labelledby": id }, ...buttons);
  return { control: group, show, focus: () => buttons[0].focus() };
}

function numberField(field, id) {
  const input = element("input", { id, type: "text", inputmode: "decimal", "aria-describedby": `${id}-note` });
  const note = element("small", { id: `${id}-note` }, field.help ?? "");
  const unit = field.units && element("select", { "aria-label": `Unit for ${field.label}` },
    ...field.units.map(([label, factor]) => element("option", { value: factor }, label)));
  const factor = () => (unit ? Number(unit.value) : 1);
  const read = () => {
    const text = input.value.trim().replace(",", ".");
    const value = Number(text) / factor();
    const valid = text === "" || (Number.isFinite(value)
      && value >= (field.min ?? -Infinity) && value <= (field.max ?? Infinity));
    input.setAttribute("aria-invalid", String(!valid));
    note.classList.toggle("wrong", !valid);
    note.textContent = valid ? field.help ?? ""
      : field.max == null ? "Enter a number." : `Enter a number from ${field.min * factor()} to ${Math.round(field.max * factor())}.`;
    changed(field.column, text === "" || !valid ? null : value);
  };
  input.addEventListener("input", read);
  unit?.addEventListener("change", read);
  const show = (value) => {
    input.value = value == null ? "" : String(Number((value * factor()).toFixed(2)));
    input.setAttribute("aria-invalid", "false");
    note.classList.remove("wrong");
    note.textContent = field.help ?? "";
  };
  const control = element("div", { class: "entry" }, input, unit ?? (field.unit ? element("span", {}, field.unit) : null));
  return { control, note, show, focus: () => input.focus() };
}

function buildForm(sections) {
  let count = 0;
  for (const { section, optional, fields: items } of sections) {
    const group = element("fieldset", {}, element("legend", {}, section, optional && element("small", {}, optional)));
    for (const field of items) {
      const id = `field-${count += 1}`;
      const isNumber = field.min != null;
      const built = isNumber ? numberField(field, id) : choiceField(field, id);
      const name = isNumber ? element("label", { for: id }, field.label) : element("span", { class: "name", id }, field.label);
      const note = built.note ?? (field.help ? element("small", {}, field.help) : null);
      const node = element("div", { class: "field blank" }, name, built.control, note);
      fields.set(field.column, { ...field, ...built, node });
      group.append(node);
    }
    $("form").append(group);
  }
}

function load(values) {
  state.values = {};
  for (const [column, field] of fields) {
    field.show(values[column] ?? null);
    setValue(column, values[column]);
  }
  estimate();
}

function jumpTo(column) {
  const field = fields.get(column);
  field.node.scrollIntoView({ block: "center", behavior: "smooth" });
  field.node.classList.remove("found");
  void field.node.offsetWidth;
  field.node.classList.add("found");
  field.focus();
}

function describe(column, value) {
  const field = fields.get(column);
  if (!field) return String(value);
  if (field.min == null) {
    return (field.options ?? [["No", 0], ["Yes", 1]]).find(([, option]) => option === value)?.[0] ?? String(value);
  }
  if (column === "Pre-op Tumor Size (cm)" && value === 0) return "No visible mass";
  return `${Number(value.toFixed(2))}${field.unit ? ` ${field.unit}` : ""}`;
}

const nameOf = (column) => fields.get(column)?.label ?? column;

/* Estimate */

let timer;
let latest = 0;

/* An estimate belongs to the exact values it was made from, so any change removes it. */
function forgetResult() {
  latest += 1;
  state.result = null;
  $("results").classList.add("waiting");
  $("strip").hidden = true;
  for (const button of document.querySelectorAll("#results .actions button")) button.disabled = true;
  if ($("consent").open) $("consent").close();
}

/* The app may have been restarted with another model. Nothing from the old one may stay. */
function noteModel({ model, label }) {
  if (state.model && state.model !== model) clearList("The model has changed. Open the file again.");
  state.model = model;
  $("label").textContent = label;
}

function render(problem = "") {
  $("problem").textContent = problem;
  $("problem").hidden = problem === "";
  $("empty").hidden = Object.keys(state.values).length > 0;
  $("results").hidden = state.result === null;
  $("strip").hidden = state.result === null || $("patient").hidden;
  if (state.result === null) return;
  $("results").classList.remove("waiting");
  for (const button of document.querySelectorAll("#results .actions button")) button.disabled = false;
  showResult();
}

async function estimate() {
  clearTimeout(timer);
  forgetResult();
  if (Object.keys(state.values).length === 0) {
    render();
    return;
  }
  const ticket = latest;
  try {
    const result = await request("api/predict", { method: "POST", body: JSON.stringify({ values: state.values }) });
    if (ticket !== latest) return;
    noteModel(result);
    state.result = result;
    render();
  } catch (error) {
    if (ticket !== latest) return;
    render(explain(error));
  }
}

const WIDTH = 440;
const EDGE = 10;

function buildRuler() {
  const svg = drawing("svg", { class: "ruler", viewBox: `0 0 ${WIDTH} 84`, role: "img" });
  const parts = {
    average: drawing("line", { class: "average moving", y1: 14, y2: 56 }),
    averageLabel: drawing("text", { class: "moving", y: 10, "text-anchor": "middle" }, "average"),
    span: drawing("rect", { class: "span moving stretch", x: 0, y: 30, width: 1, height: 18 }),
    left: drawing("path", { class: "jaw moving", d: "M0 18v36M0 54l6-6" }),
    right: drawing("path", { class: "jaw moving", d: "M0 18v36M0 54l-6-6" }),
    point: drawing("circle", { class: "point moving", cy: 39, r: 7 }),
    scale: drawing("g"),
  };
  svg.append(parts.scale, parts.span, parts.average, parts.averageLabel, parts.left, parts.right, parts.point);
  return { svg, parts };
}

function updateRuler({ svg, parts }, { risk, low, high, average }, top) {
  const at = (share) => EDGE + (share / top) * (WIDTH - 2 * EDGE);
  parts.scale.replaceChildren(drawing("line", { class: "track", x1: EDGE, x2: WIDTH - EDGE, y1: 56, y2: 56 }));
  const step = top > 0.6 ? 0.1 : 0.05;
  for (let share = 0; share <= top + 1e-9; share += step) {
    const major = Math.round(share * 100) % (top > 0.6 ? 20 : 10) === 0;
    parts.scale.append(drawing("line", { class: "tick", x1: at(share), x2: at(share), y1: 56, y2: major ? 65 : 61 }));
    if (major) parts.scale.append(drawing("text", { x: at(share), y: 79, "text-anchor": "middle" }, percent(share)));
  }
  const move = (node, share) => styled(node, { transform: `translateX(${at(share)}px)` });
  move(parts.left, low);
  move(parts.right, high);
  move(parts.point, risk);
  move(parts.average, average);
  move(parts.averageLabel, average);
  styled(parts.span, { transform: `translateX(${at(low)}px) scaleX(${at(high) - at(low)})` });
  svg.setAttribute("aria-label", `Estimate ${percent(risk)}, range ${percent(low)} to ${percent(high)}. The average is ${percent(average)}.`);
}

let panel;
function outcomePanel() {
  if (!panel) {
    panel = { value: element("strong"), text: element("p"), ruler: buildRuler() };
    $("outcome").append(element("article", { class: "outcome" }, element("h3", {}, TITLE),
      element("div", { class: "reading" }, panel.value, panel.text), panel.ruler.svg));
  }
  return panel;
}

function comparison({ risk, average }) {
  const ratio = risk / average;
  if (ratio >= 1.25) return "Higher than average";
  if (ratio <= 0.8) return "Lower than average";
  return "About average";
}

function showResult() {
  const { result } = state;
  const shown = outcomePanel();
  shown.value.textContent = percent(result.risk);
  shown.text.replaceChildren(element("b", {}, comparison(result)), element("br"), `The model ranges from ${percent(result.low)} to ${percent(result.high)}`);
  updateRuler(shown.ruler, result, result.high > 0.6 ? 1 : 0.6);
  $("strip").replaceChildren(element("span", {}, TITLE), element("b", {}, percent(result.risk)));
  showGaps(result);
  showReasons(result);
  showAdvice(result.advice);
  showAccuracy(result);
}

function showGaps({ coverage, missing }) {
  const bar = styled(element("i"), { width: percent(coverage) });
  const best = missing.filter(({ name, low, high }) => fields.has(name) && high - low > 0.03).slice(0, 3);
  const items = best.map(({ name, low, high }) => element("li", {},
    element("button", { type: "button", class: "link", onclick: () => jumpTo(name) }, nameOf(name)),
    element("span", {}, `could move it between ${percent(low)} and ${percent(high)}`)));
  $("sharpen").replaceChildren(element("div", { class: "block" },
    element("h3", {}, `${percent(coverage)} of what the model uses is filled in`),
    element("div", { class: "meter", "aria-hidden": "true" }, bar),
    element("p", {}, items.length ? "These blanks matter most:" : "No other blank would change the estimate much."),
    element("ul", { class: "gaps" }, ...items)));
}

function showReasons({ factors }) {
  const shown = factors.filter(({ change }) => Math.abs(change) >= 0.0005).slice(0, 8);
  const largest = Math.max(0.05, ...shown.map(({ change }) => Math.abs(change)));
  const rows = shown.map(({ name, value, change }) => {
    const bar = styled(element("i", { class: change > 0 ? "up" : "down" }), { width: `${(Math.abs(change) / largest) * 48}%` });
    return element("tr", {},
      element("th", { scope: "row" }, nameOf(name), element("small", {}, describe(name, value))),
      element("td", {}, element("div", { class: "axis", "aria-hidden": "true" }, bar)),
      element("td", {}, points(change)));
  });
  const unusual = factors.filter((factor) => factor.unusual).map(({ name }) => nameOf(name));
  $("reasons").replaceChildren(element("div", { class: "block" },
    element("h3", {}, "Why this estimate"),
    element("p", {}, "Percentage points, compared with a typical patient. These are associations, not causes."),
    element("table", { class: "factors" }, element("tbody", {}, ...rows)),
    element("div", { class: "key" }, element("span", {}, "Raises the estimate"), element("span", {}, "Lowers the estimate")),
    unusual.length ? element("p", { class: "unusual" },
      `Few patients had a value this extreme: ${unusual.join(", ")}. Treat the estimate with more caution.`) : null));
}

function showAdvice(advice) {
  const items = advice.map(({ title, text, evidence }) =>
    element("li", {}, element("strong", {}, title), text, element("small", {}, evidence)));
  const limits = element("li", {}, element("strong", {}, "Length of stay and blood loss"),
    "No estimate is given. When models were trained on earlier patients and tested on later ones, neither could be shown to beat chance.");
  $("advice").replaceChildren(element("div", { class: "block" },
    element("h3", {}, "Worth discussing"), element("ul", { class: "points" }, ...items, limits)));
}

function showAccuracy({ stage, accuracy, observed, third, patients }) {
  const open = $("accuracy").open;
  const group = ["lowest", "middle", "highest"][third];
  const inputs = stage === "after" ? "what is known once the operation is over" : "what is known before surgery";
  $("accuracy").replaceChildren(element("summary", {}, "How reliable is this?"),
    element("p", {}, `The estimate is the average of 100 logistic regression models using ${inputs}. They were trained on ${patients} patients.`),
    element("p", {}, `Given one patient who had a major complication and one who did not, it ranks them correctly ${percent(accuracy.auroc)} of the time (95% interval ${percent(accuracy.low)} to ${percent(accuracy.high)}). A coin toss gets 50%.`),
    element("p", {}, `Among the patients it was tested on, ${percent(observed)} of those in the ${group} third of estimated risk had one.`),
    element("p", {}, "The range shows how far the model moves when it is trained on different patients and when blanks are filled with other plausible values. It does not cover everything that is uncertain."),
    element("p", {}, "It has not been shown to work at other hospitals."));
  $("accuracy").open = open;
}

/* Sharing */

function note() {
  const { result } = state;
  const entered = Object.entries(state.values).map(([column, value]) => `${nameOf(column)}: ${describe(column, value)}`);
  return [
    "Whipple Outcomes estimate (research use, not a medical device)", result.label,
    `${TITLE}: ${percent(result.risk)} (model range ${percent(result.low)} to ${percent(result.high)}, average ${percent(result.average)})`,
    "", "Based on", ...entered.map((line) => `- ${line}`),
    ...(result.advice.length ? ["", "Worth discussing", ...result.advice.map(({ title }) => `- ${title}`)] : []),
  ].filter((line, index) => line || index > 2).join("\n");
}

function person(affected) {
  return drawing("svg", { viewBox: "0 0 20 34", class: affected ? "affected" : "" },
    drawing("circle", { cx: 10, cy: 6, r: 5 }), drawing("path", { d: "M3 16a4 4 0 0 1 4-4h6a4 4 0 0 1 4 4v8h-3v10H6V24H3z" }));
}

function showConsent() {
  const affected = Math.round(state.result.risk * 100);
  const people = element("div", { class: "people", role: "img", "aria-label": `${affected} of 100 people` },
    ...Array.from({ length: 100 }, (_, index) => person(index < affected)));
  $("consent-body").replaceChildren(people, element("section", {},
    element("p", {}, "Of 100 people with similar details, this estimate expects about ", element("strong", {}, String(affected)), " to have a serious complication."),
    element("p", {}, "A serious complication can mean another procedure or intensive care, and some people die from it."),
    element("p", {}, `About ${100 - affected} of the 100 would not have one.`),
    element("p", { class: "closing" }, `No one can say which group you will be in. The estimate comes from a small number of earlier patients, and it can be wrong. Your team knows things about you that it does not. ${state.result.label}`)));
  $("consent").showModal();
}

/* Patient list */

const sorting = { key: "risk", ascending: false };

function riskCell({ result }) {
  if (!result) return element("td", {}, element("small", {}, "No usable values"));
  const { risk, low, high } = result;
  const bar = element("div", { class: "mini", "aria-hidden": "true" },
    styled(element("i"), { left: percent(low), width: `${(high - low) * 100}%` }), styled(element("b"), { left: `${risk * 100}%` }));
  return element("td", {}, element("strong", {}, percent(risk)), " ", element("small", {}, `${percent(low)} to ${percent(high)}`), bar);
}

function showTable() {
  const query = $("search")?.value.toLowerCase() ?? "";
  const value = { id: (row) => row.id, risk: (row) => row.result?.risk ?? -1, filled: (row) => row.result?.coverage ?? -1 }[sorting.key];
  const order = sorting.ascending ? 1 : -1;
  const rows = state.rows.filter(({ id }) => id.toLowerCase().includes(query)).sort((a, b) => {
    const [x, y] = [value(a), value(b)];
    return order * (typeof x === "string" ? x.localeCompare(y, "en", { numeric: true }) : x - y);
  });
  const heading = (key, label) => element("th", { scope: "col", "aria-sort": sorting.key === key ? (sorting.ascending ? "ascending" : "descending") : null },
    element("button", { type: "button", onclick: () => {
      sorting.ascending = sorting.key === key ? !sorting.ascending : key === "id";
      sorting.key = key;
      showTable();
    } }, label));
  const body = rows.map((row) => element("tr", {}, element("th", { scope: "row" }, row.id), riskCell(row),
    element("td", {}, row.result ? percent(row.result.coverage) : "0%"),
    element("td", {}, row.ignored.length ? element("small", {}, `Ignored: ${row.ignored.map(nameOf).join(", ")}`) : ""),
    element("td", {}, element("button", { type: "button", class: "link", "aria-label": `Open ${row.id}`, onclick: () => { view("patient"); load(row.values); } }, "Open"))));
  $("rows").replaceChildren(element("table", { class: "patients" },
    element("thead", {}, element("tr", {}, heading("id", "Patient"), heading("risk", TITLE), heading("filled", "Filled in"), element("th", { scope: "col" }, "Check"), element("td"))),
    element("tbody", {}, ...body)));
}

function download(name, lines) {
  const quote = (cell) => {
    const risky = typeof cell === "string" && /^['=+\-@\t\r]/.test(cell);
    const text = risky ? `'${cell}` : String(cell);
    return `"${text.replaceAll('"', '""')}"`;
  };
  const file = new Blob([`\ufeff${lines.map((line) => line.map(quote).join(",")).join("\r\n")}`], { type: "text/csv" });
  const link = element("a", { href: URL.createObjectURL(file), download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function saveList() {
  const columns = ["risk", "low", "high"];
  download("whipple-estimates.csv", [
    ["Patient", ...columns.map((column) => `${TITLE} ${column}`), "Ignored values", "Model"],
    ...state.rows.map(({ id, result, ignored }) => [id, ...columns.map((column) => (result ? Number(result[column].toFixed(3)) : "")), ignored.map(nameOf).join("; "), state.listLabel]),
  ]);
}

let latestFile = 0;
function clearList(message) {
  latestFile += 1;
  state.rows = [];
  $("table").replaceChildren();
  $("file-note").classList.remove("wrong");
  $("file-note").textContent = message;
  return latestFile;
}

async function openFile(file) {
  if (!file) return;
  const status = $("file-note");
  const ticket = clearList(`Reading ${file.name}`);
  $("file").value = "";
  try {
    const query = new URLSearchParams({ name: file.name });
    const result = await request(`api/file?${query}`, { method: "POST", body: file });
    if (ticket !== latestFile) return;
    if (state.model && state.model !== result.model) estimate();
    state.model = result.model;
    $("label").textContent = result.label;
    state.rows = result.patients;
    state.listLabel = result.label;
    status.textContent = `${result.patients.length} patients, ${result.columns_found} of ${result.columns} columns found. ${result.label}`;
    $("table").replaceChildren(
      element("div", { class: "tools" },
        element("label", {}, "Find a patient", element("input", { id: "search", type: "search", oninput: showTable })),
        element("button", { type: "button", class: "quiet", onclick: saveList }, "Save estimates as .csv")),
      element("div", { class: "scroller", id: "rows" }));
    showTable();
  } catch (error) {
    if (ticket !== latestFile) return;
    status.classList.add("wrong");
    status.textContent = explain(error);
  }
}

/* Page */

function view(name) {
  for (const button of document.querySelectorAll("[data-view]")) button.setAttribute("aria-pressed", String(button.dataset.view === name));
  $("patient").hidden = name !== "patient";
  $("list").hidden = name !== "list";
  $("strip").hidden = name === "list" || state.result === null;
  window.scrollTo(0, 0);
}

function theme(name) {
  document.documentElement.dataset.theme = name;
  $("theme").textContent = name === "dark" ? "Light mode" : "Dark mode";
}

async function copyNote() {
  await navigator.clipboard.writeText(note());
  $("copy").textContent = "Copied";
  setTimeout(() => { $("copy").textContent = "Copy as a note"; }, 1500);
}

function connect() {
  document.querySelectorAll("[data-view]").forEach((button) => button.addEventListener("click", () => view(button.dataset.view)));
  $("theme").addEventListener("click", () => theme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
  $("example").addEventListener("click", () => load(EXAMPLE));
  $("clear").addEventListener("click", () => load({}));
  $("explain").addEventListener("click", showConsent);
  $("close").addEventListener("click", () => $("consent").close());
  $("copy").addEventListener("click", copyNote);
  $("print").addEventListener("click", () => window.print());
  $("template").addEventListener("click", () => download("whipple-template.csv", [["Patient ID", ...fields.keys()]]));
  $("file").addEventListener("change", (event) => openFile(event.target.files[0]));
  const drop = $("drop");
  for (const name of ["dragover", "dragleave", "drop"]) {
    drop.addEventListener(name, (event) => {
      event.preventDefault();
      drop.classList.toggle("over", name === "dragover");
      if (name === "drop") openFile(event.dataTransfer.files[0]);
    });
  }
}

async function start() {
  theme(matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  connect();
  const form = await request("api/form");
  buildForm(form.sections);
  noteModel(form);
}

start();
