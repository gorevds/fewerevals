"use strict";

const element = id => document.getElementById(id);
const fmt = value => value.toLocaleString("en-US");
const rules = {
  adaptive: ["Adaptive", "Each batch uses the grades seen so far to plan how many more to read. A task stops once its outcome is certain."],
  static: ["Static", "Set batch sizes before seeing the grades. Stop each task once its outcome is certain."],
  minimax: ["Minimax", "Plan batches to limit the worst extra cost of waiting for a batch to finish. This exact rule needs no forecast."],
  "one-look": ["One look", "Some tasks may be excluded after the first batch. This can miss regressions. The 1% risk setting gives no guarantee for a fixed replay."],
  full: ["Full check", "Read every candidate grade in a single discounted batch. This is the reference for all other rules."]
};
const labels = {clear: "Below threshold", flag: "Flagged", excluded: "Excluded", missed: "Missed"};
const names = Object.keys(replay.bank);
const controls = ["rule", "drop", "discount"].map(element);
const [rule, drop, discount] = controls;
let selected = "case-41";

function scenario() {
  return replay.scenarios[drop.value + "/" + discount.value];
}
function statusOf(run, name) {
  if (run.missed.includes(name)) return "missed";
  if (run.regressions.includes(name)) return "flag";
  if (run.excluded.includes(name)) return "excluded";
  return "clear";
}
function inspect(name) {
  selected = name;
  const run = scenario()[rule.value];
  const {old, candidate, trials} = replay.bank[name];
  const [read, failures] = run.observed[names.indexOf(name)];
  const status = statusOf(run, name);
  for (const tile of element("grid").children) {
    tile.setAttribute("aria-pressed", tile.id === name);
  }
  element("task").textContent = name;
  element("status").className = status;
  element("status").textContent = labels[status];
  element("detail").textContent = `Baseline ${old}/${trials} → Candidate ${candidate}/${trials} wins`;
  const losses = failures === 1 ? "failure" : "failures";
  element("evidence").textContent = `${rules[rule.value][0]} saw ${failures} ${losses} in ${read} grades. The cutoff is ${drop.value}.`;
}

function measure(id, actual, full, unit) {
  const ratio = actual / full;
  element(id + "Delta").textContent = ratio === 1
    ? "Same as full" : (Math.abs(1 - ratio) * 100).toFixed(1) + "% " +
      (ratio > 1 ? "more" : id === "grade" ? "fewer" : "less");
  element(id + "Total").textContent = `${fmt(actual)} ${unit} vs ${fmt(full)} for a full check`;
  const bar = element(id === "grade" ? "grades" : "bill");
  bar.max = Math.max(actual, full);
  bar.value = actual;
  bar.classList.toggle("higher", ratio > 1);
  bar.setAttribute("aria-valuetext", element(id + "Total").textContent);
}

function render() {
  const data = scenario();
  const run = data[rule.value];
  element("method").textContent = rules[rule.value][1];
  element("method").classList.toggle("risk", rule.value === "one-look");
  element("verdict").textContent = run.decision;
  element("verdict").className = run.decision.toLowerCase();
  element("found").textContent = run.regressions.length;
  element("misses").textContent = run.missed.length;
  element("batches").textContent = run.waves.length;
  measure("grade", run.calls, data.full.calls, "grades");
  measure("bill", run.flat_units, data.full.flat_units, "units");
  const totals = {};
  for (const name of names) {
    const status = statusOf(run, name);
    totals[status] = (totals[status] || 0) + 1;
    const tile = element(name);
    tile.className = status;
    tile.title = name + " · " + labels[status];
    tile.setAttribute("aria-label", tile.title);
  }
  element("legend").replaceChildren();
  for (const key of Object.keys(labels)) {
    if (!totals[key] && key !== "flag") continue;
    const entry = document.createElement("span");
    entry.className = key;
    entry.textContent = labels[key] + " " + (totals[key] || 0);
    element("legend").append(entry);
  }
  inspect(selected);
  for (const key of Object.keys(rules)) {
    const row = element("row-" + key);
    const active = key === rule.value;
    row.classList.toggle("active", active);
    row.querySelector("button").setAttribute("aria-pressed", active);
    const r = data[key];
    [r.calls, r.flat_units, r.waves.length, r.regressions.length, r.missed.length]
      .forEach((value, i) => { row.cells[i + 1].textContent = fmt(value); });
  }
  element("batch").textContent = rules[rule.value][0] + " · Grades per batch " + run.waves.map(fmt).join(" + ") + " = " + fmt(run.calls);
}
for (const name of names) {
  const tile = document.createElement("button");
  tile.id = name;
  tile.textContent = name.slice(-2);
  tile.addEventListener("click", () => inspect(name));
  element("grid").append(tile);
}
for (const [key, [title]] of Object.entries(rules)) {
  const row = element("comparison").insertRow();
  row.id = "row-" + key;
  const choose = document.createElement("button");
  choose.textContent = title;
  row.insertCell().append(choose);
  for (const column of ["Grades", "Units", "Batches", "Flagged", "Missed"]) {
    row.insertCell().dataset.label = column;
  }
  row.addEventListener("click", () => {
    rule.value = key;
    render();
  });
}

element("version").textContent = replay.version;
controls.forEach(input => input.addEventListener("change", render));
element("reset").addEventListener("click", () => {
  for (const input of controls) {
    input.selectedIndex = Array.from(input.options).findIndex(o => o.defaultSelected);
  }
  selected = "case-41";
  render();
});
element("export").addEventListener("click", () => {
  const {version, mode, seed, orders, beta, bank} = replay;
  const {observed, ...summary} = scenario()[rule.value];
  const report = {
    product: "FewerEvals", version, synthetic_replay: true, new_requests: 0,
    rule: rule.value, mode, drop: Number(drop.value), seed, orders,
    beta: rule.value === "one-look" ? beta : null,
    first_rate: 1 - Number(discount.value)/100, ...summary,
    full_check: {calls: scenario().full.calls, flat_units: scenario().full.flat_units, regressions: scenario().full.regressions},
    tasks: names.map((name, i) => ({
      task: name, ...bank[name], observed: observed[i][0], observed_failures: observed[i][1],
      status: labels[statusOf(summary, name)]
    }))
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = `fewerevals-${rule.value}-d${drop.value}-discount${discount.value}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
});
render();
