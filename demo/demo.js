"use strict";

const element = id => document.getElementById(id);
const rules = {
  adaptive: {
    group: "exact",
    en: ["Adaptive", "Use the results so far to choose the next batch size. Stop each task once its outcome is certain."],
    ru: ["Адаптивный", "Размер следующего пакета зависит от предыдущих результатов. Проверка задачи заканчивается, как только исход однозначен."]
  },
  static: {
    group: "exact",
    en: ["Static", "Set batch sizes in advance. Stop each task once its outcome is certain."],
    ru: ["Фиксированные пакеты", "Размеры пакетов известны заранее. Проверка задачи заканчивается, как только исход однозначен."]
  },
  minimax: {
    group: "exact",
    en: ["Minimax", "Limit the worst extra cost of waiting for a batch to finish, without forecasting task difficulty."],
    ru: ["Минимакс", "Метод ограничивает максимальную переплату за лишние оценки внутри пакета. Прогноз сложности задач не нужен."]
  },
  full: {
    group: "exact",
    en: ["Full check", "Read every candidate grade in a single batch. This gives the reference list of regressions."],
    ru: ["Полная проверка", "Все ответы новой модели оцениваются за один раз. Так мы получаем эталонный список регрессий."]
  },
  "one-look": {
    group: "one",
    en: ["One look", "Exclude some tasks statistically after the first batch. Resolve the others exactly."],
    ru: ["Одна проверка риска", "После первого пакета метод может исключить часть задач по статистическому критерию. Для остальных он даёт точный ответ."]
  },
  fixed: {
    group: "uncapped",
    en: ["Fixed Bonferroni", "Divide the risk allowance equally among all 42 tasks. Each task keeps its own fixed cutoff."],
    ru: ["Поправка Бонферрони", "Допустимый риск делится поровну между всеми 42 задачами. Порог исключения задачи остаётся постоянным."]
  },
  hochberg: {
    group: "uncapped",
    en: ["Hochberg", "Each confirmed regression tightens the cutoff for exclusion. A paused task may need more grades."],
    ru: ["Метод Хохберга", "Каждая подтверждённая регрессия ужесточает критерий исключения. Иногда приходится возобновлять проверку отложенных задач."]
  },
  "cal-hochberg": {
    group: "uncapped",
    en: ["Calibrated Hochberg", "Calibrate each task’s score using the possible outcomes at the loss threshold, then apply Hochberg."],
    ru: ["Хохберг с калибровкой", "Перед применением метода Хохберга балл каждой задачи пересчитывается с учётом возможных исходов на границе регрессии."]
  },
  pooled: {
    group: "uncapped",
    en: ["Pooled", "At the current task’s score, add the boundary probabilities for that task and all confirmed regressions."],
    ru: ["Сумма вероятностей", "Метод суммирует вероятности получить такой же или меньший балл на границе регрессии для текущей задачи и уже подтверждённых регрессий."]
  },
  "cal-pooled": {
    group: "uncapped",
    en: ["Calibrated pooled", "Calibrate each task’s score at the loss threshold, then pool probabilities on the new scale."],
    ru: ["Сумма с калибровкой", "Сначала метод калибрует баллы задач на границе регрессии, затем суммирует вероятности на новой шкале."]
  }
};
const labels = {
  en: {clear: "Below threshold", flag: "Flagged", excluded: "Excluded", missed: "Missed"},
  ru: {clear: "Ниже порога", flag: "Регрессия", excluded: "Исключена", missed: "Пропущена"}
};
const names = Object.keys(replay.bank);
const controls = ["rule", "drop", "discount"].map(element);
const [rule, drop, discount] = controls;
let selected = "case-41";

const storageKey = "fewerevals-demo-language";
const languages = ["en", "ru"];
function initialLanguage() {
  const requested = new URL(location.href).searchParams.get("lang");
  if (languages.includes(requested)) return requested;
  try {
    const saved = localStorage.getItem(storageKey);
    if (languages.includes(saved)) return saved;
  } catch { /* Storage is optional in private browsers. */ }
  for (const locale of navigator.languages || [navigator.language]) {
    const code = locale.toLowerCase().split("-")[0];
    if (languages.includes(code)) return code;
  }
  return "en";
}

let lang, numbers, percentages;
const errorCount = new Intl.PluralRules("ru");
const fmt = value => numbers.format(value);
const taskName = name => lang === "ru" ? "Задача " + Number(name.slice(-2)) : name;
const translations = Array.from(document.querySelectorAll("[data-ru]"), node => {
  const attr = ["aria-label", "content", "label"].find(key => node.hasAttribute(key));
  return {node, attr, en: attr ? node.getAttribute(attr) : node.textContent};
});

function setLanguage(code) {
  lang = code;
  document.documentElement.lang = lang;
  numbers = new Intl.NumberFormat(lang, {maximumFractionDigits: 2});
  percentages = new Intl.NumberFormat(lang, {style: "percent", minimumFractionDigits: 1});
  for (const {node, attr, en} of translations) {
    const text = lang === "ru" ? node.dataset.ru : en;
    if (attr) node.setAttribute(attr, text);
    else node.textContent = text;
  }
  for (const language of languages) {
    element("lang-" + language).setAttribute("aria-pressed", language === lang);
  }
  const columns = lang === "ru"
    ? ["Оценок", "Цена", "Пакетов", "Найдено", "Пропуск"]
    : ["Grades", "Units", "Batches", "Flagged", "Missed"];
  for (const option of rule.options) {
    const row = element("row-" + option.value);
    const title = rules[option.value][lang][0];
    option.textContent = title;
    row.querySelector("button").textContent = title;
    columns.forEach((column, i) => { row.cells[i + 1].dataset.label = column; });
  }
  element("exportStatus").textContent = "";
  render();
}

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
  element("task").textContent = taskName(name);
  element("status").className = status;
  element("status").textContent = labels[lang][status];
  element("detail").textContent = lang === "ru"
    ? `Верных ответов при полной проверке было ${old}/${trials}, стало ${candidate}/${trials}.`
    : `Full check · Baseline ${old}/${trials} → Candidate ${candidate}/${trials} wins`;
  const losses = failures === 1 ? "failure" : "failures";
  const observed = {
    one: `Найдена ${failures} ошибка`, few: `Найдено ${failures} ошибки`, many: `Найдено ${failures} ошибок`
  };
  element("evidence").textContent = lang === "ru"
    ? `Проверено ${read} из ${trials}. ${observed[errorCount.select(failures)]} при пороге ${drop.value}.`
    : `${rules[rule.value].en[0]} saw ${failures} ${losses} in ${read} ${read === 1 ? "grade" : "grades"}. The cutoff is ${drop.value}.`;
}

function measure(id, actual, full, unit) {
  const ratio = actual / full;
  const delta = percentages.format(Math.abs(1 - ratio));
  if (lang === "ru") {
    element(id + "Delta").textContent = ratio === 1
      ? "Без изменений" : (ratio > 1 ? "Больше на " : "Меньше на ") + delta;
    element(id + "Total").textContent = `${fmt(actual)} вместо ${fmt(full)} при полной проверке`;
  } else {
    element(id + "Delta").textContent = ratio === 1
      ? "Same as full" : delta + " " + (ratio > 1 ? "more" : id === "grade" ? "fewer" : "less");
    element(id + "Total").textContent = `${fmt(actual)} ${unit} vs ${fmt(full)} for a full check`;
  }
  const bar = element(id === "grade" ? "grades" : "bill");
  bar.max = Math.max(actual, full);
  bar.value = actual;
  bar.classList.toggle("higher", ratio > 1);
  bar.setAttribute("aria-valuetext", element(id + "Total").textContent);
}

function render() {
  const data = scenario();
  const run = data[rule.value];
  const method = rules[rule.value];
  const ru = lang === "ru";
  const terms = {
    exact: ru ? "Точный метод · до 5 пакетов." : "Exact · up to 5 batches.",
    one: ru ? "Допустимый риск пропуска 1% · до 5 пакетов." : "Nominal miss risk 1% · up to 5 batches.",
    uncapped: ru ? "Допустимый риск пропуска 1% · без лимита пакетов." : "Nominal miss risk 1% · no batch limit."
  };
  const full = ru ? "Точный метод · один пакет." : "Exact · one batch.";
  element("terms").textContent = rule.value === "full" ? full : terms[method.group];
  const caveat = ru ? " По одному прогону риск не оценить." : " A single replay cannot measure the risk.";
  element("description").textContent = method[lang][1] + (method.group === "exact" ? "" : caveat);
  element("method").classList.toggle("risk", method.group !== "exact");
  element("verdict").textContent = ru ? (run.decision === "PASS" ? "Пройдена" : "Не пройдена") : run.decision;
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
    tile.title = taskName(name) + " · " + labels[lang][status];
    tile.setAttribute("aria-label", tile.title);
  }
  element("legend").replaceChildren();
  for (const key of Object.keys(labels[lang])) {
    if (!totals[key] && key !== "flag") continue;
    const entry = document.createElement("span");
    entry.className = key;
    entry.textContent = labels[lang][key] + " · " + (totals[key] || 0);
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
  const waveLabel = ru ? "Оценок по пакетам" : "Grades per batch";
  element("batch").textContent = method[lang][0] + " · " + waveLabel + " " + run.waves.map(fmt).join(" + ") + " = " + fmt(run.calls);
}

for (const name of names) {
  const tile = document.createElement("button");
  tile.id = name;
  tile.textContent = name.slice(-2);
  tile.addEventListener("click", () => inspect(name));
  element("grid").append(tile);
}
for (const [key, method] of Object.entries(rules)) {
  const active = key === "adaptive";
  element(method.group).append(new Option(method.en[0], key, active, active));
  const row = element("comparison").insertRow();
  row.id = "row-" + key;
  row.insertCell().append(document.createElement("button"));
  for (let i = 0; i < 5; i++) row.insertCell();
  row.addEventListener("click", () => {
    rule.value = key;
    render();
  });
}

element("version").textContent = replay.version;
controls.forEach(input => input.addEventListener("change", render));
for (const code of languages) {
  element("lang-" + code).addEventListener("click", () => {
    setLanguage(code);
    try { localStorage.setItem(storageKey, code); } catch { /* Storage is optional. */ }
    const url = new URL(location.href);
    url.searchParams.set("lang", code);
    try { history.replaceState(null, "", url); } catch { /* Local files may block this. */ }
  });
}
element("reset").addEventListener("click", () => {
  for (const input of controls) {
    input.selectedIndex = Array.from(input.options).findIndex(o => o.defaultSelected);
  }
  selected = "case-41";
  render();
});

let statusTimer;
element("export").addEventListener("click", () => {
  const {version, mode, seed, orders, beta, bank} = replay;
  const {observed, ...summary} = scenario()[rule.value];
  const group = rules[rule.value].group;
  const report = {
    product: "FewerEvals", version, synthetic_replay: true, new_requests: 0,
    rule: rule.value, mode, drop: Number(drop.value), seed, orders: group === "uncapped" ? null : orders,
    beta: group === "exact" ? null : beta,
    first_rate: 1 - Number(discount.value)/100, ...summary,
    full_check: {calls: scenario().full.calls, flat_units: scenario().full.flat_units, regressions: scenario().full.regressions},
    tasks: names.map((name, i) => ({
      task: name, ...bank[name], observed: observed[i][0], observed_failures: observed[i][1],
      status: labels.en[statusOf(summary, name)]
    }))
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = `fewerevals-${rule.value}-d${drop.value}-discount${discount.value}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
  element("exportStatus").textContent = lang === "ru" ? "JSON готов" : "JSON ready";
  clearTimeout(statusTimer);
  statusTimer = setTimeout(() => { element("exportStatus").textContent = ""; }, 2500);
});
setLanguage(initialLanguage());
