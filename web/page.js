// The demo page. answers.json holds what the agent answered (web/build.py); the visitor's own queries run in queries.js.

const REPO = "https://github.com/youssefmohammedex-code/text-to-sql-agent";
const SLOW = 10_000; // ms before a query is stopped
const main = document.getElementById("main");
const sign = document.getElementById("sign");
const home = document.title;

// ---- small helpers ------------------------------------------------------------------------------------------

/** An element with attributes and children. Text is always added as text, never as HTML. */
function el(tag, attributes = {}, ...children) {
  const svg = ["svg", "path", "rect", "line", "text", "circle", "polyline", "g"].includes(tag);
  const node = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (value == null || value === false) continue;
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.flat(Infinity).filter((child) => child != null && child !== false));
  return node;
}

const isNumber = (value) => typeof value === "number";
function number(value, decimals = 2) {
  if (value === null) return "empty";
  if (!isNumber(value)) return String(value);
  const digits = Number.isInteger(value) ? 0 : decimals;
  return value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** In the visitor's own results a number stays as it is: 2024 may be a year, and 0.000001 is not 0.00. */
const plain = (value) => (value === null ? "empty" : isNumber(value) ? String(Number(value.toPrecision(12))) : value);

// ---- pictures of an answer ----------------------------------------------------------------------------------

/** On the shelf: the shape of the chart, the one value or the first names. */
function preview(turn) {
  if (turn.missing) return el("span", { class: "preview words" }, "No brands here");
  if (turn.chart) {
    const { kind, values } = turn.chart, top = Math.max(...values), n = values.length;
    const picture = el("svg", { viewBox: "0 0 160 74", "aria-hidden": "true" });
    if (kind === "line") {
      picture.append(el("polyline", { points: values.map((v, i) => `${4 + i * 152 / (n - 1)},${70 - 62 * v / top}`).join(" ") }));
    } else {
      values.forEach((v, i) => picture.append(el("rect", { y: i * 72 / n, width: 160 * v / top, height: 72 / n - 2.5 })));
    }
    return el("span", { class: "preview" }, picture);
  }
  if (!turn.rows.length) return el("span", { class: "preview words" }, "Nobody?");
  if (turn.rows.length === 1) {
    const value = turn.rows[0].at(-1);
    return el("span", { class: `preview ${isNumber(value) ? "figure" : "words"}` }, number(value));
  }
  return el("span", { class: "preview names" }, turn.rows.slice(0, 3).map((row) => el("span", {}, row.join(" "))));
}

/** A box that scrolls must be reachable with the keyboard. */
function scrolls(box, name) {
  new ResizeObserver(() => {
    const more = box.scrollHeight > box.clientHeight + 1 || box.scrollWidth > box.clientWidth + 1;
    for (const [key, value] of Object.entries({ tabindex: 0, role: "region", "aria-label": name })) {
      if (more) box.setAttribute(key, value); else box.removeAttribute(key);
    }
  }).observe(box);
  return box;
}

function table(columns, rows, caption, written = number) {
  const numeric = columns.map((_, i) => rows.some((row) => isNumber(row[i])));
  const side = (i) => (numeric[i] ? "number" : null);
  return scrolls(el("div", { class: "table" },
    el("table", {},
      el("caption", { class: "hidden" }, caption),
      el("thead", {}, el("tr", {}, columns.map((c, i) => el("th", { scope: "col", class: side(i) }, c)))),
      el("tbody", {}, rows.map((row) => el("tr", {}, row.map((v, i) => el("td", { class: v === null ? "empty" : side(i) }, written(v)))))))), caption);
}

function bars({ labels, values, value_title }) {
  const top = Math.max(...values);
  return el("figure", { class: "chart" },
    el("figcaption", {}, value_title),
    el("dl", { class: "bars" }, labels.map((label, i) => [
      el("dt", {}, label),
      el("dd", {}, el("span", { class: "bar", style: `width:${Math.max(0, 100 * values[i] / top)}%` }), el("span", {}, number(values[i]))),
    ])));
}

/** Round steps for an axis from zero: 1, 2 or 5 times a power of ten. */
function steps(top) {
  const rough = top / 4, power = 10 ** Math.floor(Math.log10(rough));
  const step = Math.max(1, [1, 2, 5, 10].find((m) => m * power >= rough) * power);
  return Array.from({ length: Math.ceil(top / step) + 1 }, (_, i) => i * step);
}

const MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");
const spoken = (label) => label.replace(/^(\d{4})-(\d\d)$/, (_, year, month) => `${MONTHS[month - 1]} ${year}`);

function line({ labels, values, label_title, value_title }) {
  const ticks = steps(Math.max(...values)), top = ticks.at(-1), height = 270;
  const inside = { left: 44, right: 16, top: 12, bottom: 28 };
  const tip = el("div", { class: "tip", hidden: true });
  const plot = el("div", { class: "plot" });
  const year = labels.every((l) => /^\d{4}-\d\d$/.test(l) && l.slice(0, 4) === labels[0].slice(0, 4)) ? labels[0].slice(0, 4) : null;

  function draw() {
    const width = plot.clientWidth;
    if (!width) return;
    const x = (i) => inside.left + i * (width - inside.left - inside.right) / (labels.length - 1);
    const y = (v) => height - inside.bottom - v / top * (height - inside.top - inside.bottom);
    const every = Math.ceil(labels.length * (year ? 34 : 48) / (width - inside.left));
    const dots = values.map((v, i) => el("circle", { cx: x(i), cy: y(v), r: 4 }));
    const guide = el("line", { class: "guide", y1: inside.top, y2: height - inside.bottom, visibility: "hidden" });
    const picture = el("svg", { width, height, role: "img", "aria-label": `${value_title} by ${label_title.toLowerCase()}, from ${number(values[0])} in ${spoken(labels[0])} to ${number(values.at(-1))} in ${spoken(labels.at(-1))}` },
      ticks.map((t) => el("g", {}, el("line", { class: "grid", x1: inside.left, x2: width - inside.right, y1: y(t), y2: y(t) }),
        el("text", { x: inside.left - 9, y: y(t) + 5, "text-anchor": "end" }, number(t)))),
      labels.map((l, i) => i % every ? null : el("text", { x: x(i), y: height - 6, "text-anchor": "middle" }, year ? spoken(l).slice(0, 3) : l)),
      guide, el("polyline", { points: values.map((v, i) => `${x(i)},${y(v)}`).join(" ") }), dots);
    const point = (event) => {
      const from = picture.getBoundingClientRect().left;
      const i = Math.min(labels.length - 1, Math.max(0, Math.round((event.clientX - from - inside.left) / (x(1) - x(0)))));
      dots.forEach((dot, n) => dot.setAttribute("r", n === i ? 7 : 4));
      guide.setAttribute("x1", x(i));
      guide.setAttribute("x2", x(i));
      guide.setAttribute("visibility", "visible");
      tip.replaceChildren(el("strong", {}, number(values[i])), ` in ${spoken(labels[i])}`);
      tip.hidden = false;
      tip.style.left = `${Math.min(Math.max(0, x(i) - tip.offsetWidth / 2), width - tip.offsetWidth)}px`;
      tip.style.top = `${Math.max(0, y(values[i]) - tip.offsetHeight - 14)}px`;
    };
    const leave = () => {
      tip.hidden = true;
      guide.setAttribute("visibility", "hidden");
      dots.forEach((dot) => dot.setAttribute("r", 4));
    };
    picture.addEventListener("pointermove", point);
    picture.addEventListener("pointerdown", point);
    picture.addEventListener("pointerleave", leave);
    tip.hidden = true;
    plot.replaceChildren(picture, tip);
  }
  new ResizeObserver(draw).observe(plot);
  return el("figure", { class: "chart" }, el("figcaption", {}, year ? `${value_title}, ${year}` : value_title), plot);
}

function result(turn) {
  if (turn.chart) {
    return [turn.chart.kind === "line" ? line(turn.chart) : bars(turn.chart),
      el("details", {}, el("summary", {}, "The same numbers as a table"), table(turn.columns, turn.rows, turn.question))];
  }
  if (turn.rows.length === 1) {
    return el("dl", { class: "ticket" }, turn.rows[0].map((v, i) => [
      el("dt", {}, turn.columns[i]), el("dd", { class: isNumber(v) ? "figure" : "words" }, number(v))]));
  }
  return turn.rows.length ? table(turn.columns, turn.rows, turn.question) : el("p", {}, "The query returned no rows.");
}

// ---- queries --------------------------------------------------------------------------------------------------

const TOKENS = /(--[^\n]*)|('(?:[^']|'')*')|\b(\d+(?:\.\d+)?)\b|\b(SELECT|FROM|WHERE|JOIN|LEFT|INNER|OUTER|CROSS|ON|USING|GROUP|ORDER|BY|HAVING|LIMIT|OFFSET|AS|AND|OR|NOT|IN|IS|NULL|LIKE|BETWEEN|EXISTS|DISTINCT|UNION|ALL|CASE|WHEN|THEN|ELSE|END|WITH|ASC|DESC|CREATE|TABLE|PRIMARY|KEY|REFERENCES|UNIQUE|CHECK|DEFAULT|INTEGER|TEXT|REAL|COUNT|SUM|AVG|MIN|MAX|ROUND)\b/gi;

function code(sql) {
  const box = el("code");
  let at = 0;
  for (const found of sql.matchAll(TOKENS)) {
    const kind = found[1] ? "comment" : found[2] ? "string" : found[3] ? "value" : "word";
    box.append(sql.slice(at, found.index), el("span", { class: kind }, found[0]));
    at = found.index + found[0].length;
  }
  box.append(sql.slice(at));
  return el("pre", {}, box);
}

/** The background thread with the database. Started at the first edit, and again after a query had to be stopped. */
const shop = {
  worker: null, answer: null, last: 0, turn: Promise.resolve(),
  start() {
    if (this.worker) return;
    this.worker = new Worker("queries.js");
    this.opened = new Promise((open, fail) => {
      this.worker.onmessage = ({ data }) => {
        if (data.ready) open();
        else if (data.broken) fail(new Error("broken"));
        else if (data.id === this.last) this.answer?.(data);
      };
      this.worker.onerror = () => fail(new Error("broken"));
    });
    this.opened.catch(() => this.stop());
  },
  stop() {
    this.worker?.terminate();
    this.worker = null;
  },
  /** One query at a time: a second one waits its turn. Aborting the signal stops a query that is still running. */
  run(sql, signal) {
    const reply = this.turn.then(() => (signal.aborted ? {} : this.ask(sql, signal)));
    this.turn = reply;
    return reply;
  },
  async ask(sql, signal) {
    this.start();
    try {
      await this.opened;
    } catch {
      return { error: "The database could not be loaded. Check your connection and try again." };
    }
    if (signal.aborted) return {};
    return new Promise((done) => {
      const end = (reply) => {
        clearTimeout(timer);
        signal.removeEventListener("abort", leave);
        this.answer = null;
        done(reply);
      };
      const leave = () => { this.stop(); end({}); };
      const timer = setTimeout(() => {
        this.stop();
        end({ error: `The query took longer than ${SLOW / 1000} seconds and was stopped.` });
      }, SLOW);
      signal.addEventListener("abort", leave);
      this.answer = end;
      this.worker.postMessage({ id: ++this.last, sql });
    });
  },
};

function said(error) {
  if (/readonly|query_only/.test(error)) return "This copy of the shop is read-only, so only SELECT queries work here.";
  return /[.!]$/.test(error) ? error : `SQLite says: ${error}`;
}

const editors = new Set(); // what to abort when the visitor leaves

/** A query with a button that turns it into an editor. */
function query(sql) {
  const box = el("div", { class: "query" });
  const show = () => {
    const edit = el("button", { type: "button", class: "quiet", onclick: () => { write(); box.querySelector("textarea").focus(); } }, "Change it and run it");
    box.replaceChildren(code(sql), edit);
    return edit;
  };
  function write() {
    shop.start();
    const open = new AbortController();
    editors.add(open);
    const text = el("textarea", { "aria-label": "The query", spellcheck: "false", autocapitalize: "off", autocomplete: "off" });
    text.value = sql;
    const fit = () => { text.style.height = "auto"; text.style.height = `${text.scrollHeight + 4}px`; };
    const out = el("div", { class: "found", "aria-live": "polite" });
    const go = el("button", { type: "submit", class: "main" }, "Run");
    const form = el("form", {
      onsubmit: async (event) => {
        event.preventDefault();
        if (go.disabled) return;
        if (!text.value.trim()) { out.replaceChildren(el("p", {}, "Write a query first.")); return; }
        go.disabled = true;
        go.textContent = "Running";
        const reply = await shop.run(text.value, open.signal);
        if (open.signal.aborted) return;
        go.disabled = false;
        go.textContent = "Run";
        if (reply.error) out.replaceChildren(el("p", { class: "problem" }, said(reply.error)));
        else if (!reply.rows.length) out.replaceChildren(el("p", {}, "It ran, but found no rows."));
        else {
          const count = reply.more ? `The first ${reply.rows.length} rows` : reply.rows.length === 1 ? "1 row" : `${reply.rows.length} rows`;
          out.replaceChildren(el("p", {}, count), table(reply.columns, reply.rows, "Result of your query", plain));
        }
      },
    }, text, el("div", { class: "actions" }, go, el("button", { type: "button", class: "quiet", onclick: () => { open.abort(); editors.delete(open); show().focus(); } }, "Put the original back")), out);
    text.addEventListener("input", fit);
    text.addEventListener("keydown", (event) => { if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) form.requestSubmit(); });
    box.replaceChildren(form);
    fit();
  }
  show();
  return box;
}

// ---- the two views ----------------------------------------------------------------------------------------------

const link = (href, text) => el("a", { href }, text);

function showQuestions({ conversations, tables }) {
  document.title = home;
  sign.replaceChildren(
    el("h1", {}, "Ask a shop’s database in plain English"),
    el("p", {}, "Pick a question about a made-up shop with 220 customers and 1,600 orders. A small language model turned it into SQL, and tried again when the query failed. You can change its queries and run them yourself."));
  const groups = [...new Set(conversations.map((c) => c.group))];
  main.replaceChildren(
    ...groups.map((group) => el("section", { class: "shelf", "aria-label": group },
      el("ul", {}, conversations.map((c, n) => c.group !== group ? null : el("li", {},
        preview(c.turns[0]),
        el("a", { href: `#${n + 1}` }, c.label),
        el("p", {}, c.why)))),
      el("h2", {}, el("span", {}, group)))),
    el("section", { class: "about" },
      el("div", {},
        el("p", {}, el("strong", {}, "Is the model running here? "), "No. It runs on a laptop, where its replies were recorded. The questions were picked to show its range, mistakes included. In tests with single questions it hadn’t seen, ", link(`${REPO}#results`, "it got 54 to 80% right"), "."),
        el("p", {}, el("strong", {}, "Want to ask your own? "), link(`${REPO}#quick-start`, "Install it"), " and point it at your own data, or ", link(REPO, "read the code on GitHub"), ".")),
      el("details", {}, el("summary", {}, "See the shop’s tables"), scrolls(code(tables), "The shop’s tables"))));
}

function showTurn(turn, level) {
  const gaveUp = turn.missing, repaired = turn.failed.length > 0;
  return el("div", { class: "turn" },
    el("div", { class: "answer" },
      turn.rewritten && el("p", { class: "aside" }, `It first rewrote the question as: ${turn.rewritten}`),
      turn.referent && el("p", { class: "aside" }, `It took this from the answer above: ${turn.referent}`),
      el("p", { class: "said" }, gaveUp ? `It says the database can’t answer this: ${turn.missing}` : turn.answer),
      !turn.right && [el("p", { class: "verdict wrong" }, "This answer is wrong. Here is what a query that works finds:"),
        table(turn.works.columns, turn.works.rows, "The right answer")],
      turn.note && el("p", { class: "verdict" }, turn.note),
      turn.right && !gaveUp && result(turn),
      el("p", { class: "aside" }, `This took the model ${Math.round(turn.seconds)} seconds on a laptop.`)),
    el("div", { class: "work" },
      turn.failed.map((attempt, i) => [
        el(level, {}, i ? "Its next try" : "Its first query"), code(attempt.sql),
        el("p", { class: "back" }, "Sent back: ", el("code", {}, attempt.error))]),
      el(level, {}, gaveUp ? "The query it wrote anyway" : repaired ? "The query that worked" : "The query it wrote"),
      !turn.right && !turn.rows.length && el("p", {}, "It ran, but returned no rows."),
      query(turn.sql),
      !turn.right && [el(level, {}, "A query that works"), query(turn.works.sql)]));
}

function showAnswers({ conversations }, chosen) {
  const { turns } = conversations[chosen];
  document.title = `${turns[0].question} | Ask a shop's database`;
  const heading = el("h1", { class: "asked", tabindex: -1 }, turns[0].question);
  sign.replaceChildren(el("a", { class: "all", href: "#" }, "All questions"), heading);
  const onward = el("section", { class: "onward" });
  const offer = (shown) => {
    if (shown < turns.length) {
      onward.replaceChildren(el("h2", {}, "Ask a follow-up"), el("button", {
        type: "button", class: "main", onclick: () => {
          const asked = el("h2", { class: "asked", tabindex: -1 }, turns[shown].question);
          onward.before(el("section", { class: "next" }, asked, showTurn(turns[shown], "h3")));
          offer(shown + 1);
          asked.focus({ preventScroll: true });
          asked.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
        },
      }, turns[shown].question));
    } else {
      const following = (chosen + 1) % conversations.length;
      onward.replaceChildren(el("h2", {}, "Try another question"), el("a", { class: "main", href: `#${following + 1}` }, conversations[following].label));
    }
  };
  main.replaceChildren(el("section", {}, showTurn(turns[0], "h2")), onward);
  offer(1);
  return heading;
}

// ---- start --------------------------------------------------------------------------------------------------------

let data, cameFrom = null;
const places = new Map(); // how far down each view was, for the back button

function show(event) {
  editors.forEach((open) => open.abort());
  editors.clear();
  const chosen = Number(location.hash.slice(1)) - 1;
  const heading = data.conversations[chosen] ? showAnswers(data, chosen) : showQuestions(data);
  if (!event) return;
  if (heading) {
    scrollTo(0, 0);
    heading.focus({ preventScroll: true });
    cameFrom = chosen;
  } else {
    scrollTo(0, places.get("questions") ?? 0);
    main.querySelector(`a[href="#${cameFrom + 1}"]`)?.focus({ preventScroll: true });
  }
}

try {
  const reply = await fetch("answers.json");
  if (!reply.ok) throw new Error(`answers.json: ${reply.status}`);
  data = await reply.json();
  history.scrollRestoration = "manual";
  main.addEventListener("click", (event) => {
    if (event.target.closest(".shelf a")) places.set("questions", scrollY);
  });
  addEventListener("hashchange", show);
  show();
} catch (error) {
  console.error(error);
  main.replaceChildren(el("p", { class: "failed" }, "The questions could not be loaded. Reload the page to try again, or ", link(REPO, "see the project on GitHub"), "."));
}
