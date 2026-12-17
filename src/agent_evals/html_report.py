"""Single-file HTML report with a trajectory viewer.

The page is self-contained: no CDN, no external font, no network request, so it
can be attached to a CI run or published as a static page. Run data is embedded
as JSON and rendered with ``textContent`` only, because trajectories contain
model output and tool results that must never be interpreted as markup.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent_evals.report import task_rows
from agent_evals.store import RunMeta, TrialResult, read_trajectory, trajectory_path
from agent_evals.summary import Summary
from agent_evals.taxonomy import DESCRIPTIONS

MAX_FIELD_CHARS = 4000
MAX_EVENTS_PER_TRIAL = 400


def _clip(value: str | None) -> str | None:
    if value is None or len(value) <= MAX_FIELD_CHARS:
        return value
    return value[:MAX_FIELD_CHARS] + f"\n[truncated {len(value) - MAX_FIELD_CHARS} characters]"


def _trial_payload(run_dir: Path, result: TrialResult) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "trial": result.trial,
        "passed": result.passed,
        "score": result.score,
        "stop_reason": result.stop_reason,
        "latency_ms": result.latency_ms,
        "steps": result.steps,
        "cost_usd": result.usage.cost_usd,
        "tokens": result.usage.input_tokens + result.usage.output_tokens,
        "error": result.error,
        "failure_label": result.failure_label,
        "details": _clip(json.dumps(result.details, indent=2, default=str)),
        "final_output": "",
        "events": [],
        "events_omitted": 0,
    }
    path = trajectory_path(run_dir, result.task_id, result.trial)
    if not path.is_file():
        return payload
    trajectory = read_trajectory(path)
    payload["final_output"] = _clip(trajectory.final_output) or ""
    payload["events_omitted"] = max(0, len(trajectory.events) - MAX_EVENTS_PER_TRIAL)
    for event in trajectory.events[:MAX_EVENTS_PER_TRIAL]:
        entry = event.model_dump(mode="json", exclude_none=True)
        for key in ("result", "content"):
            if key in entry:
                entry[key] = _clip(entry[key])
        if "arguments" in entry:
            entry["arguments"] = _clip(json.dumps(entry["arguments"], indent=2, default=str))
        payload["events"].append(entry)
    return payload


def build_payload(
    run_dir: Path, meta: RunMeta, results: Sequence[TrialResult], summary: Summary
) -> dict[str, Any]:
    trials: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        trials.setdefault(result.task_id, []).append(_trial_payload(run_dir, result))
    return {
        "run": meta.model_dump(mode="json"),
        "summary": summary.model_dump(mode="json"),
        "tasks": task_rows(results),
        "trials": trials,
        "labels": dict(DESCRIPTIONS),
    }


def embed_json(payload: Any) -> str:
    """Serialise for a ``<script type="application/json">`` block without any way to close it."""
    text = json.dumps(payload, ensure_ascii=False, default=str)
    return (
        text.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace(chr(0x2028), "\\u2028")
        .replace(chr(0x2029), "\\u2029")
    )


def render_html(
    run_dir: Path, meta: RunMeta, results: Sequence[TrialResult], summary: Summary
) -> str:
    payload = build_payload(run_dir, meta, results, summary)
    return _TEMPLATE.replace("__TITLE__", _escape(f"Evaluation report: {summary.run_id}")).replace(
        "__DATA__", embed_json(payload)
    )


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  --bg: #fbfaf8; --panel: #ffffff; --ink: #1d1c1a; --muted: #6b6862; --line: #e4e1db;
  --pass: #1f7a4d; --pass-bg: #e3f3ea; --fail: #b3362b; --fail-bg: #fbe6e3; --accent: #2f5aa8;
  --code: #f3f1ed;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #161615; --panel: #1f1f1d; --ink: #ecebe7; --muted: #a09d96; --line: #34332f;
    --pass: #63c794; --pass-bg: #1d3528; --fail: #f08a7f; --fail-bg: #3d211e; --accent: #8fb0ee;
    --code: #262624;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 28px 20px 60px; }
h1 { font-size: 22px; margin: 0 0 4px; overflow-wrap: anywhere; }
h2 { font-size: 15px; margin: 30px 0 10px; letter-spacing: .02em; }
.meta { color: var(--muted); margin: 0; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px;
  margin-top: 20px; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px; }
.card .label { color: var(--muted); font-size: 12px; }
.card .value { font-size: 24px; font-weight: 600; font-variant-numeric: tabular-nums; }
.card .ci { color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
table { width: 100%; border-collapse: collapse; background: var(--panel);
  border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line);
  font-variant-numeric: tabular-nums; }
th { font-size: 12px; color: var(--muted); font-weight: 600; }
tr:last-child td { border-bottom: 0; }
tbody tr.clickable { cursor: pointer; }
tbody tr.clickable:hover, tbody tr.selected { background: var(--code); }
.pill { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 12px;
  font-weight: 600; }
.pill.pass { background: var(--pass-bg); color: var(--pass); }
.pill.fail { background: var(--fail-bg); color: var(--fail); }
.pill.mixed { background: var(--code); color: var(--ink); }
.track { background: var(--code); border-radius: 4px; height: 10px; min-width: 120px; }
.track > div { background: var(--accent); height: 10px; border-radius: 4px; }
.controls { display: flex; gap: 10px; align-items: center; margin-bottom: 10px; flex-wrap: wrap; }
input[type=search], select { font: inherit; color: inherit; background: var(--panel);
  border: 1px solid var(--line); border-radius: 6px; padding: 6px 9px; }
button { font: inherit; color: inherit; background: var(--panel); border: 1px solid var(--line);
  border-radius: 6px; padding: 5px 10px; cursor: pointer; }
button[aria-pressed=true] { border-color: var(--accent); color: var(--accent); font-weight: 600; }
button:focus-visible, input:focus-visible, select:focus-visible, tr:focus-visible {
  outline: 2px solid var(--accent); outline-offset: 1px; }
#viewer { background: var(--panel); border: 1px solid var(--line); border-radius: 8px;
  padding: 16px; margin-top: 14px; }
#viewer h3 { margin: 0 0 8px; font-size: 15px; overflow-wrap: anywhere; }
.trials { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 12px; }
.event { border-left: 3px solid var(--line); padding: 6px 0 6px 12px; margin: 8px 0; }
.event.model_call { border-color: var(--accent); }
.event.tool_call { border-color: var(--pass); }
.event.tool_call.err, .event.error { border-color: var(--fail); }
.event .head { display: flex; gap: 10px; flex-wrap: wrap; align-items: baseline; }
.event .kind { font-weight: 600; }
.event .small { color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
pre { background: var(--code); border-radius: 6px; padding: 9px 11px; margin: 6px 0 0;
  overflow-x: auto; white-space: pre-wrap; overflow-wrap: anywhere;
  font: 12px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace; max-height: 340px; }
.empty { color: var(--muted); }
.kv { color: var(--muted); font-size: 13px; margin: 2px 0; }
</style>
</head>
<body>
<main>
  <h1 id="title"></h1>
  <p class="meta" id="meta"></p>
  <div class="cards" id="cards"></div>
  <h2>Success rate by category</h2>
  <table id="categories"></table>
  <h2>Failure taxonomy</h2>
  <div id="taxonomy"></div>
  <h2>Tasks and trajectories</h2>
  <div class="controls">
    <input type="search" id="search" placeholder="Filter tasks" aria-label="Filter tasks">
    <select id="status" aria-label="Filter by outcome">
      <option value="all">All tasks</option>
      <option value="failing">With a failed trial</option>
      <option value="passing">All trials passed</option>
    </select>
    <span class="meta" id="count"></span>
  </div>
  <table id="tasks"></table>
  <div id="viewer" hidden></div>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const S = DATA.summary, M = S.metrics;

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child !== null && child !== undefined) {
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
  }
  return node;
}
const pct = (x) => (x * 100).toFixed(1) + "%";
const fixed = (x, d) => Number(x).toFixed(d);
function row(cells, tag) {
  return el("tr", {}, ...cells.map((c) => el(tag || "td", {}, c)));
}

document.getElementById("title").textContent = "Evaluation report: " + S.run_id;
document.getElementById("meta").textContent =
  "Suite " + S.suite + " (" + S.tasks + " tasks x " + S.trials + " trials) | agent " + S.agent +
  " | model " + (S.model || "none reported") + " | seed " + DATA.run.seed +
  " | " + S.counts.completed + " of " + S.counts.expected + " trials, " + S.counts.passed +
  " passed, " + S.counts.errored + " errored" +
  (S.unpriced_models.length ? " | unpriced models: " + S.unpriced_models.join(", ") : "");

function card(label, value, ci) {
  return el("div", {class: "card"}, el("div", {class: "label", text: label}),
    el("div", {class: "value", text: value}), el("div", {class: "ci", text: ci}));
}
const cards = document.getElementById("cards");
cards.append(
  card("Success rate", pct(M.success_rate.mean),
    "95% CI " + pct(M.success_rate.ci_low) + " to " + pct(M.success_rate.ci_high) +
    " (n=" + M.success_rate.n + ")"),
  card("Cost per success", M.cost_per_success_usd.n ? "$" + fixed(M.cost_per_success_usd.mean, 4) : "n/a",
    M.cost_per_success_usd.n ? "95% CI $" + fixed(M.cost_per_success_usd.ci_low, 4) + " to $" +
      fixed(M.cost_per_success_usd.ci_high, 4) : "no successful trial"),
  card("Steps per task", fixed(M.steps_per_task.mean, 2),
    "95% CI " + fixed(M.steps_per_task.ci_low, 2) + " to " + fixed(M.steps_per_task.ci_high, 2)),
  card("Tool-call error rate", pct(M.tool_error_rate.mean),
    "95% CI " + pct(M.tool_error_rate.ci_low) + " to " + pct(M.tool_error_rate.ci_high) +
    " (n=" + M.tool_error_rate.n + ")"),
  card("Latency p50", fixed(M.latency_ms.p50, 1) + " ms",
    "p90 " + fixed(M.latency_ms.p90, 1) + " ms, p99 " + fixed(M.latency_ms.p99, 1) + " ms"));
for (const [name, metric] of Object.entries(S.extra_metrics)) {
  cards.append(card(name, fixed(metric.mean, 3),
    "95% CI " + fixed(metric.ci_low, 3) + " to " + fixed(metric.ci_high, 3) + " (n=" + metric.n + ")"));
}

const categories = document.getElementById("categories");
categories.append(el("thead", {}, row(["Category", "Success rate", "95% interval", "Trials"], "th")));
const categoryBody = el("tbody");
for (const [name, entry] of Object.entries(S.by_category)) {
  const r = entry.success_rate;
  categoryBody.append(row([name, pct(r.mean), pct(r.ci_low) + " to " + pct(r.ci_high), r.n]));
}
categories.append(categoryBody);

const taxonomy = document.getElementById("taxonomy");
const failures = Object.entries(S.failure_taxonomy);
if (!failures.length) {
  taxonomy.append(el("p", {class: "empty", text: "No failed trials."}));
} else {
  const total = failures.reduce((sum, [, count]) => sum + count, 0);
  const table = el("table");
  table.append(el("thead", {}, row(["Label", "Trials", "Share", "", "Meaning"], "th")));
  const body = el("tbody");
  for (const [label, count] of failures) {
    const track = el("div", {class: "track"}, el("div", {style: "width:" + (count / total * 100) + "%"}));
    body.append(row([label, count, pct(count / total), track, DATA.labels[label] || ""]));
  }
  table.append(body);
  taxonomy.append(table);
}

const tasksTable = document.getElementById("tasks");
tasksTable.append(el("thead", {}, row(
  ["Task", "Category", "Passed", "Mean score", "Mean steps", "Mean latency (ms)", "Failure labels"], "th")));
const tasksBody = el("tbody");
tasksTable.append(tasksBody);
const viewer = document.getElementById("viewer");
let selectedTask = null;

function outcomePill(passed, trials) {
  const kind = passed === trials ? "pass" : passed === 0 ? "fail" : "mixed";
  return el("span", {class: "pill " + kind, text: passed + "/" + trials});
}

function renderTasks() {
  const query = document.getElementById("search").value.trim().toLowerCase();
  const status = document.getElementById("status").value;
  tasksBody.replaceChildren();
  let shown = 0;
  for (const task of DATA.tasks) {
    const text = (task.task_id + " " + task.category + " " + task.labels.join(" ")).toLowerCase();
    if (query && !text.includes(query)) continue;
    if (status === "failing" && task.passed === task.trials) continue;
    if (status === "passing" && task.passed !== task.trials) continue;
    shown += 1;
    const tr = row([task.task_id, task.category, outcomePill(task.passed, task.trials),
      fixed(task.score, 2), fixed(task.steps, 1), fixed(task.latency_ms, 1), task.labels.join(", ")]);
    tr.className = "clickable" + (task.task_id === selectedTask ? " selected" : "");
    tr.tabIndex = 0;
    const open = () => { selectedTask = task.task_id; renderTasks(); showTask(task.task_id, 0); };
    tr.addEventListener("click", open);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
    tasksBody.append(tr);
  }
  document.getElementById("count").textContent = shown + " of " + DATA.tasks.length + " tasks";
}

function block(label, text) {
  if (text === undefined || text === null || text === "") return null;
  return el("div", {}, el("div", {class: "small", text: label}), el("pre", {text: text}));
}

function renderEvent(event) {
  const classes = "event " + event.kind + (event.is_error ? " err" : "");
  const title = event.kind === "tool_call" ? "tool_call: " + (event.tool || "?")
    : event.kind === "model_call" ? "model_call: " + (event.model || "?")
    : event.kind + (event.role ? ": " + event.role : "");
  const facts = ["step " + event.step, fixed(event.latency_ms || 0, 1) + " ms"];
  if (event.usage) facts.push(event.usage.input_tokens + " in / " + event.usage.output_tokens + " out tokens");
  if (event.is_error) facts.push("error");
  if (event.span_id) facts.push("span " + event.span_id + (event.parent_span_id ? " < " + event.parent_span_id : ""));
  return el("div", {class: classes},
    el("div", {class: "head"}, el("span", {class: "kind", text: title}),
      el("span", {class: "small", text: facts.join(" | ")})),
    block("arguments", event.arguments), block("result", event.result), block("content", event.content));
}

function showTask(taskId, index) {
  const trials = DATA.trials[taskId] || [];
  const trial = trials[index];
  viewer.hidden = false;
  viewer.replaceChildren(el("h3", {text: taskId}));
  const buttons = el("div", {class: "trials"});
  trials.forEach((t, i) => {
    buttons.append(el("button", {
      "aria-pressed": String(i === index),
      text: "Trial " + t.trial + (t.passed ? " (pass)" : " (fail)"),
      onclick: () => showTask(taskId, i),
    }));
  });
  viewer.append(buttons);
  if (!trial) { viewer.append(el("p", {class: "empty", text: "No trial recorded."})); return; }
  // Element.append renders a bare null as the text "null", so absent parts are filtered out.
  viewer.append(...[
    el("p", {class: "kv", text: "Outcome: " + (trial.passed ? "pass" : "fail") + " | score " +
      fixed(trial.score, 2) + " | stop reason " + trial.stop_reason + " | " + trial.steps + " steps | " +
      fixed(trial.latency_ms, 1) + " ms | " + trial.tokens + " tokens | $" + fixed(trial.cost_usd, 4)}),
    trial.failure_label ? el("p", {class: "kv", text: "Failure label: " + trial.failure_label +
      " (" + (DATA.labels[trial.failure_label] || "") + ")"}) : null,
    trial.error ? el("p", {class: "kv", text: "Error: " + trial.error}) : null,
    block("final output", trial.final_output), block("grader details", trial.details),
  ].filter(Boolean));
  if (!trial.events.length) viewer.append(el("p", {class: "empty", text: "The trajectory has no events."}));
  for (const event of trial.events) viewer.append(renderEvent(event));
  if (trial.events_omitted) {
    viewer.append(el("p", {class: "empty", text: trial.events_omitted + " further events omitted from this report."}));
  }
  viewer.scrollIntoView({block: "nearest"});
}

document.getElementById("search").addEventListener("input", renderTasks);
document.getElementById("status").addEventListener("change", renderTasks);
renderTasks();
</script>
</body>
</html>
"""
