"use strict";

const get = (id) => document.getElementById(id);
const form = get("decision-form");
const requestText = get("request-text");
const evidenceText = get("evidence-text");
const threshold = get("threshold");
const submitButton = get("submit-button");
const errorMessage = get("form-error");
const routeBadge = get("route-badge");
const resultContent = get("result-content");
const resultEmpty = get("result-empty");
const runStatus = get("run-status");
const moneyEvidence = "EXP-720 | reimbursed=240 USD\nEXP-721 | reimbursed=220 USD";
const presets = {
  local: { kind: "choice", text: "Please show my current account balance.", threshold: 0.8 },
  low: { kind: "choice", text: "Draft onboarding materials.", threshold: 0.8 },
  supported: {
    kind: "verify",
    text: "Expense report EXP-720 reimbursed 240 USD.",
    evidence: moneyEvidence,
    threshold: 1,
  },
  unsupported: {
    kind: "verify",
    text: "Expense report EXP-720 reimbursed 220 USD.",
    evidence: moneyEvidence,
    threshold: 1,
  },
};
const labelText = {
  account: "账户",
  card: "银行卡",
  travel: "出行",
  calendar: "日历",
  pass: "通过",
  fail: "不通过",
};
const labelsByKind = {
  choice: ["account", "card", "travel", "calendar"],
  verify: ["pass", "fail"],
};
const percentFormatter = new Intl.NumberFormat("zh-CN", {
  style: "percent",
  maximumFractionDigits: 1,
});
const integerFormatter = new Intl.NumberFormat("zh-CN");
let pending = null;

function formatPercent(value) {
  return percentFormatter.format(value);
}

function formatLatency(ms) {
  return ms.toFixed(3) + " ms";
}

function selectedKind() {
  return form.elements.kind.value;
}

function syncForm() {
  const checkingEvidence = selectedKind() === "verify";
  get("request-label").textContent = checkingEvidence ? "待核实声明" : "用户请求";
  get("evidence-field").hidden = !checkingEvidence;
  evidenceText.required = checkingEvidence;
  evidenceText.disabled = !checkingEvidence;
  get("mode-note").textContent = checkingEvidence
    ? "将声明与来源凭证核对。示例使用「记录编号 | 字段=值」格式。"
    : "分类范围限于账户、银行卡、出行和日历。超出范围的请求也会得到一个候选工具。";
  const formattedThreshold = formatPercent(Number(threshold.value));
  get("threshold-value").textContent = formattedThreshold;
  threshold.setAttribute("aria-valuetext", formattedThreshold);
}

function showEmpty(title, message) {
  const body = document.createElement("p");
  const heading = document.createElement("strong");
  heading.textContent = title;
  body.append(heading, document.createElement("br"), message);
  resultEmpty.replaceChildren(body);
  resultEmpty.hidden = false;
  routeBadge.hidden = true;
  resultContent.hidden = true;
}

function setBusy(busy) {
  submitButton.disabled = busy;
  submitButton.firstChild.textContent = busy ? "正在决策 " : "运行决策 ";
  resultContent.setAttribute("aria-busy", String(busy));
}

function invalidate() {
  if (pending) {
    pending.abort();
    pending = null;
  }
  setBusy(false);
  errorMessage.hidden = true;
}

function renderProbabilities(decision) {
  const winningLabel = decision.kind === "verify"
    ? (decision.system1.value ? "pass" : "fail")
    : decision.system1.value;
  const rows = labelsByKind[decision.kind].map((key) => {
    const value = decision.system1.probabilities[key];
    const row = document.createElement("li");
    row.className = "probability-row";
    row.classList.toggle("is-top", key === winningLabel);

    const name = document.createElement("span");
    name.textContent = labelText[key];
    const track = document.createElement("span");
    track.className = "probability-track";
    track.setAttribute("aria-hidden", "true");
    const fill = document.createElement("i");
    fill.style.width = formatPercent(Math.min(1, Math.max(0, value)));
    track.append(fill);
    const reading = document.createElement("strong");
    reading.textContent = formatPercent(value);
    row.append(name, track, reading);
    return row;
  });
  get("probability-list").replaceChildren(...rows);
}

function renderDecision(decision) {
  const review = decision.escalated;
  const final = decision.final;
  const finalLabel = decision.kind === "verify"
    ? (final.value ? "通过" : "不通过")
    : labelText[final.value] + "工具";
  const route = review ? "已升级复核" : "本地直返";
  routeBadge.textContent = route;
  routeBadge.classList.toggle("escalated", review);
  routeBadge.hidden = false;
  get("outcome-label").textContent = decision.kind === "verify" ? "校验结果" : "候选工具";
  get("outcome-value").textContent = finalLabel;
  get("outcome-source").textContent = review ? "System 2 Mock" : "System 1";
  const displayedConfidence = formatPercent(decision.system1.confidence);
  const displayedThreshold = formatPercent(decision.threshold);
  get("confidence-compare").textContent = review && displayedConfidence === displayedThreshold
    ? "置信度略低于 " + displayedThreshold + " 阈值"
    : "置信度 " + displayedConfidence + " · 阈值 " + displayedThreshold;
  renderProbabilities(decision);

  get("system2-node").classList.toggle("active", review);
  get("route-explainer").textContent = review ? "置信度低于阈值" : "置信度达到阈值";
  get("latency-value").textContent = formatLatency(decision.latency_ms);
  get("latency-note").textContent = "System 1 " + formatLatency(decision.system1.latency_ms)
    + (review ? " / Mock " + formatLatency(decision.system2.latency_ms) : "");
  get("savings-value").textContent = formatPercent(decision.cost.savings_ratio);
  get("savings-note").textContent = "节省 " + integerFormatter.format(decision.cost.saved_tokens)
    + " / " + integerFormatter.format(decision.cost.baseline_tokens) + " Token"
    + "，使用 " + integerFormatter.format(decision.cost.used_tokens);
  resultEmpty.hidden = true;
  resultContent.hidden = false;
  runStatus.textContent = route + "，结果为" + finalLabel + "。";
}

async function runDecision() {
  invalidate();
  requestText.setCustomValidity(requestText.value.trim() ? "" : "请输入需要判断的内容。");
  evidenceText.setCustomValidity(evidenceText.disabled || evidenceText.value.trim()
    ? "" : "请提供凭证。");
  if (!form.reportValidity()) return;

  const payload = {
    kind: selectedKind(),
    text: requestText.value.trim(),
    threshold: Number(threshold.value),
  };
  if (payload.kind === "verify") payload.evidence = evidenceText.value.trim();

  const controller = new AbortController();
  pending = controller;
  setBusy(true);
  showEmpty("正在决策", "正在计算 System 1 的置信度。");
  runStatus.textContent = "正在运行决策。";
  try {
    const response = await fetch("/api/decisions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (pending !== controller) return;
    if (!response.ok) {
      const message = response.status === 422
        ? "输入未通过验证，请检查请求和凭证。"
        : "服务未能完成决策，请稍后重试。";
      errorMessage.textContent = message;
      errorMessage.hidden = false;
      showEmpty("等待决策", "调整输入后可以重新运行。");
      runStatus.textContent = "";
      return;
    }
    const result = await response.json();
    if (pending === controller) renderDecision(result);
  } catch (error) {
    if (pending !== controller || error.name === "AbortError") return;
    errorMessage.textContent = "读取决策失败，请检查本地演示服务。";
    errorMessage.hidden = false;
    showEmpty("等待决策", "服务恢复后可以重新运行。");
    runStatus.textContent = "";
  } finally {
    if (pending === controller) {
      pending = null;
      setBusy(false);
    }
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  runDecision();
});

form.addEventListener("input", (event) => {
  if (event.target === requestText || event.target === evidenceText) {
    event.target.setCustomValidity("");
  }
  invalidate();
  syncForm();
  showEmpty("等待决策", "输入已更新，运行后查看新结果。");
  runStatus.textContent = "";
});

for (const button of document.querySelectorAll("[data-preset]")) {
  button.addEventListener("click", () => {
    const preset = presets[button.dataset.preset];
    form.elements.kind.value = preset.kind;
    requestText.value = preset.text;
    evidenceText.value = preset.evidence || "";
    threshold.value = preset.threshold;
    syncForm();
    runDecision();
  });
}

syncForm();
runDecision();
