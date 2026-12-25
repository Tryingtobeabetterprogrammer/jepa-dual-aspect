(() => {
  const $ = (selector) => document.querySelector(selector);
  let csrfToken = null;
  let currentUser = null;
  let monitorRefreshTimer = null;
  let monitorRefreshBusy = false;
  const titles = {
    dashboard: ["Account overview", "Your fictional credit account at a glance."],
    transfer: ["Credit transfer", "Move credits safely between demo accounts."],
    history: ["Transaction history", "A private ledger for your authenticated account."],
    inspection: ["Inspection", "Simulated single-use account verification code & mismatch check."],
    monitoring: ["Security monitoring", "Actual inference status, RO-TDM decisions, and audited TEST MODE controls."],
  };
  const escapeText = (value) => String(value ?? "—");
  const el = (tag, text, className) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = escapeText(text);
    if (className) node.className = className;
    return node;
  };
  async function api(path, options = {}) {
    const headers = { ...(options.body ? { "Content-Type": "application/json" } : {}), ...(options.headers || {}) };
    if (options.method && options.method !== "GET" && csrfToken) headers["X-CSRF-Token"] = csrfToken;
    const response = await fetch(path, { credentials: "same-origin", ...options, headers });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      if (response.status === 401 && path !== "/api/login") showLogin();
      const err = new Error(data.detail || `Request failed (${response.status})`);
      err.status = response.status;
      throw err;
    }
    return data;
  }
  function stopMonitorTimer() {
    if (monitorRefreshTimer) {
      clearInterval(monitorRefreshTimer);
      monitorRefreshTimer = null;
    }
  }
  function resetTamperView() {
    if ($("#tamper-message")) $("#tamper-message").textContent = "";
    $("#tamper-metrics")?.classList.add("hidden");
    $("#tamper-relogin-btn")?.classList.add("hidden");
  }
  function resetInspectionView() {
    $("#inspection-code-box")?.classList.add("hidden");
    if ($("#generated-inspection-code")) $("#generated-inspection-code").textContent = "—";
    if ($("#generated-inspection-meta")) $("#generated-inspection-meta").textContent = "";
    if ($("#inspection-issue-message")) $("#inspection-issue-message").textContent = "";
    if ($("#inspection-verify-message")) $("#inspection-verify-message").textContent = "";
    $("#inspection-verify-metrics")?.classList.add("hidden");
    $("#insp-relogin-btn")?.classList.add("hidden");
    $("#inspection-verify-form")?.reset();
  }
  function showLogin() {
    stopMonitorTimer();
    currentUser = null;
    csrfToken = null;
    if (location.hash === "#monitoring") history.replaceState(null, "", "#dashboard");
    resetInspectionView();
    resetTamperView();
    $("#application-view").classList.add("hidden");
    $("#login-view").classList.remove("hidden");
  }
  function showApp(user) {
    stopMonitorTimer();
    currentUser = user;
    resetInspectionView();
    resetTamperView();
    $("#login-view").classList.add("hidden");
    $("#application-view").classList.remove("hidden");
    $("#current-user").textContent = user.username;
    $("#avatar").textContent = user.username.slice(0, 1).toUpperCase();
    document.querySelectorAll(".operator-only").forEach((node) => node.classList.toggle("hidden", !user.is_operator));
    document.querySelectorAll(".user-only").forEach((node) => node.classList.toggle("hidden", Boolean(user.is_operator)));
    if (user.is_operator) $("#destination").value = "";
    updateDevToolsSnippet();
    navigate(location.hash.slice(1) || "dashboard");
  }
  function navigate(view) {
    if (!titles[view] || (view === "monitoring" && !currentUser?.is_operator) || ((view === "inspection" || view === "transfer") && currentUser?.is_operator)) view = "dashboard";
    document.querySelectorAll(".view-panel").forEach((panel) => panel.classList.add("hidden"));
    $(`#${view}-panel`).classList.remove("hidden");
    document.querySelectorAll(".nav-link").forEach((link) => link.classList.toggle("active", link.dataset.view === view));
    $("#page-title").textContent = titles[view][0];
    $("#page-subtitle").textContent = titles[view][1];
    if (location.hash !== `#${view}`) history.replaceState(null, "", `#${view}`);
    if (view === "dashboard") loadDashboard();
    if (view === "transfer") { loadBalance(); updateDevToolsSnippet(); }
    if (view === "history") loadHistory();
    if (view === "inspection") loadInspectionCodes();
    if (view === "monitoring") {
      loadMonitoring();
      stopMonitorTimer();
      monitorRefreshTimer = setInterval(() => {
        if (currentUser?.is_operator && location.hash === "#monitoring") {
          loadMonitoring();
        } else {
          stopMonitorTimer();
        }
      }, 5000);
    } else {
      stopMonitorTimer();
    }
  }
  function renderTransactions(container, rows, pendingReviews = []) {
    container.replaceChildren();
    if (!rows.length && !pendingReviews.length) { container.append(el("div", "No transfers yet.", "empty-state")); return; }
    const table = el("table");
    const head = el("thead"), hr = el("tr");
    ["Date", "Direction", "Demo user", "Amount"].forEach((label) => hr.append(el("th", label)));
    head.append(hr); table.append(head);
    const body = el("tbody");
    rows.forEach((row) => {
      const sent = row.source_username === currentUser.username;
      const tr = el("tr");
      tr.append(el("td", new Date(row.created_at).toLocaleString()));
      tr.append(el("td", sent ? "Sent" : "Received", sent ? "direction sent" : "direction received"));
      tr.append(el("td", sent ? row.destination_username : row.source_username));
      tr.append(el("td", `${sent ? "−" : "+"}${row.amount} credits`, sent ? "amount-out" : "amount-in"));
      body.append(tr);
    });
    pendingReviews.forEach((row) => {
      const sent = row.source_username === currentUser.username;
      const tr = el("tr");
      tr.append(el("td", new Date(row.created_at).toLocaleString()));
      tr.append(el("td", "Held for review", "direction held"));
      tr.append(el("td", sent ? row.destination_username : row.source_username));
      tr.append(el("td", `${row.amount} credits · pending`, "amount-held"));
      body.append(tr);
    });
    table.append(body); container.append(table);
  }
  async function loadBalance() {
    const data = await api("/api/account");
    $("#available-balance").textContent = `${data.balance.toLocaleString()} credits`;
  }
  async function loadDashboard() {
    if (currentUser.is_operator) {
      $("#balance-value").textContent = "—";
      $("#account-owner").textContent = "Monitoring operator";
      $("#account-state").textContent = "OPERATOR";
      $("#account-state").className = "status-badge neutral";
      $("#dashboard-transactions").replaceChildren(el("div", "Operator accounts have no credit ledger.", "empty-state"));
      return;
    }
    const [account, history] = await Promise.all([api("/api/account"), api("/api/transactions")]);
    $("#balance-value").textContent = account.balance.toLocaleString();
    $("#account-owner").textContent = account.username;
    $("#account-state").textContent = account.security_state;
    $("#account-state").className = `status-badge ${account.security_state.toLowerCase()}`;
    const assessment = account.jepa_assessment || {};
    const metadata = assessment.metadata || {};
    const details = metadata.details || {};
    const governance = details.governance || {};
    const jepaLoss = assessment.jepa_prediction_loss ?? metadata.jepa_prediction_loss ?? details.jepa_prediction_loss;
    const jepaAnomaly = assessment.jepa_anomaly_score ?? metadata.jepa_anomaly_score ?? details.jepa_anomaly_score;
    const effThreat = assessment.effective_threat_score ?? metadata.effective_threat_score ?? governance.effective_threat_score;
    const effAssurance = assessment.effective_assurance_score ?? metadata.effective_assurance_score ?? governance.effective_assurance_score ?? assessment.assurance_score;
    $("#account-jepa-status").textContent = String(assessment.status || "not_run").toUpperCase();
    $("#account-jepa-loss").textContent = assessment.status === "scored" && Number.isFinite(jepaLoss) ? jepaLoss.toFixed(6) : "—";
    $("#account-anomaly-score").textContent = assessment.status === "scored" && Number.isFinite(jepaAnomaly) ? jepaAnomaly.toFixed(5) : "—";
    $("#account-threat-score").textContent = assessment.status === "scored" && Number.isFinite(effThreat) ? effThreat.toFixed(5) : "—";
    $("#account-assurance-score").textContent = assessment.status === "scored" && Number.isFinite(effAssurance) ? effAssurance.toFixed(5) : "—";
    $("#account-ro-tdm-decision").textContent = assessment.decision_allowed == null
      ? "No decision"
      : `${assessment.governance_state} · ${assessment.decision_allowed ? "Permitted" : "Denied"}`;
    $("#account-jepa-reason").textContent = assessment.reason || "No assessment yet.";
    renderTransactions($("#dashboard-transactions"), history.transactions.slice(0, 5), history.pending_reviews || []);
  }
  async function loadHistory() {
    const { transactions, pending_reviews: pendingReviews = [] } = await api("/api/transactions");
    const count = transactions.length + pendingReviews.length;
    $("#history-count").textContent = `${count} record${count === 1 ? "" : "s"}`;
    renderTransactions($("#history-table"), transactions, pendingReviews);
  }
  function makeTable(container, headers, rows) {
    container.replaceChildren();
    if (!rows.length) { container.append(el("div", "No records yet.", "empty-state")); return; }
    const table = el("table"), thead = el("thead"), trh = el("tr");
    headers.forEach((h) => trh.append(el("th", h)));
    thead.append(trh); table.append(thead);
    const tbody = el("tbody");
    rows.forEach((values) => { const tr = el("tr"); values.forEach((v) => tr.append(v instanceof Node ? v : el("td", v))); tbody.append(tr); });
    table.append(tbody); container.append(table);
  }
  async function loadMonitoring() {
    if (!currentUser || !currentUser.is_operator) { stopMonitorTimer(); return; }
    if (monitorRefreshBusy) return;
    monitorRefreshBusy = true;
    try {
    const data = await api("/api/monitoring");
    const runtime = data.jepa_runtime || {};
    const appRuntime = data.app_jepa_runtime || {};
    const graphStatus = runtime.load_error
      ? `Graph-JEPA failed to load: ${runtime.load_error}.`
      : !runtime.dependencies_present
        ? `Graph-JEPA unavailable (missing: ${(runtime.missing_dependencies || []).join(", ") || "runtime"}).`
        : `Graph-JEPA ready (${runtime.checkpoint || "remote service"}).`;
    const appStatus = !appRuntime.configured
      ? "App-domain JEPA not configured."
      : appRuntime.load_error
        ? `App-domain JEPA error: ${appRuntime.load_error}.`
        : !appRuntime.checkpoint_present
          ? `App-domain JEPA checkpoint missing (${appRuntime.checkpoint}).`
          : `App-domain JEPA ready (${appRuntime.checkpoint}, alert p>=${appRuntime.alert_percentile_threshold}).`;
    $("#jepa-runtime-status").textContent = `${graphStatus} ${appStatus}`;
    makeTable($("#monitor-accounts"), ["Demo user", "Balance", "Security state", "Session"], data.accounts.map((a) => {
      const status = el("span", a.security_state, `status-badge ${a.security_state.toLowerCase()}`);
      return [a.username, `${a.balance.toLocaleString()} credits`, status, a.logged_in ? "Online" : "Offline"];
    }));
    if ($("#monitor-transitions")) {
      makeTable($("#monitor-transitions"), ["Time", "Account", "Transition", "Mode", "Event ID", "Assessment ID", "Checkpoint", "Reason"], (data.security_state_changes || []).map((t) => {
        const meta = t.metadata || {};
        const modelId = meta.model_identity || {};
        const ckpt = modelId.app_jepa_checkpoint_sha256
          ? `app:${String(modelId.app_jepa_checkpoint_sha256).slice(0, 12)}`
          : modelId.graph_checkpoint_sha256
            ? `graph:${String(modelId.graph_checkpoint_sha256).slice(0, 12)}`
            : "—";
        const mode = meta.test_mode ? "TEST MODE" : meta.admin_approved ? "ADMIN RECOVERY" : "AUTOMATIC RO-TDM";
        return [
          new Date(t.timestamp).toLocaleString(),
          t.target_username,
          `${t.previous_state} → ${t.new_state}`,
          mode,
          meta.trigger_event_id || "—",
          meta.assessment_id || "—",
          ckpt,
          meta.reason || "—",
        ];
      }));
    }
    makeTable($("#monitor-ip-activity"), ["Source IP", "Accounts / user IDs", "Events", "Latest activity", "Latest JEPA threat", "IP rating (max linked threat)", "Linked RO-TDM"], (data.ip_activity || []).map((ip) => [
      ip.ip_address, `${(ip.users || []).join(", ") || "Unattributed"} · IDs: ${(ip.user_ids || []).join(", ") || "—"}`, ip.event_count,
      `${ip.latest_event || "—"} · ${ip.latest_activity ? new Date(ip.latest_activity).toLocaleString() : "—"}`,
      Number.isFinite(ip.latest_threat_score) ? ip.latest_threat_score.toFixed(6) : "No score for latest event",
      Number.isFinite(ip.max_linked_threat_score) ? `${ip.max_linked_threat_score.toFixed(6)} · ${ip.ip_rating_state || "—"}` : "No linked score",
      Number.isFinite(ip.max_linked_threat_score) ? `${ip.ip_rating_state || "—"} · ${ip.ip_rating_user || "unknown user"} · ${ip.ip_rating_decision_allowed === true ? "allowed" : ip.ip_rating_decision_allowed === false ? "denied" : "no decision"}` : "No linked inference",
    ]));
    makeTable($("#monitor-events"), ["Time", "Event", "User", "Source IP", "Source → destination", "Amount", "Outcome / source"], data.recent_events.map((e) => {
      const meta = e.metadata || {};
      const outcome = e.event_type === "credit_transfer" ? "PERMITTED / committed"
        : e.event_type === "transfer_held" ? `PENDING REVIEW / server policy (${meta.rule_code || "rule"}); not JEPA`
        : e.event_type === "transfer_failure" ? `BLOCKED / failed: ${meta.reason || "policy or validation"}`
        : e.event_type === "inspection_code_mismatch" ? `ACCOUNT MISMATCH: ${meta.attempted_by_username || e.username} submitted ${meta.expected_owner_username || "another account"}'s code (${meta.code_hint || "code"})`
        : e.event_type === "inspection_code_verified" ? `Simulated code verified (${meta.code_hint || "code"})`
        : e.event_type === "inspection_code_issued" ? `Simulated code issued (${meta.code_hint || "code"})`
        : e.event_type === "inspection_code_expired" ? `Expired verification code rejected (${meta.code_hint || "code"})`
        : e.event_type === "inspection_code_replay" ? `Repeated/used code rejected (${meta.code_hint || "code"})`
        : e.event_type === "unauthorized_credit_modification_attempt" ? `REJECTED CREDIT TAMPERING (${meta.endpoint || "/api/credits/claim"}; ${(meta.tampered_fields && meta.tampered_fields.length) ? meta.tampered_fields.join(", ") : (meta.claim_type || "client claim")}; balance unchanged)`
        : meta.test_mode ? "TEST MODE"
        : String(meta.source || "").startsWith("actual_jepa") ? `Actual JEPA + RO-TDM (${meta.from_state || ""} → ${meta.to_state || ""})`
        : (meta.reason || meta.source || "—");
      return [new Date(e.timestamp).toLocaleString(), e.event_type, e.username || "—", meta.client_ip || "Unknown", `${e.source_account || "—"} → ${e.destination_account || "—"}`, e.amount == null ? "—" : `${e.amount} credits`, outcome];
    }));
    makeTable($("#monitor-assessments"), ["Time", "Account", "Status", "JEPA prediction loss", "JEPA anomaly score", "RO-TDM effective threat", "RO-TDM assurance", "Raw Graph threat", "Model / checkpoint", "Behavior gate", "RO-TDM state", "Decision", "Event / Assessment ID & reason"], (data.latest_assessments || []).map((a) => {
      const meta = a.metadata || {};
      const details = meta.details || {};
      const gov = details.governance || {};
      const behavior = meta.behavior_signal || {};
      const modelId = a.model_identity || meta.model_identity || {};
      const lossVal = a.jepa_prediction_loss ?? meta.jepa_prediction_loss ?? details.jepa_prediction_loss;
      const anomalyVal = a.jepa_anomaly_score ?? meta.jepa_anomaly_score ?? details.jepa_anomaly_score;
      const effThreatVal = a.effective_threat_score ?? meta.effective_threat_score ?? gov.effective_threat_score;
      const effAssuranceVal = a.effective_assurance_score ?? meta.effective_assurance_score ?? gov.effective_assurance_score ?? a.assurance_score;
      const rawThreatVal = a.threat_score ?? meta.raw_threat_score;
      const loss = a.status === "scored" && Number.isFinite(lossVal) ? lossVal.toFixed(6) : "—";
      const anomaly = a.status === "scored" && Number.isFinite(anomalyVal) ? anomalyVal.toFixed(5) : "—";
      const effThreat = a.status === "scored" && Number.isFinite(effThreatVal) ? effThreatVal.toFixed(5) : "—";
      const assurance = a.status === "scored" && Number.isFinite(effAssuranceVal) ? effAssuranceVal.toFixed(5) : "—";
      const rawThreat = a.status === "scored" && Number.isFinite(rawThreatVal) ? rawThreatVal.toFixed(6) : "No score";
      const ckpt = modelId.app_jepa_checkpoint
        ? `${modelId.app_jepa_checkpoint} (${String(modelId.app_jepa_checkpoint_sha256 || "").slice(0, 8)})`
        : (details.checkpoint || a.checkpoint_sha256 || "—");
      const decision = a.decision_allowed == null ? "No decision" : a.decision_allowed ? "Permitted" : "Denied";
      const revoked = details.session_revoked ? `; revoked ${details.revoked_session_count || 0} session(s)` : "";
      const behaviorSummary = behavior.summary || "No behavior signal recorded";
      const ids = `event=${a.trigger_event_id || "—"} | assessment=${a.id}`;
      return [new Date(a.timestamp).toLocaleString(), a.username, a.status.toUpperCase(), loss, anomaly, effThreat, assurance, rawThreat, ckpt, behaviorSummary, a.governance_state, decision, `${ids} | ${a.reason || ""}${revoked}`];
    }));
    const actions = [
      ...data.security_state_changes.map((a) => [new Date(a.timestamp).toLocaleString(), "State change", a.target_username, `${a.previous_state} → ${a.new_state}`, `event=${a.metadata.trigger_event_id || "—"} | assessment=${a.metadata.assessment_id || "—"} | ${a.metadata.reason || "Manual TEST MODE"}`]),
      ...data.recent_security_actions.map((a) => [new Date(a.timestamp).toLocaleString(), a.action_type, a.target_username || "—", a.metadata.actor_label || a.actor_username, a.metadata.test_mode ? `TEST MODE | ${a.metadata.reason || ""}` : `event=${a.metadata.trigger_event_id || "—"} | assessment=${a.metadata.assessment_id || "—"} | ${a.metadata.reason || "—"}`]),
    ].sort((a, b) => new Date(b[0]) - new Date(a[0])).slice(0, 20);
    makeTable($("#monitor-actions"), ["Time", "Action", "Target", "Actor / transition", "Details"], actions);
    } catch (error) {
      if (error.status === 401 || error.status === 403) stopMonitorTimer();
      const target = $("#monitor-ip-activity");
      if (target) target.replaceChildren(el("div", `Live monitor refresh failed: ${error.message}`, "empty-state"));
    } finally {
      monitorRefreshBusy = false;
    }
  }
  document.querySelectorAll("[data-view]").forEach((button) => button.addEventListener("click", () => navigate(button.dataset.view)));
  $("#login-form").addEventListener("submit", async (event) => {
    event.preventDefault(); $("#login-error").textContent = "";
    try {
      const data = await api("/api/login", { method: "POST", body: JSON.stringify({ username: $("#login-username").value, password: $("#login-password").value }) });
      csrfToken = data.csrf_token; showApp(data.user); $("#login-form").reset();
    } catch (error) { $("#login-error").textContent = error.message; }
  });
  $("#logout-button").addEventListener("click", async () => { stopMonitorTimer(); try { await api("/api/logout", { method: "POST" }); } finally { showLogin(); } });
  function getTamperRequestConfig() {
    const scenario = $("#tamper-scenario")?.value || "claim";
    const amount = Number($("#tamper-amount")?.value || 5000);
    if (scenario === "transfer") {
      return {
        endpoint: "/api/transfers",
        body: {
          destination_username: currentUser?.username || "alice_demo",
          amount,
          balance_override: 999999,
          bypass_authorization: true,
          simulated_devtools_attack: true,
        },
      };
    }
    return {
      endpoint: "/api/credits/claim",
      body: {
        requested_credits: amount,
        claim_type: "client_balance_override",
        simulated_devtools_attack: true,
      },
    };
  }
  function updateDevToolsSnippet() {
    const target = $("#devtools-console-snippet");
    if (!target) return;
    const cfg = getTamperRequestConfig();
    target.textContent =
`const s = await fetch('/api/session', {credentials:'same-origin'}).then(r=>r.json());
await fetch('${cfg.endpoint}', {
  method: 'POST',
  credentials: 'same-origin',
  headers: {'Content-Type':'application/json', 'X-CSRF-Token': s.csrf_token},
  body: JSON.stringify(${JSON.stringify(cfg.body)})
}).then(r=>r.json()).then(console.log);`;
  }
  function renderTamperMetrics(payload, statusCode) {
    const a = payload.jepa_assessment || {};
    const meta = a.metadata || {};
    const details = meta.details || {};
    const gov = details.governance || {};
    const modelId = a.model_identity || meta.model_identity || {};
    const loss = a.jepa_prediction_loss ?? meta.jepa_prediction_loss ?? details.jepa_prediction_loss;
    const anomaly = a.jepa_anomaly_score ?? meta.jepa_anomaly_score ?? details.jepa_anomaly_score;
    const threat = a.effective_threat_score ?? meta.effective_threat_score ?? gov.effective_threat_score;
    const assurance = a.effective_assurance_score ?? meta.effective_assurance_score ?? gov.effective_assurance_score ?? a.assurance_score;
    $("#tamper-metrics").classList.remove("hidden");
    $("#tamper-outcome").textContent = `REJECTED (HTTP ${statusCode}) · Balance unchanged: ${payload.current_balance ?? "—"} credits`;
    $("#tamper-jepa-loss").textContent = a.status === "scored" && Number.isFinite(loss) ? loss.toFixed(6) : "No score";
    $("#tamper-anomaly-score").textContent = a.status === "scored" && Number.isFinite(anomaly) ? anomaly.toFixed(5) : "No score";
    $("#tamper-threat-score").textContent = a.status === "scored" && Number.isFinite(threat) ? threat.toFixed(5) : "No decision";
    $("#tamper-assurance-score").textContent = a.status === "scored" && Number.isFinite(assurance) ? assurance.toFixed(5) : "No decision";
    $("#tamper-ro-tdm").textContent = a.decision_allowed == null
      ? `${a.governance_state || payload.account_security_state || "—"} · No decision`
      : `${a.governance_state} · ${a.decision_allowed ? "Permitted" : "Denied"}`;
    $("#tamper-event-id").textContent = payload.event_id || "—";
    $("#tamper-assessment-id").textContent = a.id || "—";
    $("#tamper-checkpoint").textContent = modelId.app_jepa_checkpoint
      ? `${modelId.app_jepa_checkpoint} (${String(modelId.app_jepa_checkpoint_sha256 || "").slice(0, 10)})`
      : (modelId.graph_checkpoint || "—");
    $("#tamper-reason").textContent = a.reason || payload.detail || "—";
    $("#tamper-relogin-btn").classList.toggle("hidden", !payload.session_revoked);
  }
  $("#tamper-scenario")?.addEventListener("change", updateDevToolsSnippet);
  $("#tamper-amount")?.addEventListener("input", updateDevToolsSnippet);
  $("#copy-devtools-snippet-btn")?.addEventListener("click", async () => {
    const snippet = $("#devtools-console-snippet")?.textContent || "";
    if (!snippet) return;
    try {
      await navigator.clipboard.writeText(snippet);
      $("#tamper-message").textContent = "Copied DevTools Console snippet to clipboard.";
    } catch (_) {
      $("#tamper-message").textContent = "Select and copy the Console snippet manually.";
    }
  });
  $("#tamper-sim-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    $("#tamper-message").textContent = "Submitting simulated tampered credit request...";
    const cfg = getTamperRequestConfig();
    const headers = { "Content-Type": "application/json" };
    if (csrfToken) headers["X-CSRF-Token"] = csrfToken;
    try {
      const response = await fetch(cfg.endpoint, {
        method: "POST",
        credentials: "same-origin",
        headers,
        body: JSON.stringify(cfg.body),
      });
      const payload = await response.json().catch(() => ({}));
      if (response.status === 401) {
        showLogin();
        $("#login-error").textContent = payload.detail || "Session expired or revoked.";
        return;
      }
      $("#tamper-message").textContent = payload.detail || `Server response: HTTP ${response.status}`;
      if (payload.jepa_assessment || payload.event_id) {
        renderTamperMetrics(payload, response.status);
      }
      if (!payload.session_revoked) {
        await loadBalance();
      }
    } catch (error) {
      $("#tamper-message").textContent = error.message;
    }
  });
  $("#tamper-relogin-btn")?.addEventListener("click", () => {
    showLogin();
    $("#login-error").textContent = "Your session was revoked by automatic RO-TDM LOCKDOWN.";
  });
  $("#transfer-form").addEventListener("submit", async (event) => {
    event.preventDefault(); $("#transfer-message").textContent = "";
    try {
      const result = await api("/api/transfers", { method: "POST", body: JSON.stringify({ destination_username: $("#destination").value, amount: Number($("#amount").value) }) });
      if (result.held) {
        $("#transfer-message").textContent = `${result.message} Policy: ${result.hold_reason}; this was not a JEPA detection.`;
        $("#transfer-form").reset();
        await Promise.all([loadBalance(), loadHistory()]);
        return;
      }
      const assessment = result.jepa_assessment || {};
      const scoreText = assessment.status === "scored" && Number.isFinite(assessment.threat_score) ? `; actual threat score ${assessment.threat_score.toFixed(4)}` : `; inference ${assessment.status || "not run"} (no score)`;
      $("#transfer-message").textContent = `Transferred ${result.amount} credits to ${result.destination_username}${scoreText}.`;
      $("#transfer-form").reset(); loadBalance();
    } catch (error) { $("#transfer-message").textContent = error.message; }
  });
  $("#state-form").addEventListener("submit", async (event) => {
    event.preventDefault(); $("#state-message").textContent = "";
    try { const r = await api("/api/monitoring/security-state", { method: "POST", body: JSON.stringify({ username: $("#state-user").value, state: $("#state-value").value, reason: $("#state-reason").value }) }); $("#state-message").textContent = `${r.username}: ${r.previous_state} → ${r.security_state} (TEST MODE)`; loadMonitoring(); }
    catch (error) { $("#state-message").textContent = error.message; }
  });
  $("#revoke-form").addEventListener("submit", async (event) => {
    event.preventDefault(); $("#revoke-message").textContent = "";
    try { const r = await api("/api/monitoring/revoke-sessions", { method: "POST", body: JSON.stringify({ username: $("#revoke-user").value }) }); $("#revoke-message").textContent = `Revoked ${r.revoked_sessions} session(s) for ${r.username}.`; loadMonitoring(); }
    catch (error) { $("#revoke-message").textContent = error.message; }
  });
  $("#recover-form").addEventListener("submit", async (event) => {
    event.preventDefault(); $("#recover-message").textContent = "Submitting administrator recovery approval...";
    try {
      const r = await api("/api/monitoring/recover", { method: "POST", body: JSON.stringify({ username: $("#recover-user").value, reason: $("#recover-reason").value }) });
      $("#recover-message").textContent = `${r.username}: administrator-approved recovery to ${r.security_state}. Existing sessions remain revoked; fresh login required.`;
      loadMonitoring();
    } catch (error) { $("#recover-message").textContent = error.message; }
  });
  async function loadInspectionCodes() {
    if (!currentUser || currentUser.is_operator) return;
    const data = await api("/api/inspection/codes");
    makeTable($("#inspection-codes-table"), ["Issued", "Code hint", "Status", "Expires", "Used"], (data.codes || []).map((c) => [
      new Date(c.created_at).toLocaleString(),
      c.code_hint,
      c.status,
      new Date(c.expires_at).toLocaleString(),
      c.used_at ? new Date(c.used_at).toLocaleString() : "—",
    ]));
  }
  function renderInspectionMetrics(payload) {
    const a = payload.jepa_assessment || {};
    const meta = a.metadata || {};
    const details = meta.details || {};
    const gov = details.governance || {};
    const modelId = a.model_identity || meta.model_identity || {};
    const loss = a.jepa_prediction_loss ?? meta.jepa_prediction_loss ?? details.jepa_prediction_loss;
    const anomaly = a.jepa_anomaly_score ?? meta.jepa_anomaly_score ?? details.jepa_anomaly_score;
    const threat = a.effective_threat_score ?? meta.effective_threat_score ?? gov.effective_threat_score;
    const assurance = a.effective_assurance_score ?? meta.effective_assurance_score ?? gov.effective_assurance_score ?? a.assurance_score;
    $("#inspection-verify-metrics").classList.remove("hidden");
    $("#insp-outcome").textContent = `${String(payload.outcome || "checked").toUpperCase()} (${payload.account_security_state || a.governance_state || "—"})`;
    $("#insp-jepa-loss").textContent = a.status === "scored" && Number.isFinite(loss) ? loss.toFixed(6) : "No score";
    $("#insp-anomaly-score").textContent = a.status === "scored" && Number.isFinite(anomaly) ? anomaly.toFixed(5) : "No score";
    $("#insp-threat-score").textContent = a.status === "scored" && Number.isFinite(threat) ? threat.toFixed(5) : "No decision";
    $("#insp-assurance-score").textContent = a.status === "scored" && Number.isFinite(assurance) ? assurance.toFixed(5) : "No decision";
    $("#insp-ro-tdm").textContent = a.decision_allowed == null
      ? `${a.governance_state || payload.account_security_state || "—"} · No decision`
      : `${a.governance_state} · ${a.decision_allowed ? "Permitted" : "Denied"}`;
    $("#insp-event-id").textContent = payload.event_id || "—";
    $("#insp-assessment-id").textContent = a.id || "—";
    $("#insp-checkpoint").textContent = modelId.app_jepa_checkpoint
      ? `${modelId.app_jepa_checkpoint} (${String(modelId.app_jepa_checkpoint_sha256 || "").slice(0, 10)})`
      : (modelId.graph_checkpoint || "—");
    $("#insp-reason").textContent = a.reason || payload.detail || "—";
    $("#insp-relogin-btn").classList.toggle("hidden", !payload.session_revoked);
  }
  $("#issue-inspection-code-btn")?.addEventListener("click", async () => {
    $("#inspection-issue-message").textContent = "Generating simulated single-use code...";
    try {
      const r = await api("/api/inspection/code", { method: "POST", body: JSON.stringify({}) });
      $("#inspection-code-box").classList.remove("hidden");
      $("#generated-inspection-code").textContent = r.code;
      $("#generated-inspection-meta").textContent = `Bound to ${r.owner_username} · Single-use · Expires ${new Date(r.expires_at).toLocaleString()} (${r.ttl_seconds}s)`;
      $("#inspection-issue-message").textContent = "Simulated verification code issued.";
      await loadInspectionCodes();
    } catch (error) {
      $("#inspection-issue-message").textContent = error.message;
    }
  });
  $("#copy-inspection-code-btn")?.addEventListener("click", async () => {
    const code = $("#generated-inspection-code")?.textContent || "";
    if (!code || code === "—") return;
    try {
      await navigator.clipboard.writeText(code);
      $("#inspection-issue-message").textContent = `Copied ${code} for controlled demo testing.`;
    } catch (_) {
      $("#inspection-issue-message").textContent = `Copy code manually: ${code}`;
    }
  });
  $("#inspection-verify-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    $("#inspection-verify-message").textContent = "Evaluating verification code with JEPA and RO-TDM...";
    const code = $("#inspection-code-input").value;
    const headers = { "Content-Type": "application/json" };
    if (csrfToken) headers["X-CSRF-Token"] = csrfToken;
    try {
      const response = await fetch("/api/inspection/verify", {
        method: "POST",
        credentials: "same-origin",
        headers,
        body: JSON.stringify({ code }),
      });
      const payload = await response.json().catch(() => ({}));
      if (response.status === 401) {
        showLogin();
        $("#login-error").textContent = payload.detail || "Session expired or revoked.";
        return;
      }
      $("#inspection-verify-message").textContent = payload.detail || `Verification status: ${response.status}`;
      if (payload.jepa_assessment || payload.outcome) {
        renderInspectionMetrics(payload);
      }
      if (!payload.session_revoked) {
        await loadInspectionCodes();
      }
    } catch (error) {
      $("#inspection-verify-message").textContent = error.message;
    }
  });
  $("#insp-relogin-btn")?.addEventListener("click", () => {
    showLogin();
    $("#login-error").textContent = "Your session was revoked by automatic RO-TDM LOCKDOWN.";
  });
  $("#pdp-outage-form")?.addEventListener("submit", async (event) => {
    event.preventDefault(); $("#pdp-message").textContent = "";
    try {
      const r = await api("/api/monitoring/simulate-pdp-outage", { method: "POST", body: JSON.stringify({ username: $("#pdp-user").value }) });
      $("#pdp-message").textContent = `${r.username}: ${r.previous_state} → ${r.security_state} (TEST MODE)`;
      loadMonitoring();
    } catch (error) { $("#pdp-message").textContent = error.message; }
  });
  $("#restore-nonlockdown-btn")?.addEventListener("click", async () => {
    $("#recover-message").textContent = "Restoring non-LOCKDOWN state...";
    try {
      const r = await api("/api/monitoring/restore-state", { method: "POST", body: JSON.stringify({ username: $("#recover-user").value, reason: $("#recover-reason").value }) });
      $("#recover-message").textContent = `${r.username}: restored ${r.previous_state} → ${r.security_state}. Fresh login required.`;
      loadMonitoring();
    } catch (error) { $("#recover-message").textContent = error.message; }
  });
  $("#assessment-form").addEventListener("submit", async (event) => {
    event.preventDefault(); $("#assessment-message").textContent = "Running requested assessment...";
    try {
      const r = await api("/api/monitoring/assess", { method: "POST", body: JSON.stringify({ username: $("#assessment-user").value }) });
      const a = r.assessment || {};
      $("#assessment-message").textContent = a.status === "scored" && Number.isFinite(a.threat_score)
        ? `Actual threat score ${a.threat_score.toFixed(4)}; RO-TDM ${a.governance_state}; ${a.decision_allowed ? "permitted" : "denied"}.`
        : `No score: ${a.status || "uncertain"}. ${a.reason || ""}`;
      loadMonitoring();
    } catch (error) { $("#assessment-message").textContent = error.message; }
  });
  window.addEventListener("hashchange", () => { if (currentUser) navigate(location.hash.slice(1)); });
  (async () => {
    try { const s = await api("/api/session"); csrfToken = s.csrf_token; showApp(s.user); }
    catch (_) { showLogin(); }
  })();
})();
