"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  role: null, // "supervisor" | "candidate"
  exam: null,
  sharedPassword: null,
  attempt: null,
  stream: null,
  ws: null,
  waiting: false,
  command: null,
  phase: null,
  frameTimer: null,
  responseTimer: null,
  leaving: false,
};
const levelNames = {
  normal: "정상",
  notice: "관찰",
  review: "검토 필요",
  high: "높은 의심",
};
const statusNames = {
  preparing: "준비 중",
  active: "응시 중",
  finished: "제출",
  interrupted: "중단",
};
const captureCanvas = document.createElement("canvas");
let toastTimer;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined && text !== null) element.textContent = text;
  if (className) element.className = className;
  return element;
}
function badge(level) {
  return node(
    "span",
    levelNames[level] || "확인 중",
    `badge ${level || "normal"}`,
  );
}
function button(label, action, className = "quiet") {
  const element = node("button", label, className);
  element.type = "button";
  element.addEventListener("click", action);
  return element;
}
function notify(message, error = false) {
  clearTimeout(toastTimer);
  $("global-message").textContent = message;
  $("global-message").className = `toast${error ? " error" : ""}`;
  $("global-message").hidden = false;
  toastTimer = setTimeout(() => ($("global-message").hidden = true), 6500);
}
async function api(path, method = "GET", body) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 10000);
  try {
    const response = await fetch(path, {
      signal: controller.signal,
      method,
      credentials: "same-origin",
      headers: body === undefined ? {} : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const data = await response.json();
    if (!response.ok) {
      const message = Array.isArray(data.detail)
        ? data.detail.map((item) => item.msg).join(" · ")
        : data.detail;
      const error = new Error(message || "요청을 처리하지 못했습니다.");
      error.status = response.status;
      throw error;
    }
    return data;
  } catch (error) {
    if (error.name === "AbortError")
      throw new Error(
        "서버 응답이 지연됩니다. 네트워크와 서버 상태를 확인하세요.",
      );
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

function page(id) {
  for (const name of [
    "home-page",
    "dashboard",
    "workspace",
    "done-page",
    "result-page",
  ])
    $(name).hidden = name !== id;
  $("calibration-overlay").hidden = true;
  window.scrollTo({ top: 0, behavior: "instant" });
}
function setIdentity(name, role) {
  $("identity").hidden = !role;
  $("identity-name").textContent = name || "";
  $("identity-role").textContent = role || "";
}

// ── 처음 화면: 응시하기 / 감독하기 ─────────────────────────
function showHome(panel = "choice") {
  state.role = null;
  setIdentity(null, null);
  history.replaceState(null, "", "/");
  page("home-page");
  $("choice-panel").hidden = panel !== "choice";
  $("join-form").hidden = panel !== "candidate";
  $("supervisor-panel").hidden = panel !== "supervisor";
  for (const id of ["join-error", "create-error", "enter-error"])
    $(id).textContent = "";
}
$("choose-candidate").addEventListener("click", () => showHome("candidate"));
$("choose-supervisor").addEventListener("click", () => showHome("supervisor"));
document
  .querySelectorAll("[data-back]")
  .forEach((element) =>
    element.addEventListener("click", () => showHome("choice")),
  );
function setSupervisorTab(create) {
  $("create-form").hidden = !create;
  $("enter-form").hidden = create;
  $("create-tab").setAttribute("aria-selected", String(create));
  $("enter-tab").setAttribute("aria-selected", String(!create));
}
$("create-tab").addEventListener("click", () => setSupervisorTab(true));
$("enter-tab").addEventListener("click", () => setSupervisorTab(false));

async function submitForm(event, errorId, action) {
  event.preventDefault();
  const submit = event.target.querySelector('[type="submit"]');
  submit.disabled = true;
  $(errorId).textContent = "";
  try {
    await action();
  } catch (error) {
    $(errorId).textContent = error.message;
  } finally {
    submit.disabled = false;
  }
}
$("join-form").addEventListener("submit", (event) =>
  submitForm(event, "join-error", async () => {
    const attempt = await api("/api/candidate/join", "POST", {
      number: $("join-number").value.trim(),
      password: $("join-password").value,
      name: $("join-name").value.trim(),
    });
    $("join-password").value = "";
    openWorkspace(attempt);
  }),
);
$("create-form").addEventListener("submit", (event) =>
  submitForm(event, "create-error", async () => {
    const candidatePassword = $("exam-candidate-password").value;
    const exam = await api("/api/exams", "POST", {
      title: $("exam-title").value.trim(),
      seconds: Number($("exam-minutes").value) * 60,
      candidate_password: candidatePassword,
      supervisor_password: $("exam-supervisor-password").value,
    });
    $("exam-supervisor-password").value = "";
    $("exam-candidate-password").value = "";
    state.sharedPassword = candidatePassword;
    await showDashboard();
    notify(`시험번호 ${exam.number}가 만들어졌습니다. 응시자에게 공유하세요.`);
  }),
);
$("enter-form").addEventListener("submit", (event) =>
  submitForm(event, "enter-error", async () => {
    await api("/api/supervisor/login", "POST", {
      number: $("enter-number").value.trim(),
      password: $("enter-password").value,
    });
    $("enter-password").value = "";
    state.sharedPassword = null;
    await showDashboard();
  }),
);
$("logout").addEventListener("click", async () => {
  if (
    state.stream &&
    !window.confirm(
      "연결을 종료하고 나갈까요? 진행 중인 응시는 중단으로 기록됩니다.",
    )
  )
    return;
  state.leaving = true;
  stopCamera();
  try {
    await api(
      state.role === "supervisor"
        ? "/api/supervisor/logout"
        : "/api/candidate/logout",
      "POST",
    );
  } catch (error) {
    notify(error.message, true);
  }
  state.sharedPassword = null;
  showHome();
});

// ── 감독 화면 ─────────────────────────────────────────────
async function showDashboard() {
  state.role = "supervisor";
  history.replaceState(null, "", "/#supervisor");
  page("dashboard");
  await refreshDashboard();
}
function isRisk(attempt) {
  // 보정 단계에서 취소한 응시(시험 시작 전 종료)는 위험군에서 뺀다.
  const startedThenCut =
    attempt.status === "interrupted" &&
    attempt.live?.note !== "시험 시작 전 종료";
  return startedThenCut || ["review", "high"].includes(attempt.live?.level);
}
function departure(value) {
  return value
    ? `${value.count || 0}회 · ${((value.total_ms || 0) / 1000).toFixed(1)}초`
    : "-";
}
function attemptRow(attempt) {
  const row = node("tr");
  const live = attempt.live || {};
  const name = node("td");
  name.append(node("strong", attempt.candidate_name));
  const level = node("td");
  level.append(badge(live.level));
  row.append(
    name,
    node("td", statusNames[attempt.status] || attempt.status),
    level,
    node("td", departure(live.gaze)),
    node("td", departure(live.seat)),
    node(
      "td",
      new Date(attempt.created * 1000).toLocaleString("ko-KR", {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      }),
    ),
  );
  const action = node("td");
  action.append(
    button("기록 보기", () =>
      showResult(attempt.id).catch((error) => notify(error.message, true)),
    ),
  );
  row.append(action);
  return row;
}
async function refreshDashboard() {
  const { exam, attempts } = await api("/api/supervisor");
  state.exam = exam;
  setIdentity(`시험번호 ${exam.number}`, "감독관");
  $("dashboard-title").textContent = exam.title;
  $("exam-state").textContent = exam.accepting ? "시험 진행 중" : "시험 종료";
  $("dashboard-description").textContent =
    `${Math.round(exam.seconds / 60)}분 시험 · ${new Date(exam.created * 1000).toLocaleString("ko-KR")} 개설` +
    (exam.accepting ? "" : " · 새 응시자 입장이 닫혔습니다.");
  $("end-exam").hidden = !exam.accepting;
  $("exam-number").textContent = exam.number;
  $("share-password").hidden = !state.sharedPassword;
  $("exam-password").textContent = state.sharedPassword || "";
  $("share-note").hidden = Boolean(state.sharedPassword);
  $("download-chains").href = "/api/supervisor/chains.txt";

  const counts = { high: 0, review: 0, notice: 0, normal: 0 };
  let ongoing = 0;
  for (const attempt of attempts) {
    if (["preparing", "active"].includes(attempt.status)) ongoing += 1;
    const level = attempt.live?.level || "normal";
    counts[level] = (counts[level] || 0) + 1;
  }
  $("stat-row").replaceChildren(
    ...[
      ["전체 응시자", attempts.length, ""],
      ["진행 중", ongoing, ""],
      ["높은 의심", counts.high, "high"],
      ["검토 필요", counts.review, "review"],
      ["관찰", counts.notice, "notice"],
    ].map(([label, value, level]) => {
      const card = node("div", null, `stat ${level}`);
      card.append(node("span", label), node("strong", String(value)));
      return card;
    }),
  );
  const risky = attempts.filter(isRisk);
  $("risk-list").replaceChildren(...risky.map(attemptRow));
  $("no-risk").hidden = risky.length > 0;
  $("attempt-list").replaceChildren(...attempts.map(attemptRow));
  $("no-attempts").hidden = attempts.length > 0;
}
$("refresh").addEventListener("click", () =>
  refreshDashboard().catch((error) => notify(error.message, true)),
);
$("end-exam").addEventListener("click", async () => {
  if (
    !window.confirm(
      "시험을 종료할까요? 새 응시자는 입장할 수 없습니다. 이미 응시 중인 사람은 시간이 끝나거나 제출할 때까지 기록됩니다.",
    )
  )
    return;
  try {
    await api("/api/supervisor/end", "POST");
    await refreshDashboard();
    notify("시험을 종료했습니다. 체인값 txt를 내려받아 보관하세요.");
  } catch (error) {
    notify(error.message, true);
  }
});
$("copy-number").addEventListener("click", async () => {
  const text = state.exam?.number || "";
  try {
    await navigator.clipboard.writeText(text);
    notify("시험번호를 복사했습니다.");
  } catch {
    notify(`시험번호: ${text}`);
  }
});

// ── 응시 화면 ─────────────────────────────────────────────
function openWorkspace(attempt) {
  stopCamera();
  state.attempt = attempt;
  state.phase = null;
  state.leaving = false;
  state.role = "candidate";
  history.replaceState(null, "", "/");
  setIdentity(attempt.candidate_name, "응시자");
  page("workspace");
  $("workspace-title").textContent = attempt.title;
  $("workspace-step").textContent = "응시 준비";
  $("workspace-copy").textContent =
    "카메라 확인, 점 보정, 집중 구역 확인 순서로 준비합니다.";
  $("camera-consent-label").hidden = false;
  $("camera-consent").checked = false;
  $("connect-camera").hidden = false;
  $("connect-camera").disabled = false;
  $("camera-placeholder").hidden = false;
  $("recalibrate").disabled = true;
  $("start-exam").disabled = true;
  $("finish-exam").hidden = true;
  $("leave-workspace").textContent = "준비 취소";
  $("remaining-time").textContent = formatTime(attempt.seconds);
  $("tracking-state").textContent = "연결 전";
  $("zone-state").textContent = "보정 전";
  $("zone-values").textContent =
    "보정이 끝나면 가로·세로 범위를 확인할 수 있습니다.";
  $("live-message").textContent = "카메라를 연결하고 안내에 따라 보정하세요.";
  setSteps("camera");
  drawZone(null, null);
}
function setSteps(current) {
  const steps = ["camera", "calibration", "ready", "exam"],
    index = steps.indexOf(current);
  steps.forEach(
    (step, i) =>
      ($("step-" + step).className =
        i === index ? "current" : i < index ? "done" : ""),
  );
}
$("connect-camera").addEventListener("click", async () => {
  if (!$("camera-consent").checked) {
    notify("카메라 전송 안내를 확인하고 동의해 주세요.", true);
    return;
  }
  $("connect-camera").disabled = true;
  try {
    if (!navigator.mediaDevices?.getUserMedia)
      throw new Error("카메라는 HTTPS 또는 localhost에서 사용할 수 있습니다.");
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 10, max: 15 },
      },
      audio: false,
    });
    $("video").srcObject = state.stream;
    $("calibration-video").srcObject = state.stream;
    await $("video").play();
    $("camera-placeholder").hidden = true;
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    state.ws = new WebSocket(
      `${scheme}://${location.host}/ws/attempts/${state.attempt.id}`,
    );
    state.waiting = true;
    armResponseTimeout(state.ws);
    const socket = state.ws;
    state.ws.onmessage = async (event) => {
      if (socket !== state.ws) return;
      clearTimeout(state.responseTimer);
      state.waiting = false;
      const data = JSON.parse(event.data);
      if (data.type === "error") {
        notify(data.detail, true);
        state.leaving = true;
        stopCamera();
        await showCandidateEnd();
        return;
      }
      renderState(data);
      if (data.phase === "finished") {
        state.leaving = true;
        stopCamera();
        await showCandidateEnd();
        return;
      }
      sendNext();
    };
    state.ws.onerror = () =>
      notify("서버 연결에 실패했습니다. 서버 상태를 확인하세요.", true);
    state.ws.onclose = () => {
      if (!state.leaving && state.stream) {
        state.leaving = true;
        stopCamera();
        showCandidateEnd();
      }
    };
    $("connect-camera").hidden = true;
    $("camera-consent-label").hidden = true;
  } catch (error) {
    stopCamera();
    $("connect-camera").disabled = false;
    $("connect-camera").hidden = false;
    notify(
      error.name === "NotAllowedError"
        ? "카메라 사용이 허용되지 않았습니다. 브라우저의 이 사이트 카메라 권한을 확인하세요."
        : error.message,
      true,
    );
  }
});
function armResponseTimeout(ws) {
  clearTimeout(state.responseTimer);
  state.responseTimer = setTimeout(() => {
    if (ws !== state.ws || state.leaving) return;
    state.leaving = true;
    stopCamera();
    notify(
      "서버 응답이 끊겨 측정을 종료했습니다. 감독관에게 연결 상태를 확인하세요.",
      true,
    );
    showCandidateEnd();
  }, 12000);
}
function sendNext() {
  clearTimeout(state.frameTimer);
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN || state.waiting)
    return;
  if (state.command) {
    const type = state.command;
    state.command = null;
    state.waiting = true;
    armResponseTimeout(state.ws);
    state.ws.send(JSON.stringify({ type }));
    return;
  }
  state.frameTimer = setTimeout(async () => {
    if (
      !state.ws ||
      state.ws.readyState !== WebSocket.OPEN ||
      state.waiting ||
      !state.stream
    )
      return;
    const video = $("video"),
      ws = state.ws;
    if (!video.videoWidth) {
      sendNext();
      return;
    }
    captureCanvas.width = Math.min(video.videoWidth, 640);
    captureCanvas.height = Math.round(
      (video.videoHeight * captureCanvas.width) / video.videoWidth,
    );
    captureCanvas
      .getContext("2d")
      .drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
    state.waiting = true;
    const blob = await new Promise((resolve) =>
      captureCanvas.toBlob(resolve, "image/jpeg", 0.65),
    );
    if (ws !== state.ws || ws.readyState !== WebSocket.OPEN) return;
    if (!blob) {
      state.waiting = false;
      notify("웹캠 프레임을 만들지 못했습니다.", true);
      stopCamera();
      return;
    }
    armResponseTimeout(ws);
    ws.send(blob);
  }, 80);
}
function command(type) {
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
  state.command = type;
  sendNext();
}
$("start-exam").addEventListener("click", () => {
  $("start-exam").disabled = true;
  command("start");
});
$("recalibrate").addEventListener("click", () => {
  $("recalibrate").disabled = true;
  command("recalibrate");
});
$("finish-exam").addEventListener("click", () => {
  if (window.confirm("응시를 종료하고 현재까지의 기록을 제출할까요?")) {
    $("finish-exam").disabled = true;
    command("finish");
  }
});
async function leaveWorkspace() {
  if (state.phase === "exam") {
    if (window.confirm("응시를 종료하고 현재까지의 기록을 제출할까요?"))
      command("finish");
    return;
  }
  if (
    !window.confirm(
      "응시 준비를 취소할까요? 다시 응시하려면 시험번호와 응시 비밀번호로 다시 입장해야 합니다.",
    )
  )
    return;
  state.leaving = true;
  stopCamera();
  try {
    await api("/api/candidate/logout", "POST");
  } catch {
    // 세션이 이미 만료돼도 처음 화면으로 돌아간다.
  }
  showHome();
}
async function showCandidateEnd() {
  page("done-page");
  $("done-title").textContent = "응시 연결 상태를 확인하고 있습니다.";
  $("done-message").textContent =
    "카메라는 종료되었습니다. 연결이 끊겼다면 감독관에게 문의하세요.";
  let attempt = null;
  try {
    attempt = await api("/api/candidate");
  } catch {
    // 세션을 확인하지 못하면 중단 안내를 보여 준다.
  }
  if (state.role !== "candidate" || $("done-page").hidden) return;
  const submitted = attempt?.status === "finished";
  $("done-icon").textContent = submitted ? "✓" : "!";
  $("done-icon").className = `done-icon${submitted ? "" : " warn"}`;
  $("done-title").textContent = submitted
    ? "응시가 제출되었습니다."
    : "응시 연결이 종료되었습니다.";
  $("done-message").textContent = submitted
    ? "제출 기록이 저장되었습니다. 이 창을 닫아도 됩니다."
    : "카메라 또는 네트워크 연결이 끊겼습니다. 감독관에게 문의하세요.";
}
$("done-home").addEventListener("click", async () => {
  try {
    await api("/api/candidate/logout", "POST");
  } catch {
    // 이미 만료된 세션이어도 처음 화면으로 돌아간다.
  }
  showHome();
});
$("leave-workspace").addEventListener("click", leaveWorkspace);
$("cancel-calibration").addEventListener("click", leaveWorkspace);
function stopCamera() {
  clearTimeout(state.frameTimer);
  clearTimeout(state.responseTimer);
  state.command = null;
  state.waiting = false;
  const ws = state.ws;
  state.ws = null;
  if (ws) {
    ws.onclose = null;
    ws.close();
  }
  if (state.stream) state.stream.getTracks().forEach((track) => track.stop());
  state.stream = null;
  $("video").srcObject = null;
  $("calibration-video").srcObject = null;
  $("calibration-overlay").hidden = true;
  const canvas = $("iris-overlay");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
}
function formatTime(seconds) {
  const value = Math.max(0, Math.ceil(seconds || 0));
  return `${String(Math.floor(value / 60)).padStart(2, "0")}:${String(value % 60).padStart(2, "0")}`;
}
function renderState(data) {
  state.phase = data.phase;
  const labels = {
    waiting: "측정 대기",
    no_face: "얼굴 미검출",
    eyes_unavailable: "눈 정보 확인 중",
    eyes_closed: "눈 감음 관측",
    tracking: "측정 중",
  };
  $("tracking-state").textContent = labels[data.tracking] || "측정 대기";
  $("tracking-state").className =
    `badge ${data.tracking === "tracking" ? "normal" : "notice"}`;
  $("remaining-time").textContent = formatTime(data.remaining_seconds);
  drawZone(data.zone, data.pupil);
  drawIris(data.iris || []);
  if (data.calibration_error) notify(data.calibration_error, true);
  $("calibration-overlay").hidden = data.phase !== "calibrating";
  if (data.phase === "calibrating") {
    setSteps("calibration");
    const cal = data.calibration;
    $("calibration-title").textContent =
      `5점 보정 · ${cal.index + 1}/${cal.total}${cal.retries ? ` · 다시 측정 ${cal.retries}회` : ""}`;
    if (cal.target) {
      $("calibration-dot").style.left = `${cal.target[0] * 100}%`;
      $("calibration-dot").style.top = `${cal.target[1] * 100}%`;
    }
    $("calibration-progress").value = cal.progress;
    $("calibration-notice").textContent =
      data.tracking === "tracking"
        ? "측정 중입니다. 점을 계속 바라보세요."
        : "얼굴과 눈이 잘 보이도록 카메라 정면을 확인해 주세요.";
    $("live-message").textContent =
      "화면의 점을 따라 개인 집중 구역을 측정하고 있습니다.";
  } else if (data.phase === "ready") {
    setSteps("ready");
    $("zone-state").textContent = "보정 완료";
    $("recalibrate").disabled = false;
    $("start-exam").disabled = false;
    $("live-message").textContent =
      "화면을 바라보며 점이 상자 안에 머무는지 확인하세요. 불안정하면 다시 보정할 수 있습니다.";
  } else if (data.phase === "exam") {
    setSteps("exam");
    $("workspace-step").textContent = "응시 중";
    $("workspace-copy").textContent =
      "시험에 집중하세요. 영상은 저장하지 않습니다.";
    $("leave-workspace").textContent = "응시 종료";
    $("finish-exam").hidden = false;
    $("finish-exam").disabled = false;
    $("start-exam").disabled = true;
    $("recalibrate").disabled = true;
    $("live-message").textContent =
      data.tracking === "tracking"
        ? "카메라가 정상적으로 연결되어 있습니다."
        : "얼굴과 눈이 카메라에 잘 보이도록 자세를 확인해 주세요.";
  }
  if (data.phase === "exam" && data.posture_check)
    $("live-message").textContent =
      "보정 때와 자세가 달라졌습니다. 카메라 정면과 앉은 거리를 확인하세요.";
  else if (data.phase === "exam" && data.tracking === "eyes_closed")
    $("live-message").textContent =
      "눈 감음이 관측되었습니다. 다시 눈을 뜨면 측정을 계속합니다.";
  if (data.zone)
    $("zone-values").textContent =
      `가로 ${data.zone.x_min.toFixed(3)} ~ ${data.zone.x_max.toFixed(3)} · 세로 ${data.zone.y_min.toFixed(3)} ~ ${data.zone.y_max.toFixed(3)} (눈 안 상대 위치)`;
}
function drawIris(points) {
  const canvas = $("iris-overlay"),
    video = $("video"),
    ctx = canvas.getContext("2d");
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#e8cf6e";
  for (const [x, y] of points) {
    ctx.beginPath();
    ctx.arc(x * canvas.width, y * canvas.height, 3, 0, Math.PI * 2);
    ctx.fill();
  }
}
function drawZone(zone, pupil) {
  const canvas = $("zone-canvas"),
    ctx = canvas.getContext("2d"),
    w = canvas.width,
    h = canvas.height,
    pad = 32;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#f7f8f8";
  ctx.fillRect(0, 0, w, h);
  const xmin = Math.min(0, (zone?.x_min || 0) - 0.08),
    xmax = Math.max(1, (zone?.x_max || 1) + 0.08);
  const ymin = Math.min(0, (zone?.y_min || 0) - 0.08),
    ymax = Math.max(1, (zone?.y_max || 1) + 0.08);
  const x = (value) => pad + ((value - xmin) / (xmax - xmin)) * (w - pad * 2),
    y = (value) => pad + ((value - ymin) / (ymax - ymin)) * (h - pad * 2);
  ctx.strokeStyle = "#dfe3e5";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const a = pad + (i * (w - pad * 2)) / 4,
      b = pad + (i * (h - pad * 2)) / 4;
    ctx.beginPath();
    ctx.moveTo(a, pad);
    ctx.lineTo(a, h - pad);
    ctx.moveTo(pad, b);
    ctx.lineTo(w - pad, b);
    ctx.stroke();
  }
  if (zone) {
    ctx.fillStyle = "#33414c12";
    ctx.strokeStyle = "#596773";
    ctx.lineWidth = 2;
    ctx.fillRect(
      x(zone.x_min),
      y(zone.y_min),
      x(zone.x_max) - x(zone.x_min),
      y(zone.y_max) - y(zone.y_min),
    );
    ctx.strokeRect(
      x(zone.x_min),
      y(zone.y_min),
      x(zone.x_max) - x(zone.x_min),
      y(zone.y_max) - y(zone.y_min),
    );
  } else {
    ctx.fillStyle = "#68737c";
    ctx.font = "16px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("5점 보정 후 집중 구역이 표시됩니다", w / 2, h / 2);
  }
  if (pupil && pupil.every(Number.isFinite)) {
    const inside =
      zone &&
      pupil[0] >= zone.x_min &&
      pupil[0] <= zone.x_max &&
      pupil[1] >= zone.y_min &&
      pupil[1] <= zone.y_max;
    ctx.fillStyle = inside ? "#356b58" : "#9c6c28";
    ctx.beginPath();
    ctx.arc(
      Math.max(pad, Math.min(w - pad, x(pupil[0]))),
      Math.max(pad, Math.min(h - pad, y(pupil[1]))),
      6,
      0,
      Math.PI * 2,
    );
    ctx.fill();
  }
}
function renderAuxiliary(aux) {
  const valid = aux && typeof aux === "object" && !Array.isArray(aux);
  $("auxiliary-panel").hidden = !valid;
  $("auxiliary-values").replaceChildren();
  renderGazeEngine(valid ? aux.gaze_engine : null);
  if (!valid) return;
  const count = (v) =>
    Number.isFinite(v) && v >= 0 ? `${v}회` : "측정값 없음";
  const seconds = (v) =>
    Number.isFinite(v) && v >= 0 ? `${(v / 1000).toFixed(1)}초` : "측정값 없음";
  const ratio =
    Number.isFinite(aux.perclos_last) &&
    aux.perclos_last >= 0 &&
    aux.perclos_last <= 1
      ? `${(aux.perclos_last * 100).toFixed(1)}% (유효 관측 ${seconds(aux.perclos_observed_ms)})`
      : "유효 관측 부족";
  const directions = aux.departure_directions;
  const direction =
    directions && typeof directions === "object" && directions.dominant
      ? `${directions.dominant}${directions.repeated_direction ? " · 반복 관측" : ""}`
      : "기록 없음";
  const entries = [
    ["관측된 깜빡임", count(aux.blink_count)],
    ["긴 눈 감음", count(aux.long_eye_closures)],
    [
      "머리 방향 변화",
      `${count(aux.head_turn_count)} · ${seconds(aux.head_turn_total_ms)}`,
    ],
    ["자세 확인 안내", count(aux.recalibration_recommended)],
    ["눈 감음 시간 비율 (참고)", ratio],
    ["주로 벗어난 방향 (참고)", direction],
  ];
  for (const [label, value] of entries) {
    const entry = node("div");
    entry.append(node("dt", label), node("dd", value));
    $("auxiliary-values").append(entry);
  }
  $("auxiliary-quality").textContent = aux.low_sample_rate
    ? "측정 속도가 낮거나 표본이 부족해 짧은 깜빡임·빠른 시선 이동은 누락될 수 있습니다. 눈 감음 비율은 관측 가능한 시간만 계산합니다."
    : "웹캠·조명·통신 상태에 따라 측정이 누락될 수 있습니다. 이 값은 인지 상태나 부정행위 확률을 뜻하지 않습니다.";
}

const engineStates = {
  N: ["화면 안", "on"],
  F: ["화면 밖", "off"],
  C: ["눈 감음", "closed"],
  U: ["판정 보류", "uncertain"],
  M: ["얼굴 미검출", "missing"],
};
function renderGazeEngine(engine) {
  const valid = engine && typeof engine === "object" && !Array.isArray(engine);
  $("gaze-engine").hidden = !valid;
  if (!valid) return;
  const judging = engine.mode === "enhanced";
  $("gaze-engine-mode").textContent = !engine.available
    ? `사용하지 않음 · ${engine.error || "보정 전입니다."}`
    : judging
      ? "이 엔진이 시선 이탈과 얼굴 미검출을 판정합니다. 기존 판정은 비교용입니다."
      : "비교용입니다. 위의 판정은 기존 방식이 했습니다.";
  const recent = typeof engine.recent === "string" ? engine.recent : "";
  $("gaze-engine-strip").replaceChildren(
    ...[...recent].map((code) => {
      const [label, name] = engineStates[code] || engineStates.U;
      const cell = node("span", null, `state-${name}`);
      cell.title = label;
      return cell;
    }),
  );
  const seen = [...new Set(recent)].filter((code) => engineStates[code]);
  $("gaze-engine-strip").setAttribute(
    "aria-label",
    `최근 상태: ${seen.map((code) => `${engineStates[code][0]} ${[...recent].filter((c) => c === code).length}초`).join(", ") || "기록 없음"}`,
  );
  $("gaze-engine-legend").replaceChildren(
    ...(seen.length ? [node("span", `마지막 ${recent.length}초`)] : []),
    ...seen.map((code) => {
      const [label, name] = engineStates[code];
      const item = node("span");
      item.append(node("i", null, `state-${name}`), label);
      return item;
    }),
  );
  const metric = (m) =>
    m && Number.isFinite(m.count) && Number.isFinite(m.total_ms)
      ? `${m.count}회 · ${(m.total_ms / 1000).toFixed(1)}초`
      : "측정값 없음";
  const entries = [
    ["시선 이탈: 새 엔진", metric(engine.enhanced?.gaze)],
    ["시선 이탈: 기존", metric(engine.legacy?.gaze)],
    [
      "시선을 판정한 시간 비율",
      Number.isFinite(engine.coverage)
        ? `${(engine.coverage * 100).toFixed(1)}%`
        : "측정값 없음",
    ],
    [
      "판정 보류 시간",
      Number.isFinite(engine.uncertain_ms)
        ? `${(engine.uncertain_ms / 1000).toFixed(1)}초`
        : "측정값 없음",
    ],
  ];
  $("gaze-engine-values").replaceChildren(
    ...(engine.available ? entries : []).map(([label, value]) => {
      const entry = node("div");
      entry.append(node("dt", label), node("dd", value));
      return entry;
    }),
  );
}

async function showResult(id) {
  const record = await api(`/api/supervisor/attempts/${id}`);
  page("result-page");
  $("result-title").textContent = record.title;
  $("result-meta").textContent =
    `${record.candidate_name} · ${new Date(record.created * 1000).toLocaleString("ko-KR")} · ${statusNames[record.status]}`;
  const rawSummary = record.footer ? record.footer.summary : record.live;
  const summary =
    rawSummary && typeof rawSummary === "object" && !Array.isArray(rawSummary)
      ? rawSummary
      : {};
  const damagedSummary = Boolean(record.footer) && rawSummary !== summary;
  $("result-level").replaceChildren(
    badge(record.integrity.valid ? summary.level : "review"),
  );
  $("result-summary").textContent = damagedSummary
    ? "종료 요약이 손상되어 표시할 수 없습니다. 아래 서버 기록 검증 결과를 확인하세요."
    : `${record.status === "interrupted" ? "측정이 중단되어 전체 응시의 상태를 판단할 수 없습니다. · " : ""}시선 이탈 ${summary.gaze?.count || 0}회 / ${((summary.gaze?.total_ms || 0) / 1000).toFixed(1)}초 · 얼굴 미검출 ${summary.seat?.count || 0}회 / ${((summary.seat?.total_ms || 0) / 1000).toFixed(1)}초${summary.note ? ` · ${summary.note}` : ""}`;
  renderAuxiliary(summary.auxiliary);
  const integrity = record.integrity;
  $("integrity-title").textContent = !integrity.valid
    ? "기록 변경 확인 필요"
    : integrity.complete
      ? "체인 검증 통과"
      : "진행 중 기록 · 종료 전";
  $("integrity-detail").textContent = !integrity.valid
    ? integrity.problems.join(" ")
    : integrity.complete
      ? "시작 정보부터 각 이벤트와 종료 기록까지 서버에서 체인을 다시 계산했습니다."
      : "아직 종료 기록이 없습니다. 현재 저장된 이벤트만 검증했습니다.";
  $("event-list").replaceChildren();
  if (!record.events.length)
    $("event-list").append(
      node("div", "아직 기록된 이벤트가 없습니다.", "empty muted"),
    );
  for (const entry of record.events) {
    const p = entry.payload,
      card = node("article", null, "event-row");
    const names = {
      session_started: "시험 시작",
      gaze: "시선 이탈",
      seat: "얼굴 미검출 구간",
      connection_lost: "측정 연결 중단",
      eye_closure: "긴 눈 감음",
      head_turn: "머리 방향 변화",
      posture_change: "보정 자세 변화",
      compare_gaze: "시선 이탈 (비교용 판정)",
      compare_seat: "얼굴 미검출 구간 (비교용 판정)",
      gaze_uncertain: "시선 판정 보류",
    };
    const isAuxiliary = [
      "eye_closure",
      "head_turn",
      "posture_change",
      "compare_gaze",
      "compare_seat",
      "gaze_uncertain",
    ].includes(p.kind);
    const level =
      p.kind === "connection_lost"
        ? "review"
        : (p.duration_ms || 0) >=
            (record.header.criteria?.suspicious_total_ms || 30000) * 2
          ? "high"
          : (p.duration_ms || 0) >=
              (record.header.criteria?.suspicious_total_ms || 30000)
            ? "review"
            : p.kind === "session_started"
              ? "normal"
              : "notice";
    card.append(
      node("span", formatTime((p.start_ms || 0) / 1000), "event-time"),
    );
    const content = node("div", null, "event-content");
    content.append(
      isAuxiliary ? node("span", "참고", "badge") : badge(level),
      node("h3", names[p.kind] || p.kind),
    );
    content.append(
      node(
        "p",
        isAuxiliary
          ? `${p.duration_ms != null ? `관측 ${(p.duration_ms / 1000).toFixed(1)}초 · ` : ""}의심 단계에 반영하지 않는 보조 기록${p.reason ? ` · ${p.reason}` : ""}`
          : p.duration_ms != null
            ? `지속 ${(p.duration_ms / 1000).toFixed(1)}초 · 저장된 판정 기준을 초과한 구간`
            : p.kind === "session_started"
              ? "개인 보정 결과를 확인하고 응시를 시작했습니다."
              : "연결 중단은 얼굴 미검출과 별도로 기록합니다. 원인 확인이 필요합니다.",
      ),
    );
    const details = node("details"),
      title = node(
        "summary",
        entry.valid ? "검증 근거 보기" : "체인 불일치 확인",
      );
    details.append(
      title,
      node(
        "pre",
        JSON.stringify(
          { event: p, chain: entry.chain, valid: entry.valid },
          null,
          2,
        ),
      ),
    );
    content.append(details);
    card.append(content);
    $("event-list").append(card);
  }
  $("chain-details").textContent = JSON.stringify(
    {
      criteria: record.header.criteria,
      risk_policy: record.header.risk_policy,
      final_chain: record.final_chain,
      footer: record.footer,
    },
    null,
    2,
  );
}
$("back-dashboard").addEventListener("click", () =>
  showDashboard().catch((error) => notify(error.message, true)),
);
setInterval(() => {
  if (state.role === "supervisor" && !$("dashboard").hidden)
    refreshDashboard().catch(() => {});
}, 5000);
window.addEventListener("beforeunload", () => {
  stopCamera();
});
async function resumeSupervisor() {
  await showDashboard();
  return true;
}
async function resumeCandidate() {
  const attempt = await api("/api/candidate");
  if (attempt.status === "preparing") openWorkspace(attempt);
  else {
    state.role = "candidate";
    await showCandidateEnd();
  }
  return true;
}
(async () => {
  // 한 브라우저에서 감독 탭과 응시 탭을 함께 쓸 수 있도록 #supervisor로 우선순위를 정한다.
  const order =
    location.hash === "#supervisor"
      ? [resumeSupervisor, resumeCandidate]
      : [resumeCandidate, resumeSupervisor];
  for (const resume of order) {
    try {
      if (await resume()) return;
    } catch {
      // 해당 역할의 세션이 없으면 다음 역할을 확인한다.
    }
  }
  showHome();
})();
