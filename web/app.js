"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  user: null,
  register: false,
  attempt: null,
  stream: null,
  ws: null,
  waiting: false,
  command: null,
  phase: null,
  frameTimer: null,
  leaving: false,
};
const levelNames = {
  normal: "정상",
  notice: "관찰",
  review: "검토 필요",
  high: "높은 의심",
};
const modeNames = {
  auto: "자동 기록",
  live: "실시간 현황",
  practice: "혼자 연습",
};
const statusNames = {
  preparing: "준비 중",
  active: "응시 중",
  finished: "종료",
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
  const response = await fetch(path, {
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
    throw new Error(message || "요청을 처리하지 못했습니다.");
  }
  return data;
}
function page(id) {
  for (const name of ["auth-page", "dashboard", "workspace", "result-page"])
    $(name).hidden = name !== id;
  $("calibration-overlay").hidden = true;
  window.scrollTo({ top: 0, behavior: "instant" });
}
function setAuthMode(register) {
  state.register = register;
  $("registration-fields").hidden = !register;
  $("name").required = register;
  $("login-tab").setAttribute("aria-selected", String(!register));
  $("register-tab").setAttribute("aria-selected", String(register));
  $("auth-heading").textContent = register
    ? "함께 사용할 계정 만들기"
    : "다시 오셨군요";
  $("auth-description").textContent = register
    ? "담당할 역할을 선택하세요. 각 역할의 기록은 분리됩니다."
    : "사용 중인 계정으로 이어서 진행하세요.";
  $("auth-submit").textContent = register ? "계정 만들고 시작" : "로그인";
  $("password").autocomplete = register ? "new-password" : "current-password";
  $("auth-error").textContent = "";
}
$("login-tab").addEventListener("click", () => setAuthMode(false));
$("register-tab").addEventListener("click", () => setAuthMode(true));
$("auth-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("auth-submit").disabled = true;
  $("auth-error").textContent = "";
  try {
    const credentials = {
      username: $("username").value.trim(),
      password: $("password").value,
    };
    if (state.register)
      await api("/api/auth/register", "POST", {
        ...credentials,
        name: $("name").value.trim(),
        role: document.querySelector('input[name="role"]:checked').value,
      });
    state.user = await api("/api/auth/login", "POST", credentials);
    $("password").value = "";
    await showDashboard();
  } catch (error) {
    $("auth-error").textContent = error.message;
  } finally {
    $("auth-submit").disabled = false;
  }
});
$("logout").addEventListener("click", async () => {
  if (
    state.stream &&
    !window.confirm(
      "연결을 종료하고 로그아웃할까요? 진행 중인 응시는 중단으로 기록됩니다.",
    )
  )
    return;
  stopCamera();
  try {
    await api("/api/auth/logout", "POST");
  } catch (error) {
    notify(error.message, true);
    return;
  }
  state.user = null;
  $("identity").hidden = true;
  page("auth-page");
});
async function showDashboard() {
  page("dashboard");
  $("identity").hidden = false;
  $("identity-name").textContent = `${state.user.name} 님`;
  const supervisor = state.user.role === "supervisor";
  $("identity-role").textContent = supervisor ? "감독관" : "응시자";
  $("dashboard-eyebrow").textContent = supervisor
    ? "감독관 워크스페이스"
    : "응시자 워크스페이스";
  $("dashboard-title").textContent = supervisor
    ? "시험과 응시 현황"
    : "나의 응시 공간";
  $("dashboard-description").textContent = supervisor
    ? "시험을 개설하고, 검토할 정황이 있는 기록부터 살펴보세요."
    : "참여 코드를 입력하거나 혼자 연습을 시작하세요.";
  $("record-title").textContent = supervisor
    ? "응시 현황과 검토 목록"
    : "나의 응시 기록";
  $("candidate-actions").hidden = supervisor;
  $("supervisor-actions").hidden = !supervisor;
  await refreshDashboard();
}
async function refreshDashboard() {
  const [attempts, exams] = await Promise.all([
    api("/api/attempts"),
    state.user.role === "supervisor" ? api("/api/exams") : Promise.resolve([]),
  ]);
  $("exam-list").replaceChildren();
  for (const exam of exams) {
    const card = node("article", null, "card");
    card.append(
      node("span", modeNames[exam.mode], "eyebrow"),
      node("h3", exam.title),
      node("span", exam.code, "exam-code"),
    );
    const footer = node("div", null, "exam-card-footer");
    footer.append(
      node(
        "span",
        `${Math.round(exam.seconds / 60)}분 · ${exam.accepting ? "접수 중" : "접수 종료"}`,
        "small muted",
      ),
    );
    const actions = node("div", null, "button-row");
    actions.append(
      button("코드 복사", async () => {
        try {
          await navigator.clipboard.writeText(exam.code);
          notify("참여 코드를 복사했습니다.");
        } catch {
          notify(`참여 코드: ${exam.code}`);
        }
      }),
    );
    if (exam.accepting)
      actions.append(
        button("접수 종료", async () => {
          if (
            !window.confirm(
              "신규 참여 접수를 종료할까요? 이미 진행 중인 응시는 계속됩니다.",
            )
          )
            return;
          try {
            await api(`/api/exams/${exam.id}/close`, "POST");
            await refreshDashboard();
          } catch (error) {
            notify(error.message, true);
          }
        }),
      );
    footer.append(actions);
    card.append(footer);
    $("exam-list").append(card);
  }
  $("attempt-list").replaceChildren();
  $("no-attempts").hidden = attempts.length > 0;
  for (const attempt of attempts) {
    const row = node("tr");
    const title = node("td");
    title.append(
      node("strong", attempt.title),
      node("small", attempt.candidate_name),
    );
    row.append(
      title,
      node("td", modeNames[attempt.mode] || attempt.mode),
      node("td", statusNames[attempt.status] || attempt.status),
    );
    const level = node("td");
    level.append(badge(attempt.live?.level));
    row.append(level);
    row.append(
      node(
        "td",
        new Date(attempt.created * 1000).toLocaleString("ko-KR", {
          month: "numeric",
          day: "numeric",
          hour: "2-digit",
          minute: "2-digit",
        }),
      ),
    );
    const action = node("td");
    if (
      attempt.status === "preparing" &&
      state.user.id === attempt.candidate_id
    )
      action.append(button("준비 계속", () => openWorkspace(attempt)));
    else
      action.append(
        button("기록 보기", () =>
          showResult(attempt.id).catch((error) => notify(error.message, true)),
        ),
      );
    row.append(action);
    $("attempt-list").append(row);
  }
}
$("refresh").addEventListener("click", () =>
  refreshDashboard().catch((error) => notify(error.message, true)),
);
$("join-form").addEventListener("submit", (event) => {
  event.preventDefault();
  createAttempt({ code: $("join-code").value.trim() });
});
$("practice-form").addEventListener("submit", (event) => {
  event.preventDefault();
  createAttempt({ seconds: Number($("practice-minutes").value) });
});
async function createAttempt(body) {
  try {
    openWorkspace(await api("/api/attempts", "POST", body));
  } catch (error) {
    notify(error.message, true);
  }
}
$("exam-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    await api("/api/exams", "POST", {
      title: $("exam-title").value.trim(),
      seconds: Number($("exam-minutes").value) * 60,
      mode: $("exam-mode").value,
    });
    $("exam-title").value = "";
    await refreshDashboard();
    notify("시험을 만들었습니다. 참여 코드를 응시자에게 공유하세요.");
  } catch (error) {
    notify(error.message, true);
  }
});
function openWorkspace(attempt) {
  stopCamera();
  state.attempt = attempt;
  state.phase = null;
  state.leaving = false;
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
  $("gaze-count").textContent = $("seat-count").textContent = "0회";
  $("gaze-time").textContent = $("seat-time").textContent = "누적 0.0초";
  $("tracking-state").textContent = "연결 전";
  $("zone-state").textContent = "보정 전";
  $("zone-values").textContent =
    "보정이 끝나면 가로·세로 범위를 확인할 수 있습니다.";
  $("live-level").className = "badge normal";
  $("live-level").textContent = "정상";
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
    state.ws.onmessage = async (event) => {
      state.waiting = false;
      const data = JSON.parse(event.data);
      if (data.type === "error") {
        notify(data.detail, true);
        stopCamera();
        return;
      }
      renderState(data);
      if (data.phase === "finished") {
        const id = state.attempt.id;
        state.leaving = true;
        stopCamera();
        try {
          await showResult(id);
        } catch (error) {
          notify(error.message, true);
        }
        return;
      }
      sendNext();
    };
    state.ws.onerror = () =>
      notify(
        "서버 연결에 실패했습니다. 로그인과 서버 상태를 확인하세요.",
        true,
      );
    state.ws.onclose = () => {
      if (!state.leaving && state.stream) {
        stopCamera();
        $("calibration-overlay").hidden = true;
        $("live-message").textContent =
          "연결이 중단되었습니다. 저장된 기록을 목록에서 확인하세요.";
        notify("측정 연결이 끊겼습니다. 중단 사실을 서버에 기록합니다.", true);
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
function sendNext() {
  clearTimeout(state.frameTimer);
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN || state.waiting)
    return;
  if (state.command) {
    const type = state.command;
    state.command = null;
    state.waiting = true;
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
    ws.send(blob);
  }, 140);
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
  state.leaving = true;
  stopCamera();
  try {
    await showDashboard();
  } catch (error) {
    notify(error.message, true);
  }
}
$("leave-workspace").addEventListener("click", leaveWorkspace);
$("cancel-calibration").addEventListener("click", leaveWorkspace);
function stopCamera() {
  clearTimeout(state.frameTimer);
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
    tracking: "측정 중",
  };
  $("tracking-state").textContent = labels[data.tracking] || "측정 대기";
  $("tracking-state").className =
    `badge ${data.tracking === "tracking" ? "normal" : "notice"}`;
  $("live-level").textContent = levelNames[data.level] || "정상";
  $("live-level").className = `badge ${data.level || "normal"}`;
  $("remaining-time").textContent = formatTime(data.remaining_seconds);
  $("gaze-count").textContent = `${data.gaze?.count || 0}회`;
  $("seat-count").textContent = `${data.seat?.count || 0}회`;
  $("gaze-time").textContent =
    `누적 ${((data.gaze?.total_ms || 0) / 1000).toFixed(1)}초`;
  $("seat-time").textContent =
    `누적 ${((data.seat?.total_ms || 0) / 1000).toFixed(1)}초`;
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
        ? "좋습니다. 점을 계속 바라봐 주세요."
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
      "감독관의 상시 접속 없이 정황을 기록합니다. 영상은 저장하지 않습니다.";
    $("leave-workspace").textContent = "응시 종료";
    $("finish-exam").hidden = false;
    $("finish-exam").disabled = false;
    $("start-exam").disabled = true;
    $("recalibrate").disabled = true;
    $("live-message").textContent =
      data.tracking === "eyes_unavailable"
        ? "눈 위치를 확인할 수 없습니다. 상태를 확인 중입니다."
        : data.current_kind === "seat"
          ? "얼굴이 보이지 않는 구간을 관찰하고 있습니다."
          : data.current_kind === "gaze"
            ? "현재 동공 위치가 집중 구역 밖에 있습니다."
            : "현재 동공 위치가 집중 구역 안에 있습니다.";
  }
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
  ctx.fillStyle = "#ef70e7";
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
  ctx.fillStyle = "#f6f8fd";
  ctx.fillRect(0, 0, w, h);
  const xmin = Math.min(0, (zone?.x_min || 0) - 0.08),
    xmax = Math.max(1, (zone?.x_max || 1) + 0.08);
  const ymin = Math.min(0, (zone?.y_min || 0) - 0.08),
    ymax = Math.max(1, (zone?.y_max || 1) + 0.08);
  const x = (value) => pad + ((value - xmin) / (xmax - xmin)) * (w - pad * 2),
    y = (value) => pad + ((value - ymin) / (ymax - ymin)) * (h - pad * 2);
  ctx.strokeStyle = "#e0e6f0";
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
    ctx.fillStyle = "#304ddd13";
    ctx.strokeStyle = "#526deb";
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
    ctx.fillStyle = "#7d8aa3";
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
    ctx.fillStyle = inside ? "#209d73" : "#d69528";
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
async function showResult(id) {
  const record = await api(`/api/attempts/${id}`);
  page("result-page");
  $("result-title").textContent = record.title;
  $("result-meta").textContent =
    `${record.candidate_name} · ${modeNames[record.mode]} · ${new Date(record.created * 1000).toLocaleString("ko-KR")} · ${statusNames[record.status]}`;
  $("export-record").href = `/api/attempts/${id}/export`;
  const summary = record.footer?.summary || record.live || {};
  $("result-level").replaceChildren(badge(summary.level));
  $("result-summary").textContent =
    `${record.status === "interrupted" ? "측정이 중단되어 전체 응시의 상태를 판단할 수 없습니다. · " : ""}시선 이탈 ${summary.gaze?.count || 0}회 / ${((summary.gaze?.total_ms || 0) / 1000).toFixed(1)}초 · 자리 이탈 ${summary.seat?.count || 0}회 / ${((summary.seat?.total_ms || 0) / 1000).toFixed(1)}초${summary.note ? ` · ${summary.note}` : ""}`;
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
      node("div", "아직 기록된 이벤트가 없습니다.", "card muted"),
    );
  for (const entry of record.events) {
    const p = entry.payload,
      card = node("article", null, "card event-card");
    const names = {
      session_started: "시험 시작",
      gaze: "시선 이탈",
      seat: "얼굴 미검출 구간",
      connection_lost: "측정 연결 중단",
    };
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
    content.append(badge(level), node("h3", names[p.kind] || p.kind));
    content.append(
      node(
        "p",
        p.duration_ms != null
          ? `지속 ${(p.duration_ms / 1000).toFixed(1)}초 · 저장된 판정 기준을 초과한 구간`
          : p.kind === "session_started"
            ? "개인 보정 결과를 확인하고 응시를 시작했습니다."
            : "연결 중단은 자리 이탈과 별도로 기록합니다. 원인 확인이 필요합니다.",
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
  if (state.user && !$("dashboard").hidden) refreshDashboard().catch(() => {});
}, 5000);
window.addEventListener("beforeunload", () => {
  stopCamera();
});
(async () => {
  try {
    state.user = await api("/api/auth/me");
    await showDashboard();
  } catch {
    page("auth-page");
  }
})();
