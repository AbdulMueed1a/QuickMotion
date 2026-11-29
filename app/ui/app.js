const app = document.getElementById("app"),
  input = document.getElementById("video-file");
const state = {
  jobs: [],
  system: null,
  camera: "saved",
  device: "auto",
  viewer: null,
  upload: null,
  error: "",
};
const esc = (v) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const file = (j, k) => `/api/jobs/${j.id}/files/${k}`;
const statusName = (j) => ({complete:"Ready",running:"Processing",queued:"Queued",failed:"Failed",interrupted:"Interrupted"})[j.status] || j.status;
const date = (v) => new Date(v).toLocaleString();
const time = (v) =>
  `${Math.floor(v / 60)}:${String(Math.floor(v % 60)).padStart(2, "0")}`;
async function api(path, options = {}) {
  const r = await fetch(path, { cache: "no-store", ...options });
  const d = await r.json();
  if (!r.ok) throw Error(d.error || "Request failed");
  return d;
}
function toast(text) {
  const n = document.getElementById("toast");
  n.textContent = text;
  n.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (n.hidden = true), 4000);
}
function navigate(path) {
  document.getElementById("profile-popover").hidden = true;
  document.getElementById("profile-button").setAttribute("aria-expanded","false");
  if (location.pathname !== path) history.pushState({}, "", path);
  render();
  window.scrollTo(0, 0);
}
function card(j) {
  return `<a class="asset-card" href="/asset/${j.id}" data-route="/asset/${j.id}"><span class="asset-card-image"><img src="${file(j, "thumbnail")}" alt="" loading="lazy"><span class="status-pill ${esc(j.status)}">${esc(statusName(j))}</span></span><span class="asset-card-footer"><strong>${esc(j.name)}</strong><small>${esc(date(j.created))}</small></span></a>`;
}
function cards(jobs) {
  return jobs.length ? `<div class="asset-grid">${jobs.map(card).join("")}</div>` : `<div class="empty-section"><h2>No captures yet</h2><p>Choose a video to create your first motion capture.</p><a class="action-button primary" href="/capture" data-route="/capture">New capture</a></div>`;
}
function capture() {
  const cudaReady = Boolean(state.system?.cuda_available);
  const cudaLabel = state.system?.device_name || "CUDA GPU";
  const hasNvidia = Boolean(state.system?.nvidia_names?.length);
  if (state.device === "cuda" && !cudaReady) state.device = "auto";
  const systemNote = !state.system?.ready
    ? "Capture service unavailable. Your library remains available."
    : cudaReady
      ? `Ready to capture · GPU available (${esc(cudaLabel)}).`
      : hasNvidia
        ? "Ready to capture · Using CPU (NVIDIA GPU detected, no CUDA PyTorch runtime)."
        : "Ready to capture · Using CPU.";
  app.innerHTML = `<section class="capture-page"><div class="capture-card"><h1>New capture</h1><div class="capture-rule"></div><button id="drop-zone" class="drop-zone" type="button"><span class="upload-cloud" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4m-4 4 4-4 4 4M4 16v4h16v-4"/></svg></span><strong>Choose a video or drop it here</strong><small>MP4, MOV or AVI · Up to 2 GB</small></button><div class="capture-options"><label>Camera <select id="camera-mode" name="camera"><option value="saved">Default (fixed camera for new videos)</option><option value="static">Fixed camera</option><option value="moving">Moving camera</option></select></label><label>Device <select id="device-mode" name="device"><option value="auto">${cudaReady ? `Auto (GPU · ${esc(cudaLabel)})` : "Auto (CPU)"}</option><option value="cuda" ${cudaReady ? "" : "disabled"}>${cudaReady ? `GPU (CUDA · ${esc(cudaLabel)})` : "GPU (CUDA unavailable)"}</option><option value="cpu">CPU</option></select></label><span class="system-note">${systemNote}</span></div>${state.upload !== null ? `<div class="upload-progress"><p>Uploading video · ${state.upload}%</p><div class="progress-track"><span class="progress-fill" style="width:${state.upload}%"></span></div></div>` : ""}${state.error ? `<p id="upload-error" class="system-note error" role="alert" tabindex="-1">${esc(state.error)}</p>` : ""}</div></section>`;
  if (state.error) document.getElementById("upload-error").focus();
  const zone = document.getElementById("drop-zone"),
    mode = document.getElementById("camera-mode"),
    deviceMode = document.getElementById("device-mode");
  if(state.error) zone.setAttribute("aria-describedby","upload-error");
  mode.value = state.camera;
  mode.onchange = () => (state.camera = mode.value);
  deviceMode.value = state.device;
  deviceMode.onchange = () => (state.device = deviceMode.value);
  zone.onclick = () => input.click();
  for (const t of ["dragenter", "dragover"])
    zone.addEventListener(t, (e) => {
      e.preventDefault();
      zone.classList.add("dragging");
    });
  for (const t of ["dragleave", "drop"])
    zone.addEventListener(t, (e) => {
      e.preventDefault();
      zone.classList.remove("dragging");
    });
  zone.addEventListener("drop", (e) => upload(e.dataTransfer?.files?.[0]));
}
function detail(j) {
  const complete = j.status === "complete";
  const progress = complete ? "" : `<section class="status-panel" role="${j.status === "failed" ? "alert" : "status"}" aria-live="${j.status === "failed" ? "assertive" : "polite"}"><h2>${esc(j.stage)}</h2><p>${esc(j.error || "Your capture runs locally. You can explore other captures while it processes.")}</p>${["running", "queued"].includes(j.status) ? `<div class="progress-track"><span class="progress-fill ${j.status === "running" ? "indeterminate" : ""}"></span></div>` : ""}</section>`;
  app.innerHTML = `<section class="detail-page">
    <div class="detail-heading"><button class="back-button" data-action="back" aria-label="Back to library">‹</button><h1>${esc(j.name)}</h1></div>
    <div class="detail-meta"><div class="meta-card"><small>Status</small><strong>${esc(statusName(j))}</strong></div><div class="meta-card"><small>Duration</small><strong>${time(j.duration || 0)}</strong></div><div class="meta-card"><small>Captured</small><strong>${esc(date(j.created))}</strong></div></div>
    ${progress}
    <div class="viewer-panel ${complete ? "" : "viewer-pending"}">
      <div class="video-panel"><video id="source-video" aria-label="Source video" controls playsinline preload="metadata" poster="${file(j, "thumbnail")}" src="${file(j, "playback")}"></video><div class="panel-label"><strong>Source video</strong><small>${esc(j.name)} · ${time(j.duration || 0)}</small></div></div>
      ${complete ? `<div class="skeleton-panel"><canvas id="skeleton-canvas" tabindex="0" aria-label="Skeleton preview. Arrow keys rotate; plus and minus zoom."></canvas><div class="skeleton-controls"><button id="play" aria-label="Play motion" disabled>▶</button><input id="frame" aria-label="Motion timeline" disabled type="range" min="0" max="${Math.max(0, (j.frames || 1) - 1)}" value="0"><small id="time">0:00</small></div><div class="panel-label"><strong>Skeleton</strong><select id="skeleton-view" aria-label="Skeleton view" disabled><option value="angled">Angled view</option><option value="front">Front view</option><option value="side">Side view</option><option value="custom" disabled>Custom view</option></select></div></div>` : ""}
    </div>
    <div class="detail-tools">
      ${complete ? `<a class="action-button primary" href="${file(j, "bvh")}">Download BVH</a>` : ""}
      ${["queued", "running"].includes(j.status) ? `<button class="action-button" data-action="cancel" data-id="${j.id}">Cancel</button>` : ""}
      ${["failed", "interrupted"].includes(j.status) ? `<button class="action-button primary" data-action="retry" data-id="${j.id}">Retry capture</button>` : ""}
      <button class="action-button danger" data-action="delete" data-id="${j.id}">Remove from library</button>
    </div></section>`;
  if (complete) setupViewer(j);
}

function render() {
  state.viewer = null;
  const path = decodeURI(location.pathname);
  let active = "home";
  if (path.startsWith("/asset")) active = "assets";
  else if (path.startsWith("/capture")) active = "capture";
  else if (path.startsWith("/docs")) active = "docs";
  document
    .querySelectorAll("[data-nav]")
    .forEach((n) => { const current = n.dataset.nav === active; n.classList.toggle("active", current); if(current) n.setAttribute("aria-current", "page"); else n.removeAttribute("aria-current"); });
  document.title = path.startsWith("/asset/") ? "Capture · QuickMotion" : `${({home:"Home", assets:"Library", capture:"New capture", docs:"Help"})[active] || "Capture"} · QuickMotion`;
  if (path === "/" || path === "/home")
    app.innerHTML = `<section class="home-page"><div class="home-intro"><h1 class="page-title">Capture motion from video</h1><p class="page-subtitle">Upload a clip, inspect the skeleton and download its BVH motion.</p><a class="action-button primary" href="/capture" data-route="/capture">New capture</a></div><div class="section-toolbar"><h2>Recent captures</h2><a href="/assets" data-route="/assets">View library →</a></div>${cards(state.jobs.slice(0,4))}</section>`;
  else if (path === "/assets") {
    app.innerHTML = `<section class="assets-page"><h1 class="page-title">Library</h1><p class="page-subtitle">Your saved and processing captures.</p><section class="assets-section">${cards(state.jobs)}</section></section>`;
  } else if (path === "/capture") capture();
  else if (path.startsWith("/asset/")) {
    const j = state.jobs.find((j) => j.id === path.split("/")[2]);
    if (j) detail(j);
    else
      app.innerHTML =
        '<section class="utility-page"><h1>Asset not found</h1></section>';
  } else if (path === "/docs") app.innerHTML = helpContent();
  else navigate("/");
}
function upload(video) {
  if (!video) return;
  if (state.upload !== null) { toast("An upload is already in progress."); return; }
  if (!/\.(mp4|avi|mov)$/i.test(video.name)) {
    toast("Choose MP4, AVI or MOV.");
    return;
  }
  if (video.size > 2 * 1024 ** 3) {
    toast("Choose a video smaller than 2 GB.");
    return;
  }
  state.error = "";
  state.upload = 0;
  navigate("/capture");
  capture();
  const request = new XMLHttpRequest();
  request.open("POST", `/api/jobs?camera=${state.camera}&device=${state.device}`);
  request.setRequestHeader("X-Filename", encodeURIComponent(video.name));
  request.setRequestHeader("Content-Type", "application/octet-stream");
  request.upload.onprogress = (e) => {
    if (e.lengthComputable) {
      state.upload = Math.round((e.loaded / e.total) * 100);
      const p = document.querySelector(".upload-progress p"),
        bar = document.querySelector(".progress-fill");
      if (p) p.textContent = `Uploading video · ${state.upload}%`;
      if (bar) bar.style.width = state.upload + "%";
    }
  };
  request.onload = async () => {
    state.upload = null;
    let response = {};
    try {
      response = JSON.parse(request.responseText);
    } catch {}
    if (request.status < 300 && response.job) {
      toast(
        response.reused
          ? "Existing capture reused."
          : "Video uploaded. Capture queued.",
      );
      await refresh();
      navigate("/asset/" + response.job.id);
    } else {
      state.error = response.error || "Upload failed.";
      capture();
    }
  };
  request.onerror = () => {
    state.upload = null;
    state.error = "Upload connection failed.";
    capture();
  };
  request.send(video);
}
async function refresh() {
  state.jobs = (await api("/api/jobs")).jobs;
}
async function action(type, id) {
  try {
    if (type === "back") {
      navigate("/assets");
      return;
    }
    if (type === "delete") {
      if (
        !confirm("Remove this capture from the library? Cached motion is kept.")
      )
        return;
      await api("/api/jobs/" + id, { method: "DELETE" });
      await refresh();
      navigate("/assets");
      return;
    }
    if (["cancel", "retry"].includes(type)) {
      await api(`/api/jobs/${id}/${type}`, { method: "POST" });
      await refresh();
      render();
    }
  } catch (error) {
    toast(error.message);
  }
}
async function setupViewer(job) {
  const canvas = document.getElementById("skeleton-canvas"),
    video = document.getElementById("source-video"),
    button = document.getElementById("play"),
    slider = document.getElementById("frame"),
    viewSelect = document.getElementById("skeleton-view");
  const viewer = {
    canvas,
    video,
    data: null,
    yaw: 0.45,
    pitch: 0.15,
    zoom: 1,
    drag: false,
  };
  state.viewer = viewer;
  try {
    viewer.data = await api(`/api/jobs/${job.id}/points`);
  } catch (error) {
    toast(error.message);
    return;
  }
  if (state.viewer !== viewer) return;
  slider.max = viewer.data.frames.length - 1;
  const enableControls = () => { slider.disabled = false; button.disabled = false; viewSelect.disabled = false; };
  if (video.readyState >= 1) enableControls();
  else video.addEventListener("loadedmetadata", enableControls, { once: true });
  button.onclick = () =>
    video.paused ? video.play().catch(() => {}) : video.pause();
  video.onplay = () => {button.textContent = "❚❚"; button.setAttribute("aria-label", "Pause motion");};
  video.onpause = () => {button.textContent = "▶"; button.setAttribute("aria-label", "Play motion");};
  slider.oninput = () => {
    video.pause();
    video.currentTime = Number(slider.value) / viewer.data.fps;
  };
  canvas.onpointerdown = (e) => {
    viewer.drag = true;
    viewer.x = e.clientX;
    viewer.y = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointerup = () => (viewer.drag = false);
  canvas.onpointercancel = () => (viewer.drag = false);
  canvas.onpointermove = (e) => {
    if (viewer.drag) {
      viewSelect.value = "custom";
      viewer.yaw += (e.clientX - viewer.x) * 0.01;
      viewer.pitch = Math.max(
        -0.8,
        Math.min(0.8, viewer.pitch + (e.clientY - viewer.y) * 0.007),
      );
      viewer.x = e.clientX;
      viewer.y = e.clientY;
    }
  };
  viewSelect.onchange = (e) => {
    viewer.yaw = {front:0, side:Math.PI / 2, angled:0.45}[e.target.value];
    viewer.pitch = e.target.value === "angled" ? 0.15 : 0;
  };
  canvas.onkeydown = (e) => {
    if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "+", "=", "-"].includes(e.key)) return;
    e.preventDefault();
    if (e.key.startsWith("Arrow")) {
      viewer.yaw += e.key === "ArrowLeft" ? -0.1 : e.key === "ArrowRight" ? 0.1 : 0;
      viewer.pitch = Math.max(-0.8, Math.min(0.8, viewer.pitch + (e.key === "ArrowUp" ? -0.1 : e.key === "ArrowDown" ? 0.1 : 0)));
      viewSelect.value = "custom";
    } else viewer.zoom = Math.max(0.5, Math.min(3, viewer.zoom * (e.key === "-" ? 0.9 : 1.1)));
  };
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      viewer.zoom = Math.max(
        0.5,
        Math.min(3, viewer.zoom * (e.deltaY > 0 ? 0.9 : 1.1)),
      );
    },
    { passive: false },
  );
  function draw() {
    if (state.viewer !== viewer || !canvas.isConnected) return;
    const data = viewer.data;
    const index = Math.min(data.frames.length - 1, Math.max(0, Math.floor((video.currentTime + 1e-6) * data.fps)));
    slider.value = index;
    document.getElementById("time").textContent = time(index / data.fps);
    const rect = canvas.getBoundingClientRect(),
      dpr = Math.min(devicePixelRatio || 1, 2);
    if (rect.width > 0) {
      canvas.width = Math.round(rect.width * dpr);
      canvas.height = Math.round(rect.height * dpr);
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = "#111418";
      ctx.fillRect(0, 0, rect.width, rect.height);
      const frame = data.frames[index],
        root = frame[0],
        scale =
          ((Math.min(rect.width, rect.height) * 0.85) /
            Math.max(data.span, 1)) *
          viewer.zoom;
      const project = (p) => {
        const x = p[0] - root[0],
          y = p[1] - root[1],
          z = p[2] - root[2] - data.center[2],
          rx = x * Math.cos(viewer.yaw) - y * Math.sin(viewer.yaw),
          ry = x * Math.sin(viewer.yaw) + y * Math.cos(viewer.yaw);
        return [
          rect.width / 2 + rx * scale,
          rect.height / 2 -
            (z * Math.cos(viewer.pitch) - ry * Math.sin(viewer.pitch)) * scale,
        ];
      };
      ctx.lineCap = "round";
      for (let j = 1; j < frame.length; j++) {
        const parent = data.parents[j];
        if (parent < 0) continue;
        const name = data.names[j],
          a = project(frame[parent]),
          b = project(frame[j]);
        ctx.strokeStyle = /left/i.test(name)
          ? "#68caff"
          : /right/i.test(name)
            ? "#ffc477"
            : "#e0e9ef";
        ctx.lineWidth = /hand|index|middle|pinky|ring|thumb/i.test(name)
          ? 2
          : 4;
        ctx.beginPath();
        ctx.moveTo(...a);
        ctx.lineTo(...b);
        ctx.stroke();
      }
      for (const point of frame) {
        const [x, y] = project(point);
        ctx.fillStyle = "#e0e9ef";
        ctx.beginPath();
        ctx.arc(x, y, 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    requestAnimationFrame(draw);
  }
  draw();
}
document.addEventListener("click", (e) => {
  const route = e.target.closest("[data-route]");
  if (route) {
    if (e.button !== 0 || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    navigate(route.dataset.route);
    return;
  }
  const n = e.target.closest("[data-action]");
  if (n) action(n.dataset.action, n.dataset.id);
});
document.getElementById("header-upload").onclick = () => {
  navigate("/capture");
};
input.onchange = () => {
  upload(input.files[0]);
  input.value = "";
};
const profile = document.getElementById("profile-popover");
function showSystem() {
  const system = state.system || {};
  profile.innerHTML = `<strong>System status</strong><p>${system.ready ? "Ready to capture" : "Capture service unavailable"}</p>${!system.ready ? `<p>Missing: ${esc((system.missing || []).join(", "))}. Copy or extract the complete portable folder and restart.</p>` : ""}${(system.warnings || []).map(message => `<p>${esc(message)}</p>`).join("")}<p>Processing: ${system.cuda_available ? "Auto (GPU when available, else CPU)" : "CPU"}</p><p>NVIDIA GPU: ${esc(system.hardware_checked ? system.nvidia_names?.join(", ") || "None detected" : "Not checked")}</p><p>CUDA: ${system.cuda_checked ? system.cuda_available ? `Available (${esc(system.device_name || "CUDA")})` : "Unavailable in this build" : "Not checked"}</p><p>${system.checking ? "Checking…" : system.checked_at ? "Last checked: " + esc(date(system.checked_at)) : ""}</p><button class="action-button" id="recheck-system" ${system.checking ? "disabled" : ""}>Recheck</button>`;
  document.getElementById("recheck-system").onclick = async () => {
    try {
      state.system = await api("/api/system/recheck", {method:"POST"});
      showSystem();
      if (decodeURI(location.pathname) === "/capture") capture();
    }
    catch(error) { toast(error.message); }
  };
}
document.getElementById("profile-button").onclick = async () => {
  try { state.system = await api("/api/system"); } catch {}
  profile.hidden = !profile.hidden;
  document.getElementById("profile-button").setAttribute("aria-expanded", String(!profile.hidden));
  if(!profile.hidden) showSystem();
};
document.addEventListener("keydown",e=>{if(e.key === "Escape") { profile.hidden = true; document.getElementById("profile-button").setAttribute("aria-expanded","false"); }});
document.addEventListener("click",e=>{if(!e.target.closest(".topbar-actions")) { profile.hidden = true; document.getElementById("profile-button").setAttribute("aria-expanded","false"); }});
window.onpopstate = render;
setInterval(async () => {
  try {
    const before = state.jobs
      .map((j) => j.id + j.status + j.stage + j.hidden)
      .join("|");
    await refresh();
    const after = state.jobs
      .map((j) => j.id + j.status + j.stage + j.hidden)
      .join("|");
    if (before !== after) render();
    if (state.system?.checking) {
      state.system = await api("/api/system");
      if (!profile.hidden) showSystem();
      if (decodeURI(location.pathname) === "/capture") capture();
    }
  } catch {}
}, 2500);
Promise.all([refresh(), api("/api/system").then((d) => (state.system = d))])
  .then(() => { render(); if (state.system?.warnings?.length) toast("Some saved captures need attention. Open System status for details."); })
  .catch(
    (error) =>
      (app.innerHTML = `<section class="utility-page"><h1>QuickMotion is unavailable</h1><p>${esc(error.message)}</p></section>`),
  );




