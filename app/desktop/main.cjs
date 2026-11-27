const { app, BrowserWindow, dialog } = require("electron");
const { spawn } = require("node:child_process");
const path = require("node:path");
const crypto = require("node:crypto");
const http = require("node:http");
const fs = require("node:fs");
let backend,
  port,
  token,
  closing = false;
const singleInstance = app.requestSingleInstanceLock();
if (!singleInstance) app.quit();
app.on("second-instance", () => {
  const win = BrowserWindow.getAllWindows()[0];
  if (win) { if (win.isMinimized()) win.restore(); win.focus(); }
});
if (singleInstance) app.whenReady().then(() => {
  const root = path.resolve(__dirname, "../..");
  token = crypto.randomBytes(32).toString("hex");
  const bundledPython = path.join(root, "runtime/python/python.exe");
  const python = fs.existsSync(bundledPython)
    ? bundledPython
    : path.join(root, ".venv/Scripts/python.exe");
  const bundled = fs.existsSync(bundledPython);
  const runtimeEnv = bundled
    ? {
        PYTHONPATH: path.join(root, "runtime/upstream") + path.delimiter + root,
        PATH: [
          path.join(root, "runtime/git/cmd"),
          path.join(root, "runtime/ffmpeg/bin"),
          process.env.SystemRoot,
          path.join(process.env.SystemRoot, "System32"),
        ].join(path.delimiter),
        QUICKMOTION_DATA: path.join(app.getPath("userData"), "captures"),
        GVHMR_CHECKPOINTS: path.join(root, "assets/checkpoints"),
        GVHMR_BODY_MODELS: path.join(root, "assets/checkpoints/body_models"),
      }
    : {};
  backend = spawn(python, [path.join(root, "app/server.py")], {
    cwd: root,
    windowsHide: true,
    env: {
      ...process.env,
      ...runtimeEnv,
      PYTHONHOME: "",
      PYTHONNOUSERSITE: "1",
      PYTHONPATH: path.join(root, "runtime/upstream") + path.delimiter + root,
      OPENBLAS_NUM_THREADS: "1",
      OMP_NUM_THREADS: "4",
      QUICKMOTION_SESSION: token,
      PYTHONUNBUFFERED: "1",
    },
  });
  let buffer = "";
  let opened = false;
  const startupLog = path.join(app.getPath("userData"), "service.log");
  backend.stderr.on("data", (chunk) => {
    try { fs.appendFileSync(startupLog, chunk); } catch {}
  });
  backend.stdout.on("data", (chunk) => {
    buffer += chunk.toString();
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) {
      let message;
      try {
        message = JSON.parse(line);
      } catch {
        continue;
      }
      if (!message.port || opened) continue;
      port = message.port;
      opened = true;
      const win = new BrowserWindow({
        width: 1440,
        height: 960,
        minWidth: 900,
        minHeight: 650,
        title: "QuickMotion",
        icon: path.join(root, "app/ui/assets/QuickMotion.ico"),
        backgroundColor: "#0d0f12",
        autoHideMenuBar: true,
        webPreferences: {
          nodeIntegration: false,
          contextIsolation: true,
          sandbox: true,
        },
      });
      const origin = `http://127.0.0.1:${message.port}`;
      win.webContents.on("will-navigate", (event, url) => {
        if (!url.startsWith(origin + "/")) event.preventDefault();
      });
      win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
      win.loadURL(`${origin}/?session=${token}`);
    }
  });
  backend.on("error", (error) => {
    dialog.showErrorBox("QuickMotion could not start", "The Python runtime could not start. Extract the whole portable folder to a local drive and try again.\n\n" + error.message);
    app.quit();
  });
  backend.on("exit", (code) => {
    if (!app.isQuitting)
      dialog.showErrorBox(
        "Processing service stopped",
        "QuickMotion's local service stopped. Extract the complete folder and restart the app. A new Windows PC may also need Microsoft's Visual C++ x64 runtime:\nhttps://aka.ms/vc14/vc_redist.x64.exe\n\nService log:\n" + startupLog,
      );
    if (!app.isQuitting) app.quit();
  });
});
app.on("before-quit", (event) => {
  app.isQuitting = true;
  if (!backend || backend.exitCode !== null || closing) return;
  event.preventDefault();
  closing = true;
  const finish = () => {
    if (backend.exitCode === null) backend.kill();
    app.quit();
  };
  backend.once("exit", () => app.quit());
  if (port) {
    const request = http.request(
      {
        hostname: "127.0.0.1",
        port,
        path: "/api/shutdown",
        method: "POST",
        headers: { Cookie: `qm_session=${token}` },
      },
      (response) => response.resume(),
    );
    request.on("error", finish);
    request.end();
    setTimeout(finish, 5000).unref();
  } else finish();
});
app.on("window-all-closed", () => app.quit());
