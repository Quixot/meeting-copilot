const { app, BrowserWindow, desktopCapturer, session } = require("electron");
const path = require("node:path");

const isDevelopment = !app.isPackaged;

function createWindow() {
  const window = new BrowserWindow({
    width: 760,
    height: 480,
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  if (isDevelopment) {
    window.loadURL("http://localhost:5173");
  } else {
    window.loadFile(path.join(__dirname, "../dist/index.html"));
  }
}

function configureSystemAudioCapture() {
  session.defaultSession.setDisplayMediaRequestHandler(
    async (request, callback) => {
      if (process.platform !== "win32" || !request.audioRequested) {
        callback(null);
        return;
      }

      try {
        const sources = await desktopCapturer.getSources({
          types: ["screen"],
          thumbnailSize: { width: 0, height: 0 },
        });
        const source = sources[0];

        if (!source) {
          callback(null);
          return;
        }

        callback({ video: source, audio: "loopback" });
      } catch {
        callback(null);
      }
    },
  );
}

app.whenReady().then(() => {
  configureSystemAudioCapture();
  createWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});
