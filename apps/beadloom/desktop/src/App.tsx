import { useCallback, useEffect, useMemo, useState } from "react";
import { Button } from "@heliannuuthus/ui/button";
import { open } from "@tauri-apps/plugin-dialog";
import { FolderOpen, Hammer, History, Play, Save, WandSparkles } from "lucide-react";
import { CanvasStage } from "./components/CanvasStage";
import { Inspector } from "./components/Inspector";
import { ProjectRail } from "./components/ProjectRail";
import { errorMessage, workerCall } from "./lib/bridge";
import type {
  Capabilities,
  ConversionSettings,
  ExportResult,
  HistoryEntry,
  HistoryResult,
  InspectResult,
  InspectorTab,
  PreviewResult,
  ViewMode,
} from "./types";

const initialSettings: ConversionSettings = {
  pixel_size: 8,
  max_colors: 16,
  adaptive_colors: true,
  dither: false,
  alpha_threshold: 64,
  preserve_detail: true,
  backend: "cpu",
  subject_separation: false,
  subject_threshold: 24,
  subject_model: "isnet-anime",
  cartoonized: false,
  bead_diameter_mm: 5,
  palette_id: "mard-standard-221",
};

export function App() {
  const [capabilities, setCapabilities] = useState<Capabilities>();
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [databasePath, setDatabasePath] = useState("");
  const [sourcePath, setSourcePath] = useState<string>();
  const [sourcePreview, setSourcePreview] = useState<string>();
  const [preview, setPreview] = useState<PreviewResult>();
  const [processedRequestKey, setProcessedRequestKey] = useState<string>();
  const [settings, setSettings] = useState(initialSettings);
  const [view, setView] = useState<ViewMode>("pixel");
  const [tab, setTab] = useState<InspectorTab>("size");
  const [zoom, setZoom] = useState(100);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("正在连接本地图像引擎…");
  const [error, setError] = useState<string>();

  const workerSettings = useMemo(
    () => ({
      ...settings,
      backend: settings.dither ? "cpu" : settings.backend,
    }),
    [settings],
  );
  const requestKey = useMemo(
    () => JSON.stringify({ sourcePath, ...workerSettings }),
    [sourcePath, workerSettings],
  );
  const hasPendingChanges = Boolean(sourcePath) && requestKey !== processedRequestKey;

  const loadHistory = useCallback(async () => {
    const result = await workerCall<HistoryResult>({ action: "history", limit: 30 });
    setHistory(result.entries);
    setDatabasePath(result.database_path);
  }, []);

  useEffect(() => {
    Promise.all([
      workerCall<Capabilities>({ action: "capabilities" }),
      workerCall<HistoryResult>({ action: "history", limit: 30 }),
    ])
      .then(([nextCapabilities, nextHistory]) => {
        setCapabilities(nextCapabilities);
        setHistory(nextHistory.entries);
        setDatabasePath(nextHistory.database_path);
        setSettings((current) => ({
          ...current,
          backend: nextCapabilities.cuda ? "cuda" : "cpu",
          palette_id: nextCapabilities.default_palette_id,
        }));
        setStatus("本地图像引擎已就绪");
      })
      .catch((reason) => {
        setError(errorMessage(reason));
        setStatus("无法连接图像引擎");
      });
  }, []);

  const loadPhoto = useCallback(async (path: string) => {
    setBusy(true);
    setError(undefined);
    setStatus("正在读取照片…");
    setSourcePath(path);
    setSourcePreview(undefined);
    setPreview(undefined);
    setProcessedRequestKey(undefined);
    setView("original");
    setZoom(100);
    try {
      const result = await workerCall<InspectResult>({
        action: "inspect",
        source_path: path,
      });
      setSourcePreview(result.source_data_url);
      setStatus(`${result.source_width} × ${result.source_height} px · 调整配置后点击开始处理`);
    } catch (reason) {
      setSourcePath(undefined);
      setError(errorMessage(reason));
      setStatus("照片读取失败");
    } finally {
      setBusy(false);
    }
  }, []);

  const choosePhoto = useCallback(async () => {
    const selected = await open({
      multiple: false,
      directory: false,
      filters: [{ name: "照片", extensions: ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"] }],
    });
    if (typeof selected === "string") {
      await loadPhoto(selected);
    }
  }, [loadPhoto]);

  const choosePalette = useCallback(async () => {
    const selected = await open({
      multiple: false,
      directory: false,
      filters: [{ name: "品牌色板", extensions: ["csv"] }],
    });
    if (typeof selected === "string") {
      setSettings((current) => ({ ...current, palette_path: selected }));
      setStatus("已载入自定义色板 · 点击开始处理以应用");
    }
  }, []);

  const processPattern = useCallback(async () => {
    if (!sourcePath || busy) return;
    const submittedKey = requestKey;
    setBusy(true);
    setError(undefined);
    setStatus("正在处理当前配置…");
    try {
      const result = await workerCall<PreviewResult>({
        action: "preview",
        source_path: sourcePath,
        ...workerSettings,
      });
      setPreview(result);
      setSourcePreview(result.source_data_url);
      setProcessedRequestKey(submittedKey);
      setView("pixel");
      setStatus(`${result.grid_width} × ${result.grid_height} · ${result.bead_count.toLocaleString()} 颗 · ${result.backend.toUpperCase()}`);
    } catch (reason) {
      setError(errorMessage(reason));
      setStatus("处理失败");
    } finally {
      setBusy(false);
    }
  }, [busy, requestKey, sourcePath, workerSettings]);

  const exportPattern = useCallback(async () => {
    if (!sourcePath || !preview || hasPendingChanges) return;
    const outputDir = await open({ multiple: false, directory: true });
    if (typeof outputDir !== "string") return;
    setBusy(true);
    setError(undefined);
    setStatus("正在生成制作套件…");
    try {
      const result = await workerCall<ExportResult>({
        action: "export",
        source_path: sourcePath,
        output_dir: outputDir,
        ...workerSettings,
      });
      setPreview((current) => current ? { ...current, ...result } : result);
      setStatus(`已导出 ${result.bead_count.toLocaleString()} 颗拼豆的完整图纸`);
      await loadHistory();
    } catch (reason) {
      setError(errorMessage(reason));
      setStatus("导出失败");
    } finally {
      setBusy(false);
    }
  }, [hasPendingChanges, loadHistory, preview, sourcePath, workerSettings]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (!(event.ctrlKey || event.metaKey)) return;
      if (event.key.toLowerCase() === "o") {
        event.preventDefault();
        void choosePhoto();
      }
      if (event.key.toLowerCase() === "s" || event.key.toLowerCase() === "e") {
        event.preventDefault();
        void exportPattern();
      }
      if (event.key === "Enter") {
        event.preventDefault();
        void processPattern();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [choosePhoto, exportPattern, processPattern]);

  const openHistoryEntry = (entry: HistoryEntry) => {
    void loadPhoto(entry.source_path);
  };

  const changeSettings = (patch: Partial<ConversionSettings>) => {
    setSettings((current) => ({ ...current, ...patch }));
    if (sourcePath) setStatus("配置已修改 · 点击开始处理以应用");
  };

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark"><Hammer aria-hidden /></span>
          <span>
            <strong>Beadloom</strong>
            <small>豆织 · 拼豆制图工作台</small>
          </span>
        </div>
        <div className="topbar-status">
          <span className={`engine-light ${error ? "error" : busy ? "busy" : ""}`} />
          <span>{status}</span>
        </div>
        <div className="topbar-actions">
          <Button variant="ghost" onClick={() => setTab("export")}>
            <History data-icon="inline-start" /> 历史 {history.length > 0 && <b>{history.length}</b>}
          </Button>
          <Button variant="outline" onClick={choosePhoto}>
            <FolderOpen data-icon="inline-start" /> 打开照片
          </Button>
          <Button
            disabled={!sourcePath || busy || !hasPendingChanges}
            onClick={processPattern}
          >
            <Play data-icon="inline-start" />
            {busy ? "处理中…" : hasPendingChanges ? "开始处理" : "已处理"}
          </Button>
          <Button
            disabled={!preview || busy || hasPendingChanges}
            onClick={exportPattern}
          >
            <Save data-icon="inline-start" /> 导出图纸
          </Button>
        </div>
      </header>

      {error && (
        <div className="error-banner" role="alert">
          <WandSparkles aria-hidden />
          <span><strong>处理没有完成</strong>{error}</span>
          <button type="button" onClick={() => setError(undefined)}>关闭</button>
        </div>
      )}

      <div className="workspace">
        <ProjectRail
          history={history}
          sourcePath={sourcePath}
          sourcePreview={sourcePreview}
          databasePath={databasePath}
          onOpen={choosePhoto}
          onOpenHistory={openHistoryEntry}
        />
        <CanvasStage
          busy={busy}
          pending={hasPendingChanges}
          preview={preview}
          sourcePreview={sourcePreview}
          view={view}
          zoom={zoom}
          onOpen={choosePhoto}
          onProcess={processPattern}
          onViewChange={setView}
          onZoomChange={setZoom}
        />
        <Inspector
          busy={busy}
          capabilities={capabilities}
          pending={hasPendingChanges}
          preview={preview}
          settings={settings}
          tab={tab}
          onChange={changeSettings}
          onExport={exportPattern}
          onImportPalette={choosePalette}
          onTabChange={setTab}
        />
      </div>

      <footer className="statusbar">
        <span><i /> {busy ? "处理中" : hasPendingChanges ? "配置待处理" : "就绪"}</span>
        <span>画布 {preview ? `${preview.grid_width} × ${preview.grid_height}` : "—"}</span>
        <span>实际 {preview ? `${preview.bead_count.toLocaleString()} 颗` : "—"}</span>
        <span>后端 {preview?.backend.toUpperCase() ?? settings.backend.toUpperCase()}</span>
        <span className="status-spacer" />
        <span>Ctrl O 打开</span>
        <span>Ctrl Enter 处理</span>
        <span>Ctrl S 导出</span>
      </footer>
    </div>
  );
}
