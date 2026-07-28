import { Button } from "@heliannuuthus/ui/button";
import { Grid3X3, Image as ImageIcon, Maximize2, Minus, Play, Plus, ScanLine } from "lucide-react";
import type { PreviewResult, ViewMode } from "../types";

interface CanvasStageProps {
  busy: boolean;
  pending: boolean;
  preview?: PreviewResult;
  sourcePreview?: string;
  view: ViewMode;
  zoom: number;
  onOpen: () => void;
  onProcess: () => void;
  onViewChange: (view: ViewMode) => void;
  onZoomChange: (zoom: number) => void;
}

export function CanvasStage({
  busy,
  pending,
  preview,
  sourcePreview,
  view,
  zoom,
  onOpen,
  onProcess,
  onViewChange,
  onZoomChange,
}: CanvasStageProps) {
  const image = view === "original" ? sourcePreview : preview?.preview_data_url;

  return (
    <main className="canvas-shell">
      <div className="canvas-toolbar">
        <div className="view-switcher" aria-label="画布视图">
          <button className={view === "original" ? "active" : ""} onClick={() => onViewChange("original")} type="button">
            <ImageIcon aria-hidden /> 原图
          </button>
          <button className={view === "pixel" ? "active" : ""} onClick={() => onViewChange("pixel")} type="button">
            <ScanLine aria-hidden /> 像素
          </button>
          <button className={view === "pattern" ? "active" : ""} onClick={() => onViewChange("pattern")} type="button">
            <Grid3X3 aria-hidden /> 网格
          </button>
        </div>
        <div className="zoom-tools">
          <Button aria-label="缩小" size="icon-xs" variant="ghost" onClick={() => onZoomChange(Math.max(25, zoom - 25))}>
            <Minus />
          </Button>
          <span>{zoom}%</span>
          <Button aria-label="放大" size="icon-xs" variant="ghost" onClick={() => onZoomChange(Math.min(400, zoom + 25))}>
            <Plus />
          </Button>
          <Button size="xs" variant="ghost" onClick={() => onZoomChange(100)}>
            <Maximize2 data-icon="inline-start" /> 适合
          </Button>
        </div>
      </div>

      <div className={`canvas-viewport ${view === "pattern" ? "pattern-view" : ""}`}>
        {image ? (
          <div className="artboard" style={{ transform: `scale(${zoom / 100})` }}>
            <img
              src={image}
              alt={view === "original" ? "原始照片" : "拼豆像素预览"}
              className={view === "original" ? "source-art" : "pixel-art"}
            />
          </div>
        ) : sourcePreview ? (
          <div className="pending-canvas">
            <span className="empty-mark"><ScanLine aria-hidden /></span>
            <strong>配置完成后再开始处理</strong>
            <span>调整尺寸、颜色和图像选项不会自动占用算力。</span>
            <Button disabled={busy} onClick={onProcess}>
              <Play data-icon="inline-start" /> 开始处理
            </Button>
          </div>
        ) : (
          <button className="empty-canvas" onClick={onOpen} type="button">
            <span className="empty-mark"><ImageIcon aria-hidden /></span>
            <strong>选择或拖入照片</strong>
            <span>生成第一张准确到颗的拼豆图纸</span>
          </button>
        )}
        {pending && preview && !busy && (
          <div className="pending-config-overlay" role="status">
            <span>
              <strong>配置尚未应用</strong>
              <small>当前画布仍是上一次处理结果</small>
            </span>
            <Button size="sm" onClick={onProcess}>
              <Play data-icon="inline-start" /> 开始处理
            </Button>
          </div>
        )}
        {busy && (
          <div className="processing-overlay" role="status">
            <span className="processing-bar" />
            <strong>正在重织像素…</strong>
            <small>本次配置正通过 Tauri IPC 交给本地图像引擎</small>
          </div>
        )}
      </div>
    </main>
  );
}
