import { Button } from "@heliannuuthus/ui/button";
import { Clock3, Database, ImagePlus, Layers3 } from "lucide-react";
import type { HistoryEntry } from "../types";

interface ProjectRailProps {
  history: HistoryEntry[];
  sourcePath?: string;
  sourcePreview?: string;
  databasePath?: string;
  onOpen: () => void;
  onOpenHistory: (entry: HistoryEntry) => void;
}

const fileName = (path: string) => path.split(/[\\/]/).pop() || path;

export function ProjectRail({
  history,
  sourcePath,
  sourcePreview,
  databasePath,
  onOpen,
  onOpenHistory,
}: ProjectRailProps) {
  return (
    <aside className="project-rail">
      <div className="rail-heading">
        <span className="eyebrow">MATERIAL</span>
        <h2>素材与项目</h2>
      </div>

      <button className="source-card" onClick={onOpen} type="button">
        {sourcePreview ? (
          <img src={sourcePreview} alt="" />
        ) : (
          <span className="source-empty">
            <ImagePlus aria-hidden />
          </span>
        )}
        <span>
          <strong>{sourcePath ? fileName(sourcePath) : "放入一张照片"}</strong>
          <small>{sourcePath ? "点击替换素材" : "PNG · JPG · WEBP"}</small>
        </span>
      </button>

      <Button variant="outline" block onClick={onOpen}>
        <ImagePlus data-icon="inline-start" />
        选择照片
      </Button>

      <div className="rail-section-title">
        <span><Clock3 aria-hidden /> 最近导出</span>
        <span className="count">{history.length}</span>
      </div>

      <div className="history-list">
        {history.length === 0 ? (
          <div className="history-empty">
            <Layers3 aria-hidden />
            <span>完成第一张图纸后，记录会保存在这里。</span>
          </div>
        ) : (
          history.slice(0, 8).map((entry) => (
            <button
              className="history-row"
              key={entry.id}
              onClick={() => onOpenHistory(entry)}
              type="button"
            >
              <span className="history-dot" />
              <span>
                <strong>{entry.output_stem}</strong>
                <small>{entry.grid_width} × {entry.grid_height} · {entry.bead_count.toLocaleString()} 颗</small>
              </span>
            </button>
          ))
        )}
      </div>

      <div className="database-note" title={databasePath}>
        <Database aria-hidden />
        <span>
          <strong>本地历史</strong>
          <small>SQLite · 自动保存导出记录</small>
        </span>
      </div>
    </aside>
  );
}
