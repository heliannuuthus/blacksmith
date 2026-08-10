import { Button } from "@heliannuuthus/ui/button";
import { Slider } from "@heliannuuthus/ui/slider";
import { Switch } from "@heliannuuthus/ui/switch";
import { Tabs } from "@heliannuuthus/ui/tabs";
import { Check, FileDown, Palette, Sparkles, Upload } from "lucide-react";
import type {
  Capabilities,
  ConversionSettings,
  InspectorTab,
  PreviewResult,
} from "../types";

interface InspectorProps {
  busy: boolean;
  capabilities?: Capabilities;
  pending: boolean;
  preview?: PreviewResult;
  settings: ConversionSettings;
  tab: InspectorTab;
  onChange: (patch: Partial<ConversionSettings>) => void;
  onExport: () => void;
  onImportPalette: () => void;
  onTabChange: (tab: InspectorTab) => void;
}

function SettingRow({
  label,
  description,
  value,
  children,
}: {
  label: string;
  description?: string;
  value?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="setting-block">
      <div className="setting-copy">
        <span>{label}</span>
        {value && <strong>{value}</strong>}
      </div>
      {children}
      {description && <small>{description}</small>}
    </div>
  );
}

function ToggleRow({
  checked,
  disabled,
  label,
  note,
  onChange,
}: {
  checked: boolean;
  disabled?: boolean;
  label: string;
  note?: string;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label className={`toggle-row ${disabled ? "disabled" : ""}`}>
      <span>
        <strong>{label}</strong>
        {note && <small>{note}</small>}
      </span>
      <Switch checked={checked} disabled={disabled} onChange={onChange} />
    </label>
  );
}

const cm = (value?: number) => value === undefined ? "—" : `${(value / 10).toFixed(1)} cm`;

export function Inspector({
  busy,
  capabilities,
  pending,
  preview,
  settings,
  tab,
  onChange,
  onExport,
  onImportPalette,
  onTabChange,
}: InspectorProps) {
  const selectedBuiltIn = capabilities?.palettes.find(
    (palette) => palette.id === settings.palette_id,
  );
  const activePalette = settings.palette_path ? preview?.palette : selectedBuiltIn;
  const paletteLimit = activePalette?.matchable_size ?? preview?.palette_size ?? 36;

  const sizePanel = (
    <div className="inspector-panel">
      <div className="measure-hero">
        <span>1 颗拼豆</span>
        <strong>{settings.pixel_size} × {settings.pixel_size}<small> px</small></strong>
        <p>
          {pending
            ? "配置待处理"
            : preview
              ? `${preview.grid_width} × ${preview.grid_height} 格`
              : "等待照片"}
        </p>
      </div>
      <SettingRow
        label="每颗对应像素"
        value={`${settings.pixel_size} px`}
        description="1 px 最精细；数值越大，图纸越简洁。"
      >
        <Slider
          effect="none"
          min={1}
          max={256}
          step={1}
          value={settings.pixel_size}
          onValueChange={(value) => onChange({ pixel_size: value })}
        />
      </SettingRow>
      <SettingRow label="拼豆直径" value={`${settings.bead_diameter_mm.toFixed(1)} mm`}>
        <Slider
          effect="none"
          min={2.6}
          max={10}
          step={0.1}
          value={settings.bead_diameter_mm}
          onValueChange={(value) => onChange({ bead_diameter_mm: value })}
        />
      </SettingRow>
      <div className="metric-grid">
        <div><span>实际颗数</span><strong>{preview?.bead_count.toLocaleString() ?? "—"}</strong></div>
        <div><span>占用颜色</span><strong>{preview?.colors.length ?? "—"}</strong></div>
        <div><span>底板尺寸</span><strong>{cm(preview?.board_width_mm)} × {cm(preview?.board_height_mm)}</strong></div>
        <div><span>主体尺寸</span><strong>{cm(preview?.subject_width_mm)} × {cm(preview?.subject_height_mm)}</strong></div>
      </div>
    </div>
  );

  const colorPanel = (
    <div className="inspector-panel">
      <ToggleRow
        checked={settings.adaptive_colors}
        label="自适应颜色"
        note="按照片复杂度自动决定用色数量"
        onChange={(adaptive_colors) => onChange({ adaptive_colors })}
      />
      <SettingRow label="颜色上限" value={`${settings.max_colors} 色`}>
        <Slider
          effect="none"
          disabled={settings.adaptive_colors}
          min={2}
          max={Math.max(2, paletteLimit)}
          step={1}
          value={Math.min(settings.max_colors, paletteLimit)}
          onValueChange={(value) => onChange({ max_colors: value })}
        />
      </SettingRow>
      <div className="palette-heading">
        <span><Palette aria-hidden /> 内置色板</span>
        <small>CIE Lab 感知匹配</small>
      </div>
      <div className="palette-options">
        {(capabilities?.palettes ?? []).map((palette) => {
          const selected = !settings.palette_path && settings.palette_id === palette.id;
          return (
            <button
              className={selected ? "palette-option active" : "palette-option"}
              key={palette.id}
              onClick={() => onChange({
                palette_id: palette.id,
                palette_path: undefined,
                max_colors: Math.min(settings.max_colors, palette.matchable_size),
              })}
              type="button"
            >
              <span className="palette-option-mark">{selected ? <Check aria-hidden /> : null}</span>
              <span className="palette-option-copy">
                <strong>{palette.name}</strong>
                <small>{palette.description}</small>
              </span>
              <span className="palette-option-count">
                <strong>{palette.matchable_size}</strong>
                <small>可匹配色</small>
              </span>
            </button>
          );
        })}
      </div>
      <div className={`custom-palette ${settings.palette_path ? "active" : ""}`}>
        <span>
          <strong>{settings.palette_path ? (preview?.palette.name ?? "自定义色板") : "自己的品牌色卡"}</strong>
          <small>
            {settings.palette_path
              ? `${preview?.palette.matchable_size ?? "—"} 色 · 已覆盖内置色板`
              : "CSV 需包含 code、name、hex"}
          </small>
        </span>
        <Button size="xs" variant="ghost" onClick={onImportPalette}>
          <Upload data-icon="inline-start" /> {settings.palette_path ? "更换" : "导入"}
        </Button>
      </div>
      {activePalette?.notice && <p className="palette-notice">{activePalette.notice}</p>}
      <ToggleRow checked={settings.dither} label="渐变抖动" note="改善平滑渐变；会回退 CPU" onChange={(dither) => onChange({ dither })} />
      <ToggleRow checked={settings.preserve_detail} label="边缘增强" note="适合五官、线稿与小字" onChange={(preserve_detail) => onChange({ preserve_detail })} />
      <div className="color-usage">
        {(preview?.colors ?? []).slice(0, 10).map((color) => (
          <div key={color.code}>
            <span className="swatch" style={{ backgroundColor: color.hex }} />
            <span><strong>{color.code}</strong><small>{color.name}</small></span>
            <b>{color.count}</b>
          </div>
        ))}
      </div>
    </div>
  );

  const imagePanel = (
    <div className="inspector-panel">
      <ToggleRow
        checked={settings.subject_separation}
        disabled={!capabilities?.subject_separation}
        label="主体分离"
        note={capabilities?.subject_separation ? "本机模型，生成透明背景" : "安装 beadloom[background] 后可用"}
        onChange={(subject_separation) => onChange({ subject_separation })}
      />
      {settings.subject_separation && (
        <>
          <div className="segmented-control">
            <button className={settings.subject_model === "isnet-anime" ? "active" : ""} onClick={() => onChange({ subject_model: "isnet-anime" })} type="button">插画 / 动漫</button>
            <button className={settings.subject_model === "u2net_human_seg" ? "active" : ""} onClick={() => onChange({ subject_model: "u2net_human_seg" })} type="button">真人照片</button>
          </div>
          <SettingRow
            label="主体保留阈值"
            value={String(settings.subject_threshold)}
            description="越低保留越多；浅色头发或白衣缺失时向左调。"
          >
            <Slider effect="none" min={0} max={120} step={1} value={settings.subject_threshold} onValueChange={(value) => onChange({ subject_threshold: value })} />
          </SettingRow>
        </>
      )}
      <ToggleRow
        checked={settings.cartoonized}
        disabled={!capabilities?.cartoonization}
        label="卡通化"
        note={capabilities?.cartoonization ? "AnimeGANv2 · 本地运行" : "本地模型未准备"}
        onChange={(cartoonized) => onChange({ cartoonized })}
      />
      <SettingRow
        label="拼豆透明阈值"
        value={String(settings.alpha_threshold)}
        description="只影响半透明格是否计入实际颗数。"
      >
        <Slider effect="none" min={0} max={255} step={1} value={settings.alpha_threshold} onValueChange={(value) => onChange({ alpha_threshold: value })} />
      </SettingRow>
      <ToggleRow
        checked={settings.backend === "cuda"}
        disabled={!capabilities?.cuda || settings.dither}
        label="GPU 颜色匹配"
        note={capabilities?.cuda ? "CUDA 可用；抖动开启时自动 CPU" : "当前未检测到 CUDA"}
        onChange={(checked) => onChange({ backend: checked ? "cuda" : "cpu" })}
      />
    </div>
  );

  const exportPanel = (
    <div className="inspector-panel">
      <div className="export-card">
        <span className="export-mark"><Sparkles aria-hidden /></span>
        <h3>制作套件</h3>
        <p>一次导出像素预览、编号图纸、CSV 排珠表和 JSON 数据。</p>
        <ul>
          <li><span /> 实际非空颗数与颜色用量</li>
          <li><span /> 底板尺寸与主体物理尺寸</li>
          <li><span /> SQLite 历史记录</li>
        </ul>
        {!preview?.numbered_pattern_available && preview && (
          <div className="export-warning">当前网格的编号 PNG 过大，将保留像素图、CSV 和 JSON。</div>
        )}
        <Button block size="lg" disabled={!preview || busy || pending} onClick={onExport}>
          <FileDown data-icon="inline-start" /> 选择目录并导出
        </Button>
      </div>
    </div>
  );

  return (
    <aside className="inspector">
      <div className="inspector-heading">
        <span className="eyebrow">PATTERN</span>
        <h2>图纸检查器</h2>
      </div>
      <Tabs
        animation="fade"
        variant="line"
        value={tab}
        onValueChange={(value) => onTabChange(value as InspectorTab)}
        listClassName="inspector-tabs"
        panelClassName="inspector-tab-panel"
        items={[
          { value: "size", label: "规格", content: sizePanel },
          { value: "color", label: "色彩", content: colorPanel },
          { value: "image", label: "图像", content: imagePanel },
          { value: "export", label: "导出", content: exportPanel },
        ]}
      />
    </aside>
  );
}
