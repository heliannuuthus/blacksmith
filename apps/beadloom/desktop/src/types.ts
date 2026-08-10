export type ViewMode = "original" | "pixel" | "pattern";
export type InspectorTab = "size" | "color" | "image" | "export";

export interface PaletteInfo {
  id: string;
  name: string;
  short_name: string;
  description: string;
  matchable_size: number;
  catalog_size: number;
  specification: string;
  source_url: string | null;
  verified_at: string | null;
  notice: string | null;
  license_name: string | null;
  license_url: string | null;
  custom: boolean;
}

export interface Capabilities {
  cuda: boolean;
  subject_separation: boolean;
  cartoonization: boolean;
  history_path: string;
  default_palette_id: string;
  palettes: PaletteInfo[];
}

export interface InspectResult {
  source_path: string;
  source_width: number;
  source_height: number;
  source_data_url: string;
}

export interface ConversionSettings {
  pixel_size: number;
  max_colors: number;
  adaptive_colors: boolean;
  dither: boolean;
  alpha_threshold: number;
  preserve_detail: boolean;
  backend: "cpu" | "cuda";
  subject_separation: boolean;
  subject_threshold: number;
  subject_model: "isnet-anime" | "u2net_human_seg";
  cartoonized: boolean;
  bead_diameter_mm: number;
  palette_id: string;
  palette_path?: string;
}

export interface ColorUsage {
  code: string;
  name: string;
  hex: string;
  count: number;
}

export interface PreviewResult {
  source_path: string;
  source_width: number;
  source_height: number;
  source_data_url: string;
  preview_data_url: string;
  grid_width: number;
  grid_height: number;
  bead_count: number;
  occupied_width: number;
  occupied_height: number;
  board_width_mm: number;
  board_height_mm: number;
  subject_width_mm: number;
  subject_height_mm: number;
  backend: "cpu" | "cuda";
  palette_size: number;
  palette: PaletteInfo;
  numbered_pattern_available: boolean;
  colors: ColorUsage[];
}

export interface HistoryEntry {
  id: number;
  created_at: string;
  source_path: string;
  output_dir: string;
  output_stem: string;
  grid_width: number;
  grid_height: number;
  bead_count: number;
  color_count: number;
  preview_path: string;
}

export interface HistoryResult {
  database_path: string;
  entries: HistoryEntry[];
}

export interface ExportResult extends PreviewResult {
  history_id: number;
  files: {
    preview: string;
    pattern: string | null;
    csv: string;
    json: string;
  };
}
