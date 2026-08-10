# Beadloom（豆织）

Beadloom 是一个桌面拼豆工作台，把照片转换为可直接照着摆放的像素图纸。新工作台使用
Tauri 2、React 和 Rust 桌面壳，现有 Pillow、CUDA、主体分离与 AnimeGANv2 图像能力继续由
本地 Python 工作进程提供。照片、卡通化和图纸生成都在本机完成；只有首次准备可选模型时需要
联网。

## Tauri 工作台（推荐）

首次在 Ubuntu / Debian 准备 Tauri 的 WebKitGTK 编译依赖：

```bash
sudo apt install build-essential curl wget file libxdo-dev libssl-dev \
  libdbus-1-dev libwebkit2gtk-4.1-dev libayatana-appindicator3-dev librsvg2-dev
```

先在 `blacksmith` 根目录准备 Python 图像环境，再启动桌面页面：

```bash
uv sync --all-extras
cd apps/beadloom/desktop
pnpm install
pnpm tauri dev
```

新界面采用素材、画布、检查器三栏布局；规格、色彩、图像处理和导出分为独立标签页。尺寸仍按
“1 颗对应原图 N × N 像素”计算。滑条只修改待应用配置，确认后点击“开始处理”才会生成预览，
避免高开销模型任务在拖动过程中排队；实际颗数只统计非透明格。
`Ctrl/Command + O` 打开照片，`Ctrl/Command + S` 或 `E` 导出图纸。

架构边界如下：

- **Rust / Tauri**：原生窗口、文件选择、进程隔离和生命周期。
- **React**：工作台交互、动态参数、预览和历史浏览；基础控件复用 `@heliannuuthus/ui`。
- **Python worker**：Pillow 转换、CIE Lab 色板选择、CUDA 匹配、主体分离、卡通模型与导出。
- **SQLite**：仅在明确导出成功后记录项目历史，处理预览不污染历史。

可以用环境变量 `BEADLOOM_PYTHON` 指向自定义 Python 解释器；未设置时桌面壳优先使用
`blacksmith/.venv/bin/python`。

## Qt 6 旧界面

原 Qt 6 界面仍保留，方便无 WebKitGTK 环境时使用。在 `blacksmith` 根目录执行：


```bash
uv sync --all-extras
uv run beadloom
```

也可以启动时直接打开照片：

```bash
uv run beadloom photo.jpg
```

检测到 CUDA 后，界面会默认开启“GPU 加速”：画布通过 Qt OpenGL 绘制，拼豆颜色的最近邻
匹配交给 CUDA。首次启用需安装可选依赖：

```bash
uv sync --package beadloom --extra gpu
```

照片解码、像素块采样、色板分析和文件导出仍由 CPU 完成；开启“渐变抖动”时，由于误差扩散
需要逐像素依赖前一步结果，颜色匹配也会自动回退 CPU。

照片出现背景粘连时，可开启“主体分离”。“插画 / 动漫”使用本地 `isnet-anime` 模型，适合
像素画、动漫和卡通人物；“真人照片”使用 `u2net_human_seg`。生成透明背景后，缩小时采用
预乘 Alpha 采样，避免透明区域原有颜色渗入头发和肩部。首次使用先安装：

```bash
uv sync --package beadloom --extra background
```

模型只在首次启用时加载，原始软蒙版会按当前照片和模型缓存；之后调整“主体保留阈值”会立即重算
边缘，不会重复做人像分割。浅色衣物或白色背景下主体缺失时应降低该阈值；数值越低，保留内容
越多，但也可能带回少量背景。对于边界颜色稳定的纯色背景，Beadloom 还会自动修补主体内部被
模型误删、且 CIE Lab 感知色差（ΔE）明显不同于背景的封闭区域。“拼豆透明阈值”是生成
图纸时忽略半透明拼豆的阈值，两者互不影响。

尺寸参数变化后，右侧会先显示整张画布的颗数上限；图纸生成完成后改为显示画布格数、实际非空
拼豆颗数及占比。实际颗数等于颜色用量清单之和，透明背景和低于拼豆透明阈值的格子不计入。

“拼豆直径”默认是常见的 `5.0 mm`，也可以按实际品牌调整。物理尺寸分为：

- **底板尺寸**：完整图纸网格宽高乘以拼豆直径，用于准备底板空间。
- **主体尺寸**：非透明拼豆的最小包围框宽高乘以拼豆直径，不把四周透明空格算进去。

两组尺寸会显示为厘米，并在点击“开始处理”后按当前像素尺寸、透明背景和拼豆直径更新；导出的
JSON 也包含毫米单位的完整尺寸数据。

人物卡通化使用 MIT 许可的
[AnimeGANv2 PyTorch 实现](https://github.com/bryandlee/animegan2-pytorch)及
`face_paint_512_v2` 权重。RTX 3080 会自动使用 CUDA，模型只处理最长边不超过 1024 px 的
中间图，再恢复原始尺寸与 Alpha 通道。当前工作区可复用 `fluxtext-worker` 的 CUDA PyTorch
环境；独立安装可执行：

```bash
mkdir -p models/beadloom-cartoon-worker
git clone --depth 1 https://github.com/bryandlee/animegan2-pytorch.git \
  models/beadloom-cartoon-worker/animegan2-pytorch
uv venv models/beadloom-cartoon-worker/.venv --python 3.12
uv pip install --python models/beadloom-cartoon-worker/.venv/bin/python torch torchvision pillow
```

启用“卡通化”后只在当前照片或主体分离结果变化时运行一次；像素尺寸、颜色数量、抖动等图纸
参数可以继续调整，点击“开始处理”后统一应用；卡通化和主体分离可单独启用，也可组合使用。

## 使用流程

1. 选择或拖入一张照片。
2. 拖动像素块滑条，设置“1 颗拼豆对应原图 N×N 个像素”；图纸宽高由原图像素尺寸
   自动推导。
3. 默认开启“自适应颜色”，会根据照片复杂度自动选择合适的颜色数量；关闭后可手动调节。
4. 按需调整照片适配、边缘细节、抖动和透明度阈值。
5. 点击“开始处理”，通过 Tauri IPC 把当前配置交给本地图像引擎。
6. 查看颜色编号与用量，最后导出整套制作文件。

## 导出历史

每次明确点击导出后，Beadloom 会把原图路径、导出位置、转换参数、颜色和颗数、底板与主体
宽高以及全部产物路径写入 SQLite。未点击“开始处理”的待应用配置不会触发推理，也不会写入
历史。

Linux 默认数据库位置：

```text
~/.local/share/beadloom/history.sqlite3
```

如果设置了 `XDG_DATA_HOME`，实际位置为
`$XDG_DATA_HOME/beadloom/history.sqlite3`。顶部“历史记录”窗口会显示完整路径，并可直接打开
数据库所在目录。数据库使用 `schema_migrations` 管理版本；迁移在事务中执行，当前初始版本
为 `1`，代码同时提供回滚到版本 `0` 的路径。

每次导出会生成：

- `*.pixel.png`：无网格像素预览
- `*.pattern.png`：带颜色编号、5 格粗分隔线和图例的制作图纸
- `*.grid.csv`：逐行排珠编号，可在表格软件中打开
- `*.json`：网格、物理宽高、颜色用量和完整排珠数据

像素块可以调到 `1 px/颗`。编号图纸会根据实际生成画布的像素尺寸判断是否安全，不再按
拼豆格数设置固定上限；例如 `118 × 256` 格可以正常绘制。只有最终编号画布超过
`16384 × 16384 px` 或约 6400 万像素时，才会跳过可能占用数百 MB 至数 GB 的编号 PNG，
像素预览、CSV 和 JSON 仍会正常生成。

## 内置与自定义色板

桌面版可直接切换三套内置色板：

- `MARD 标准 · 221 色`：国内默认色板，覆盖 A–H、M 九个标准系列。MARD 完整参考
  体系另含 70 个扩展色，共 291 色。
- `Artkal S · 5 mm 官方 RGB`：Artkal S 系列目录共 225 色，官方 2024 RGB
  参考表为其中 173 个普通/可数字匹配色提供了 RGB；金、银、铜等效果色没有伪造近似值。
- `通用基础 · 36 色`：品牌无关的快速草图色板，不对应具体商品货号。

RGB/HEX 只是屏幕参考值，购买前仍应以实物色卡为准。内置数据来源：

- MARD 221：PixelBeads MARD Color Chart，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
  使用，<https://www.pixel-beads.com/zh-tw/mard-bead-color-chart>
- Artkal S：Artkal 官方 RGB Color Chart，
  <https://www.artkalfusebeads.com/pages/s-color-chart>

如果使用其他品牌或自己的库存，可把色卡保存为 CSV：

```csv
code,name,hex
H01,Black,#1E1F23
H02,White,#F5F4EE
H03,Red,#CF2D36
```

在“色彩”页点击“导入”，自定义色板会覆盖当前内置色板；图纸格子、颜色清单、CSV 和
JSON 都会使用导入的货号。

## 验证

```bash
uv run ruff check apps/beadloom
uv run mypy apps/beadloom/src
uv run pytest apps/beadloom/tests
```
