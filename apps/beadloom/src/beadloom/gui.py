from __future__ import annotations

import argparse
import signal
import sqlite3
import sys
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import cast

from PIL import Image, ImageOps
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QBrush,
    QCloseEvent,
    QColor,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPixmap,
    QResizeEvent,
    QShortcut,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .background import (
    ILLUSTRATION_MODEL,
    PHOTO_MODEL,
    background_removal_available,
    refine_portrait_mask,
    segment_portrait,
)
from .cartoon import cartoonization_available, cartoonize_portrait
from .core import (
    ConversionOptions,
    Pattern,
    calculate_physical_dimensions,
    convert_image,
    cuda_available,
)
from .history import HistoryDraft, HistoryRepository
from .palette import DEFAULT_PALETTE, PaletteColor, load_palette
from .render import (
    OutputFiles,
    can_render_numbered,
    numbered_canvas_size,
    render_pattern,
    render_preview,
    save_pattern,
)

IMAGE_FILTER = "图片文件 (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff);;所有文件 (*)"

APP_STYLE = """
* {
    font-family: "Avenir Next", "Noto Sans CJK SC", "Source Han Sans SC", sans-serif;
    font-size: 14px;
    color: #e6edf3;
}
QMainWindow, QWidget#appRoot {
    background: #0d1117;
}
QWidget#inspectorContent {
    background: #161b22;
}
QFrame#topBar {
    background: #161b22;
    border-bottom: 1px solid #30363d;
}
QLabel#brandTitle {
    font-family: "Avenir Next Demi Bold", "Noto Sans CJK SC", sans-serif;
    font-size: 20px;
    font-weight: 700;
    color: #f0f6fc;
}
QLabel#brandSubtitle, QLabel[role="muted"] {
    color: #8b949e;
    font-size: 12px;
}
QLabel[role="sectionTitle"] {
    color: #f0f6fc;
    font-size: 15px;
    font-weight: 700;
}
QLabel[role="eyebrow"] {
    color: #8b949e;
    font-size: 10px;
    font-weight: 800;
}
QLabel#sizeSummary {
    color: #f0f6fc;
    font-size: 20px;
    font-weight: 700;
}
QFrame#card {
    background: transparent;
    border: none;
    border-radius: 0;
}
QFrame#canvasCard {
    background: #0d1117;
    border: none;
    border-radius: 0;
}
QFrame#sidePanel, QFrame#inspectorPanel {
    background: #161b22;
}
QFrame#sidePanel {
    border-right: 1px solid #30363d;
}
QFrame#inspectorPanel {
    border-left: 1px solid #30363d;
}
QFrame#panelSection {
    background: transparent;
    border-top: 1px solid #30363d;
}
QFrame#settingsNote {
    background: #21262d;
    border: 1px solid #30363d;
    border-radius: 8px;
}
QLabel#settingsNoteTitle {
    color: #c9d1d9;
    font-weight: 700;
}
QLineEdit, QSpinBox, QComboBox {
    background: #21262d;
    border: 1px solid #30363d;
    border-radius: 8px;
    min-height: 36px;
    padding: 0 10px;
    selection-background-color: #2f81f7;
}
QLineEdit:hover, QSpinBox:hover, QComboBox:hover {
    background: #262c33;
}
QLineEdit:focus, QSpinBox:focus, QComboBox:focus {
    background: #21262d;
    border: 1px solid #2f81f7;
}
QPushButton {
    min-height: 38px;
    padding: 0 14px;
    background: #21262d;
    border: 1px solid #30363d;
    border-radius: 8px;
    font-weight: 650;
}
QPushButton:hover {
    background: #30363d;
}
QPushButton:pressed {
    background: #3b434d;
}
QPushButton[role="primary"] {
    color: #ffffff;
    background: #238636;
    border-color: #2ea043;
}
QPushButton[role="primary"]:hover {
    background: #2ea043;
}
QPushButton[role="primary"]:pressed {
    background: #238636;
}
QPushButton[role="quiet"] {
    color: #58a6ff;
    background: transparent;
    border: none;
    padding: 0 8px;
}
QPushButton[role="quiet"]:hover {
    background: #1f2937;
}
QToolButton {
    background: transparent;
    border: none;
    border-radius: 8px;
    min-width: 32px;
    min-height: 32px;
    font-weight: 700;
}
QToolButton:hover {
    background: #21262d;
}
QGraphicsView {
    background: #080b10;
    border: none;
}
QTabWidget::pane {
    border: 1px solid #30363d;
    border-radius: 6px;
    background: #080b10;
}
QTabBar::tab {
    color: #8b949e;
    background: transparent;
    padding: 8px 16px;
    margin-right: 3px;
    border-bottom: 2px solid transparent;
    font-weight: 650;
}
QTabBar::tab:selected {
    color: #f0f6fc;
    border-bottom: 2px solid #2f81f7;
}
QScrollArea, QScrollArea > QWidget > QWidget, QListWidget {
    background: transparent;
    border: none;
}
QListWidget {
    outline: none;
}
QListWidget::item {
    padding: 5px 2px;
    border-bottom: 1px solid #21262d;
}
QProgressBar {
    min-height: 4px;
    max-height: 4px;
    border: none;
    border-radius: 2px;
    background: #30363d;
}
QProgressBar::chunk {
    border-radius: 2px;
    background: #2f81f7;
}
QLabel#statusBadge {
    color: #8b949e;
    background: #21262d;
    border-radius: 8px;
    padding: 6px 10px;
}
QLabel#statusBadge[status="ready"] {
    color: #7ee787;
    background: #173d24;
}
QSlider {
    background: transparent;
    border: none;
    min-height: 18px;
    max-height: 18px;
}
QSlider:focus {
    border: none;
    outline: none;
}
QSlider::groove:horizontal {
    height: 4px;
    background: transparent;
    border: none;
}
QSlider::sub-page:horizontal {
    background: #2f81f7;
    border: none;
    border-radius: 2px;
}
QSlider::add-page:horizontal {
    background: #30363d;
    border: none;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 18px;
    height: 18px;
    margin: -7px 0;
    border-radius: 9px;
    background: #2f81f7;
    border: none;
}
QSlider:disabled::sub-page:horizontal {
    background: #30363d;
}
QSlider:disabled::handle:horizontal {
    background: #484f58;
    border: none;
}
QSplitter::handle {
    background: #30363d;
}
QSplitter::handle:horizontal {
    width: 1px;
}
"""


def pil_to_pixmap(image: Image.Image) -> QPixmap:
    rgba = image.convert("RGBA")
    data = rgba.tobytes("raw", "RGBA")
    qimage = QImage(data, rgba.width, rgba.height, QImage.Format.Format_RGBA8888).copy()
    return QPixmap.fromImage(qimage)


def create_app_icon(size: int = 64) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor("#2563eb"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(QRectF(2, 2, size - 4, size - 4), 13, 13)
    painter.setFont(QFont("Avenir Next", round(size * 0.48), QFont.Weight.Bold))
    painter.setPen(QColor("#ffffff"))
    painter.drawText(QRectF(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, "B")
    painter.end()
    return QIcon(pixmap)


class ImageCanvas(QGraphicsView):
    def __init__(self, placeholder: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.placeholder = placeholder
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setBackgroundBrush(QBrush(QColor("#090d12")))
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("拖动平移 · Ctrl/Alt + 滚轮缩放")
        self.pixmap_item: QGraphicsPixmapItem | None = None
        self.image_rect = QRectF()
        self.fit_mode = True
        self._show_placeholder()

    def _show_placeholder(self) -> None:
        scene = self.scene()
        scene.clear()
        label = scene.addText(self.placeholder)
        label.setDefaultTextColor(QColor("#6e7681"))
        label.setFont(QFont("Avenir Next", 14))
        bounds = label.boundingRect()
        label.setPos(-bounds.width() / 2, -bounds.height() / 2)
        scene.setSceneRect(-360, -220, 720, 440)
        self.pixmap_item = None
        self.image_rect = QRectF()

    def set_image(self, image: Image.Image, *, pixelated: bool = False) -> None:
        scene = self.scene()
        scene.clear()
        pixmap = pil_to_pixmap(image)
        self.pixmap_item = scene.addPixmap(pixmap)
        mode = (
            Qt.TransformationMode.FastTransformation
            if pixelated
            else Qt.TransformationMode.SmoothTransformation
        )
        self.pixmap_item.setTransformationMode(mode)
        self.image_rect = QRectF(0, 0, pixmap.width(), pixmap.height())
        scene.setSceneRect(self.image_rect)
        self.fit_to_view()

    def fit_to_view(self) -> None:
        if self.pixmap_item is None:
            return
        self.fit_mode = True
        self.resetTransform()
        self.fitInView(self.image_rect, Qt.AspectRatioMode.KeepAspectRatio)

    def actual_size(self) -> None:
        if self.pixmap_item is None:
            return
        self.fit_mode = False
        self.resetTransform()
        self.centerOn(self.image_rect.center())

    def zoom(self, factor: float, anchor_position: QPointF | None = None) -> None:
        if self.pixmap_item is None:
            return
        scene_anchor = (
            self.mapToScene(anchor_position.toPoint()) if anchor_position is not None else None
        )
        current = self.transform().m11()
        target = max(0.05, min(16.0, current * factor))
        if abs(target - current) < 1e-9:
            return
        self.fit_mode = False
        self.scale(target / current, target / current)
        if anchor_position is not None and scene_anchor is not None:
            moved_anchor = self.mapToScene(anchor_position.toPoint())
            center = self.mapToScene(self.viewport().rect().center())
            self.centerOn(center + scene_anchor - moved_anchor)

    def wheelEvent(self, event: QWheelEvent) -> None:
        modifiers = Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.ControlModifier
        if event.modifiers() & modifiers:
            delta = event.pixelDelta().y() or event.angleDelta().y()
            if delta:
                self.zoom(1.2 ** (delta / 120), event.position())
                event.accept()
                return
        super().wheelEvent(event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self.fit_mode and self.pixmap_item is not None:
            self.fitInView(self.image_rect, Qt.AspectRatioMode.KeepAspectRatio)


ConversionPayload = tuple[int, Pattern, Image.Image]
DiagramPayload = tuple[int, Image.Image]
BackgroundPayload = tuple[int, Image.Image]
CartoonPayload = tuple[int, Image.Image, Image.Image]


def _convert_and_render(
    job_id: int,
    image: Image.Image,
    options: ConversionOptions,
    palette: tuple[PaletteColor, ...],
) -> ConversionPayload:
    pattern = convert_image(image, options, palette)
    preview_scale = max(3, min(14, 960 // pattern.width))
    return job_id, pattern, render_preview(pattern, preview_scale)


def _render_diagram(job_id: int, pattern: Pattern) -> DiagramPayload:
    return job_id, render_pattern(pattern, _diagram_cell_size(pattern))


def _diagram_cell_size(pattern: Pattern) -> int:
    return 18 if max(pattern.width, pattern.height) > 80 else 24


class BeadloomWindow(QMainWindow):
    conversion_completed = Signal(object)
    conversion_failed = Signal(object)
    diagram_completed = Signal(object)
    background_completed = Signal(object)
    background_failed = Signal(object)
    cartoon_completed = Signal(object)
    cartoon_failed = Signal(object)

    def __init__(
        self,
        initial_image: Path | None = None,
        history_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.image: Image.Image | None = None
        self.original_image: Image.Image | None = None
        self.segmented_image: Image.Image | None = None
        self.cutout_image: Image.Image | None = None
        self.cartoon_image: Image.Image | None = None
        self.cartoon_source: Image.Image | None = None
        self.pattern: Pattern | None = None
        self.bead_palette: tuple[PaletteColor, ...] = DEFAULT_PALETTE
        self.source_path: Path | None = None
        self.output_dir = Path.cwd()
        self.history_repository: HistoryRepository | None = None
        self.history_error: str | None = None
        try:
            self.history_repository = HistoryRepository(history_path)
        except (OSError, sqlite3.Error) as error:
            self.history_error = str(error)
        self.job_generation = 0
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="beadloom")
        self.diagram_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="beadloom-grid"
        )
        self.background_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="beadloom-background"
        )
        self.cartoon_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="beadloom-cartoon"
        )
        self.background_generation = 0
        self.cartoon_generation = 0
        self.generation_running = False
        self.generation_pending = False
        self.closing = False
        self.regenerate_timer = QTimer(self)
        self.regenerate_timer.setSingleShot(True)
        self.regenerate_timer.setInterval(180)
        self.regenerate_timer.timeout.connect(self.generate_pattern)

        self.setWindowTitle("Beadloom · 照片转拼豆图纸")
        self.setWindowIcon(create_app_icon())
        self._fit_window_to_screen()
        self.setAcceptDrops(True)
        self._build_ui()
        self._install_shortcuts()
        self.conversion_completed.connect(self._conversion_completed)
        self.conversion_failed.connect(self._conversion_failed)
        self.diagram_completed.connect(self._diagram_completed)
        self.background_completed.connect(self._background_completed)
        self.background_failed.connect(self._background_failed)
        self.cartoon_completed.connect(self._cartoon_completed)
        self.cartoon_failed.connect(self._cartoon_failed)

        if initial_image is not None:
            QTimer.singleShot(0, lambda: self.load_image(initial_image))

    def _fit_window_to_screen(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            self.setMinimumSize(900, 680)
            self.resize(1280, 820)
            return
        available = screen.availableGeometry()
        maximum_width = max(640, available.width() - 32)
        maximum_height = max(560, available.height() - 32)
        minimum_width = min(900, maximum_width)
        minimum_height = min(680, maximum_height)
        target_width = max(minimum_width, min(1440, round(available.width() * 0.94)))
        target_height = max(minimum_height, min(920, round(available.height() * 0.94)))
        self.setMinimumSize(minimum_width, minimum_height)
        self.resize(target_width, target_height)
        self.move(
            available.left() + (available.width() - target_width) // 2,
            available.top() + (available.height() - target_height) // 2,
        )

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("appRoot")
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(self._build_top_bar())

        workspace = QSplitter(Qt.Orientation.Horizontal)
        workspace.setChildrenCollapsible(False)
        workspace.addWidget(self._build_sidebar())
        workspace.addWidget(self._build_canvas_card())
        workspace.addWidget(self._build_inspector())
        workspace.setSizes([240, 600, 360])
        workspace.setStretchFactor(0, 0)
        workspace.setStretchFactor(1, 1)
        workspace.setStretchFactor(2, 0)
        root_layout.addWidget(workspace, 1)

    def _build_top_bar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("topBar")
        bar.setFixedHeight(62)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(22, 0, 22, 0)
        layout.setSpacing(12)

        mark = QLabel("B")
        mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mark.setFixedSize(38, 38)
        mark.setStyleSheet(
            "background:#2f81f7;color:white;border-radius:8px;font-size:19px;font-weight:800;"
        )
        layout.addWidget(mark)
        brand = QVBoxLayout()
        brand.setSpacing(0)
        title = QLabel("Beadloom")
        title.setObjectName("brandTitle")
        subtitle = QLabel("拼豆图纸工作台")
        subtitle.setObjectName("brandSubtitle")
        brand.addWidget(title)
        brand.addWidget(subtitle)
        layout.addLayout(brand)
        layout.addStretch()

        self.history_button = QPushButton("历史记录")
        self.history_button.setEnabled(self.history_repository is not None)
        self.history_button.setToolTip(
            f"SQLite：{self.history_repository.path}"
            if self.history_repository is not None
            else f"历史数据库不可用：{self.history_error}"
        )
        self.history_button.clicked.connect(self.show_history)
        layout.addWidget(self.history_button)
        open_button = QPushButton("打开照片")
        open_button.clicked.connect(self.choose_image)
        layout.addWidget(open_button)
        export_button = QPushButton("导出整套图纸")
        export_button.setProperty("role", "primary")
        export_button.clicked.connect(self.export_pattern)
        layout.addWidget(export_button)
        return bar

    def _build_sidebar(self) -> QWidget:
        container = QFrame()
        container.setObjectName("sidePanel")
        container.setMinimumWidth(230)
        container.setMaximumWidth(330)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(16, 18, 16, 16)
        layout.setSpacing(14)
        heading = QLabel("项目")
        heading.setProperty("role", "sectionTitle")
        layout.addWidget(heading)
        layout.addWidget(self._build_source_card())
        layout.addWidget(self._build_usage_card())
        layout.addStretch()
        layout.addWidget(self._build_export_card())
        return container

    def _build_inspector(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("inspectorPanel")
        panel.setMinimumWidth(330)
        panel.setMaximumWidth(420)
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        container = QWidget()
        container.setObjectName("inspectorContent")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(12)
        heading = QLabel("图纸检查器")
        heading.setProperty("role", "sectionTitle")
        layout.addWidget(heading)
        layout.addWidget(self._build_settings_card())
        layout.addStretch()
        scroll.setWidget(container)
        outer.addWidget(scroll)
        return panel

    def _card(self, title: str, eyebrow: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 15, 16, 16)
        layout.setSpacing(9)
        eyebrow_label = QLabel(eyebrow.upper())
        eyebrow_label.setProperty("role", "eyebrow")
        title_label = QLabel(title)
        title_label.setProperty("role", "sectionTitle")
        layout.addWidget(eyebrow_label)
        layout.addWidget(title_label)
        return card, layout

    def _build_source_card(self) -> QWidget:
        card, layout = self._card("源照片", "SOURCE")
        self.source_path_label = QLabel("尚未选择文件")
        self.source_path_label.setProperty("role", "muted")
        self.source_path_label.setWordWrap(True)
        layout.addWidget(self.source_path_label)
        button = QPushButton("选择照片…")
        button.clicked.connect(self.choose_image)
        layout.addWidget(button)
        hint = QLabel("也可把图片拖入工作区")
        hint.setProperty("role", "muted")
        layout.addWidget(hint)
        return card

    def _build_settings_card(self) -> QWidget:
        card, layout = self._card("尺寸与颜色", "PATTERN")

        pixel_header = QHBoxLayout()
        pixel_header.addWidget(self._field_label("每颗对应像素"))
        pixel_header.addStretch()
        self.pixel_size_spin = self._spinbox(1, 64, 4)
        self.pixel_size_spin.setSuffix(" px")
        self.pixel_size_spin.setFixedWidth(94)
        pixel_header.addWidget(self.pixel_size_spin)
        layout.addLayout(pixel_header)

        self.size_summary = QLabel("1 颗 = 4 × 4 px")
        self.size_summary.setObjectName("sizeSummary")
        self.size_summary.setWordWrap(True)
        layout.addWidget(self.size_summary)
        self.size_slider = QSlider(Qt.Orientation.Horizontal)
        self.size_slider.setRange(1, 64)
        self.size_slider.setValue(4)
        self.size_slider.setPageStep(4)
        self.size_slider.setTickInterval(4)
        layout.addWidget(self.size_slider)
        slider_labels = QHBoxLayout()
        self.pixel_min_label = QLabel("1 px/颗 · 更精细")
        self.pixel_min_label.setProperty("role", "muted")
        self.pixel_max_label = QLabel("64 px/颗 · 更简洁")
        self.pixel_max_label.setProperty("role", "muted")
        slider_labels.addWidget(self.pixel_min_label)
        slider_labels.addStretch()
        slider_labels.addWidget(self.pixel_max_label)
        layout.addLayout(slider_labels)

        pixel_hint = QLabel("按原图像素分块采样，图纸宽高不再人为指定。")
        pixel_hint.setProperty("role", "muted")
        pixel_hint.setWordWrap(True)
        layout.addWidget(pixel_hint)

        bead_size_row = QHBoxLayout()
        bead_size_row.addWidget(self._field_label("拼豆直径"))
        bead_size_row.addStretch()
        self.bead_diameter_spin = QDoubleSpinBox()
        self.bead_diameter_spin.setRange(1.0, 20.0)
        self.bead_diameter_spin.setDecimals(1)
        self.bead_diameter_spin.setSingleStep(0.1)
        self.bead_diameter_spin.setValue(5.0)
        self.bead_diameter_spin.setSuffix(" mm")
        self.bead_diameter_spin.setFixedWidth(94)
        bead_size_row.addWidget(self.bead_diameter_spin)
        layout.addLayout(bead_size_row)
        self.physical_size_summary = QLabel("生成图纸后显示底板与主体的实际宽高")
        self.physical_size_summary.setProperty("role", "muted")
        self.physical_size_summary.setWordWrap(True)
        layout.addWidget(self.physical_size_summary)

        color_header = QHBoxLayout()
        color_header.addWidget(self._field_label("颜色数量"))
        color_header.addStretch()
        self.adaptive_colors_check = QCheckBox("自适应")
        self.adaptive_colors_check.setChecked(True)
        color_header.addWidget(self.adaptive_colors_check)
        layout.addLayout(color_header)

        self.color_summary = QLabel("根据照片复杂度自动选择")
        self.color_summary.setProperty("role", "muted")
        layout.addWidget(self.color_summary)
        color_row = QHBoxLayout()
        self.colors_slider = QSlider(Qt.Orientation.Horizontal)
        self.colors_slider.setRange(2, len(DEFAULT_PALETTE))
        self.colors_slider.setValue(16)
        self.colors_slider.setEnabled(False)
        color_row.addWidget(self.colors_slider, 1)
        self.colors_spin = self._spinbox(2, len(DEFAULT_PALETTE), 16)
        self.colors_spin.setSuffix(" 色")
        self.colors_spin.setFixedWidth(88)
        self.colors_spin.setEnabled(False)
        color_row.addWidget(self.colors_spin)
        layout.addLayout(color_row)

        detail_row = QHBoxLayout()
        self.detail_check = QCheckBox("边缘增强")
        self.detail_check.setChecked(False)
        detail_row.addWidget(self.detail_check)
        detail_row.addStretch()
        self.dither_check = QCheckBox("渐变抖动")
        self.dither_check.setToolTip("渐变更自然，但会产生更多散点颜色")
        detail_row.addWidget(self.dither_check)
        detail_row.addStretch()
        self.cuda_check = QCheckBox("GPU 加速")
        self.cuda_check.setChecked(cuda_available())
        self.cuda_check.setEnabled(cuda_available())
        self.cuda_check.setToolTip(
            "使用 CUDA 加速颜色匹配"
            if cuda_available()
            else "未检测到 CUDA 运行库；安装 beadloom[gpu] 后可用"
        )
        detail_row.addWidget(self.cuda_check)
        layout.addLayout(detail_row)

        layout.addWidget(self._field_label("照片处理"))
        processing_row = QHBoxLayout()
        self.background_check = QCheckBox("主体分离")
        removal_available = background_removal_available()
        self.background_check.setEnabled(removal_available)
        self.background_check.setToolTip(
            "用本地人像分割模型去除背景，减少头发和肩部的背景粘连"
            if removal_available
            else "安装 beadloom[background] 后可使用本地主体分离"
        )
        processing_row.addWidget(self.background_check)
        processing_row.addStretch()
        self.cartoon_check = QCheckBox("卡通化")
        cartoon_available = cartoonization_available()
        self.cartoon_check.setEnabled(cartoon_available)
        self.cartoon_check.setToolTip(
            "使用本地 AnimeGANv2 人像模型卡通化，CUDA 可用时自动走 GPU"
            if cartoon_available
            else "未找到 AnimeGANv2 本地运行时，请查看 README 的卡通化安装说明"
        )
        processing_row.addWidget(self.cartoon_check)
        layout.addLayout(processing_row)
        processing_hint = QLabel("主体分离修复背景粘连；卡通结果会缓存，不影响滑条实时调节。")
        processing_hint.setProperty("role", "muted")
        processing_hint.setWordWrap(True)
        layout.addWidget(processing_hint)

        subject_model_row = QHBoxLayout()
        subject_model_row.addWidget(self._field_label("分离模型"))
        subject_model_row.addStretch()
        self.subject_model_combo = QComboBox()
        self.subject_model_combo.addItem("插画 / 动漫", ILLUSTRATION_MODEL)
        self.subject_model_combo.addItem("真人照片", PHOTO_MODEL)
        self.subject_model_combo.setEnabled(removal_available)
        self.subject_model_combo.setToolTip(
            "像素画、动漫和卡通人物使用插画模型；真实人物照片使用真人模型"
        )
        self.subject_model_combo.setFixedWidth(126)
        subject_model_row.addWidget(self.subject_model_combo)
        layout.addLayout(subject_model_row)

        subject_threshold_header = QHBoxLayout()
        subject_threshold_header.addWidget(self._field_label("主体保留阈值"))
        subject_threshold_header.addStretch()
        self.subject_threshold_spin = self._spinbox(0, 254, 24)
        self.subject_threshold_spin.setFixedWidth(82)
        self.subject_threshold_spin.setEnabled(removal_available)
        subject_threshold_header.addWidget(self.subject_threshold_spin)
        layout.addLayout(subject_threshold_header)
        self.subject_threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.subject_threshold_slider.setRange(0, 254)
        self.subject_threshold_slider.setValue(24)
        self.subject_threshold_slider.setEnabled(removal_available)
        self.subject_threshold_slider.setToolTip("数值越低，越能保留白衣、浅色皮肤和柔软边缘")
        layout.addWidget(self.subject_threshold_slider)
        subject_threshold_hint = QLabel("越低保留越多；调整时复用蒙版，不会重新运行模型。")
        subject_threshold_hint.setProperty("role", "muted")
        layout.addWidget(subject_threshold_hint)

        alpha_row = QHBoxLayout()
        alpha_row.addWidget(self._field_label("拼豆透明阈值"))
        alpha_row.addStretch()
        self.alpha_spin = self._spinbox(0, 255, 64)
        self.alpha_spin.setFixedWidth(82)
        alpha_row.addWidget(self.alpha_spin)
        layout.addLayout(alpha_row)

        note = QFrame()
        note.setObjectName("settingsNote")
        note_layout = QVBoxLayout(note)
        note_layout.setContentsMargins(11, 9, 11, 9)
        note_layout.setSpacing(2)
        self.palette_label = QLabel("通用基础色板 · 36 色")
        self.palette_label.setObjectName("settingsNoteTitle")
        palette_hint = QLabel("需要精确货号时，可导入品牌 CSV 色卡。")
        palette_hint.setProperty("role", "muted")
        palette_hint.setWordWrap(True)
        note_layout.addWidget(self.palette_label)
        note_layout.addWidget(palette_hint)
        layout.addWidget(note)
        palette_button = QPushButton("导入品牌色板…")
        palette_button.setProperty("role", "quiet")
        palette_button.clicked.connect(self.choose_palette)
        layout.addWidget(palette_button)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)
        self.generate_button = QPushButton("生成拼豆图纸")
        self.generate_button.setProperty("role", "primary")
        self.generate_button.clicked.connect(self.generate_pattern)
        layout.addWidget(self.generate_button)

        self.pixel_size_spin.valueChanged.connect(self._pixel_size_spin_changed)
        self.size_slider.valueChanged.connect(self._size_slider_changed)
        self.bead_diameter_spin.valueChanged.connect(self._bead_diameter_changed)
        self.adaptive_colors_check.toggled.connect(self._adaptive_colors_changed)
        self.colors_spin.valueChanged.connect(self._colors_spin_changed)
        self.colors_slider.valueChanged.connect(self._colors_slider_changed)
        self.detail_check.toggled.connect(self._settings_changed)
        self.dither_check.toggled.connect(self._dither_changed)
        self.cuda_check.toggled.connect(self._settings_changed)
        self.background_check.toggled.connect(self._background_changed)
        self.cartoon_check.toggled.connect(self._cartoon_changed)
        self.subject_model_combo.currentIndexChanged.connect(self._subject_model_changed)
        self.subject_threshold_spin.valueChanged.connect(self._subject_threshold_spin_changed)
        self.subject_threshold_slider.valueChanged.connect(self._subject_threshold_slider_changed)
        self.alpha_spin.valueChanged.connect(self._settings_changed)
        return card

    def _build_usage_card(self) -> QWidget:
        card, layout = self._card("颜色用量", "PALETTE")
        self.usage_summary = QLabel("生成图纸后显示颜色清单")
        self.usage_summary.setProperty("role", "muted")
        layout.addWidget(self.usage_summary)
        self.usage_list = QListWidget()
        self.usage_list.setMaximumHeight(170)
        self.usage_list.hide()
        layout.addWidget(self.usage_list)
        return card

    def _build_export_card(self) -> QWidget:
        card, layout = self._card("导出", "OUTPUT")
        self.output_dir_label = QLabel("默认保存到照片所在目录")
        self.output_dir_label.setProperty("role", "muted")
        self.output_dir_label.setWordWrap(True)
        layout.addWidget(self.output_dir_label)
        choose_button = QPushButton("选择输出目录…")
        choose_button.clicked.connect(self.choose_output_directory)
        layout.addWidget(choose_button)
        layout.addWidget(self._field_label("文件名"))
        self.output_name_input = QLineEdit("beadloom-pattern")
        layout.addWidget(self.output_name_input)
        save_button = QPushButton("保存预览、图纸与清单")
        save_button.clicked.connect(self.export_pattern)
        layout.addWidget(save_button)
        return card

    def _build_canvas_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("canvasCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)
        toolbar = QHBoxLayout()
        title = QLabel("拼豆工作台")
        title.setProperty("role", "sectionTitle")
        toolbar.addWidget(title)
        toolbar.addStretch()
        toolbar.addWidget(
            self._tool_button("−", lambda: self.current_canvas().zoom(1 / 1.2), "缩小")
        )
        toolbar.addWidget(self._tool_button("+", lambda: self.current_canvas().zoom(1.2), "放大"))
        toolbar.addWidget(self._tool_button("适合", self._fit_canvas, "适合窗口"))
        toolbar.addWidget(self._tool_button("100%", self._actual_canvas, "原始大小"))
        layout.addLayout(toolbar)

        self.tabs = QTabWidget()
        self.source_canvas = ImageCanvas("选择或拖入照片，开始编织第一张图纸")
        self.preview_canvas = ImageCanvas("生成后在这里查看无网格像素效果")
        self.pattern_canvas = ImageCanvas("生成后在这里查看带编号的制作图纸")
        self.tabs.addTab(self.source_canvas, "原始照片")
        self.tabs.addTab(self.preview_canvas, "像素预览")
        self.tabs.addTab(self.pattern_canvas, "编号图纸")
        self.tabs.setTabEnabled(1, False)
        self.tabs.setTabEnabled(2, False)
        layout.addWidget(self.tabs, 1)

        status_row = QHBoxLayout()
        self.status_label = QLabel("请选择照片开始")
        self.status_label.setProperty("role", "muted")
        status_row.addWidget(self.status_label, 1)
        self.status_badge = QLabel("等待照片")
        self.status_badge.setObjectName("statusBadge")
        self.status_badge.setProperty("status", "idle")
        status_row.addWidget(self.status_badge)
        layout.addLayout(status_row)
        return card

    def _field_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setProperty("role", "eyebrow")
        return label

    def _spinbox(self, minimum: int, maximum: int, value: int) -> QSpinBox:
        spinbox = QSpinBox()
        spinbox.setRange(minimum, maximum)
        spinbox.setValue(value)
        return spinbox

    def _tool_button(self, text: str, callback: Callable[[], object], tooltip: str) -> QToolButton:
        button = QToolButton()
        button.setText(text)
        button.setToolTip(tooltip)
        button.clicked.connect(callback)
        return button

    def _install_shortcuts(self) -> None:
        QShortcut(QKeySequence.StandardKey.Open, self, self.choose_image)
        QShortcut(QKeySequence.StandardKey.Save, self, self.export_pattern)
        QShortcut(QKeySequence.StandardKey.ZoomIn, self, lambda: self.current_canvas().zoom(1.2))
        QShortcut(
            QKeySequence.StandardKey.ZoomOut,
            self,
            lambda: self.current_canvas().zoom(1 / 1.2),
        )
        QShortcut(QKeySequence("Ctrl+0"), self, self._fit_canvas)
        QShortcut(QKeySequence("Ctrl+1"), self, self._actual_canvas)
        QShortcut(QKeySequence("Ctrl+Return"), self, self.generate_pattern)

    def current_canvas(self) -> ImageCanvas:
        return cast(ImageCanvas, self.tabs.currentWidget())

    def _fit_canvas(self) -> None:
        self.current_canvas().fit_to_view()

    def _actual_canvas(self) -> None:
        self.current_canvas().actual_size()

    def _pixel_size_spin_changed(self, value: int) -> None:
        if self.size_slider.value() != value:
            self.size_slider.setValue(value)
            return
        self._settings_changed()

    def _size_slider_changed(self, value: int) -> None:
        if self.pixel_size_spin.value() != value:
            self.pixel_size_spin.setValue(value)
            return
        self._settings_changed()

    def _colors_spin_changed(self, value: int) -> None:
        if self.colors_slider.value() != value:
            self.colors_slider.setValue(value)
            return
        self._settings_changed()

    def _colors_slider_changed(self, value: int) -> None:
        if self.colors_spin.value() != value:
            self.colors_spin.setValue(value)
            return
        self._settings_changed()

    def _adaptive_colors_changed(self, checked: bool) -> None:
        self.colors_slider.setEnabled(not checked)
        self.colors_spin.setEnabled(not checked)
        self.color_summary.setText(
            "根据照片复杂度自动选择" if checked else f"固定使用最多 {self.colors_spin.value()} 色"
        )
        self._settings_changed()

    def _bead_diameter_changed(self, _value: float) -> None:
        self._update_physical_size_summary(self.pattern)

    def _dither_changed(self, checked: bool) -> None:
        self.cuda_check.setEnabled(cuda_available() and not checked)
        self.cuda_check.setToolTip(
            "渐变抖动采用顺序误差扩散，启用时颜色匹配自动使用 CPU"
            if checked
            else "使用 CUDA 加速颜色匹配"
        )
        self._settings_changed()

    def _subject_threshold_spin_changed(self, value: int) -> None:
        if self.subject_threshold_slider.value() != value:
            self.subject_threshold_slider.setValue(value)
            return
        self._subject_threshold_changed()

    def _subject_threshold_slider_changed(self, value: int) -> None:
        if self.subject_threshold_spin.value() != value:
            self.subject_threshold_spin.setValue(value)
            return
        self._subject_threshold_changed()

    def _subject_threshold_changed(self) -> None:
        if self.segmented_image is None or not self.background_check.isChecked() or self.closing:
            return
        self.cartoon_generation += 1
        self.cartoon_image = None
        self.cartoon_source = None
        self.job_generation += 1
        self.regenerate_timer.stop()
        self.pattern = None
        self.tabs.setTabEnabled(1, False)
        self.tabs.setTabEnabled(2, False)
        self.cutout_image = refine_portrait_mask(
            self.segmented_image,
            self.subject_threshold_spin.value(),
        )
        self.image = self.cutout_image
        self.source_canvas.set_image(self.image)
        if self.cartoon_check.isChecked():
            self._start_cartoonization()
        else:
            self._set_status("主体保留阈值已调整，正在更新图纸…", ready=False)
            self._settings_changed()

    def _subject_model_changed(self, _index: int) -> None:
        self.background_generation += 1
        self.segmented_image = None
        self.cutout_image = None
        if self.original_image is not None and self.background_check.isChecked():
            self._background_changed(True)

    def _background_changed(self, checked: bool) -> None:
        if self.original_image is None:
            return
        self.background_generation += 1
        self.cartoon_generation += 1
        self.cartoon_image = None
        self.cartoon_source = None
        self.job_generation += 1
        self.regenerate_timer.stop()
        self.pattern = None
        self.tabs.setTabEnabled(1, False)
        self.tabs.setTabEnabled(2, False)

        if not checked:
            self.image = self.original_image
            self.source_canvas.set_image(self.image)
            self.background_check.setText("主体分离")
            if self.cartoon_check.isChecked():
                self._start_cartoonization()
            else:
                self._set_status("已恢复完整背景，正在更新图纸…", ready=False)
                self._settings_changed()
            return
        if self.segmented_image is not None:
            self.cutout_image = refine_portrait_mask(
                self.segmented_image,
                self.subject_threshold_spin.value(),
            )
            self.image = self.cutout_image
            self.source_canvas.set_image(self.image)
            if self.cartoon_check.isChecked():
                self._start_cartoonization()
            else:
                self._set_status("已应用主体分离，正在更新图纸…", ready=False)
                self._settings_changed()
            return
        self._start_background_removal()

    def _start_background_removal(self) -> None:
        if self.original_image is None:
            return
        self.regenerate_timer.stop()
        self.background_generation += 1
        job_id = self.background_generation
        model = cast(str, self.subject_model_combo.currentData())
        model_name = self.subject_model_combo.currentText()
        self.background_check.setText("正在分离主体…")
        self._set_status(f"{model_name}模型正在本地清理背景边缘…", ready=False)
        future = self.background_executor.submit(
            segment_portrait,
            self.original_image.copy(),
            model,
        )
        future.add_done_callback(lambda completed: self._emit_background(job_id, completed))

    def _emit_background(self, job_id: int, future: Future[Image.Image]) -> None:
        try:
            image = future.result()
        except Exception as error:
            self.background_failed.emit((job_id, str(error)))
        else:
            self.background_completed.emit((job_id, image))

    def _background_completed(self, payload: object) -> None:
        job_id, image = cast(BackgroundPayload, payload)
        if (
            job_id != self.background_generation
            or not self.background_check.isChecked()
            or self.closing
        ):
            return
        self.segmented_image = image
        self.cutout_image = refine_portrait_mask(
            image,
            self.subject_threshold_spin.value(),
        )
        self.image = self.cutout_image
        self.source_canvas.set_image(self.image)
        self.background_check.setText("主体分离")
        if self.cartoon_check.isChecked():
            self._start_cartoonization()
        else:
            self._set_status("主体分离完成，正在更新无背景图纸…", ready=False)
            self._settings_changed()

    def _background_failed(self, payload: object) -> None:
        job_id, message = cast(tuple[int, str], payload)
        if job_id != self.background_generation or self.closing:
            return
        self.background_check.blockSignals(True)
        self.background_check.setChecked(False)
        self.background_check.blockSignals(False)
        self.background_check.setText("主体分离")
        self.segmented_image = None
        self.cutout_image = None
        self.image = self.original_image
        self._show_error("主体分离失败", message)
        if self.cartoon_check.isChecked():
            self._start_cartoonization()
        else:
            self._set_status("已保留原始背景", ready=False)
            self._settings_changed()

    def _cartoon_changed(self, checked: bool) -> None:
        if self.original_image is None:
            return
        self.cartoon_generation += 1
        self.job_generation += 1
        self.regenerate_timer.stop()
        self.pattern = None
        self.tabs.setTabEnabled(1, False)
        self.tabs.setTabEnabled(2, False)
        self.cartoon_check.setText("卡通化")

        source = self._cartoon_source_image()
        if source is None:
            if checked:
                self._start_background_removal()
            return
        if not checked:
            self.image = source
            self.source_canvas.set_image(source)
            self._set_status("已恢复照片质感，正在更新图纸…", ready=False)
            self._settings_changed()
            return
        if self.cartoon_image is not None and self.cartoon_source is source:
            self.image = self.cartoon_image
            self.source_canvas.set_image(self.image)
            self._set_status("已应用缓存的卡通效果，正在更新图纸…", ready=False)
            self._settings_changed()
            return
        self._start_cartoonization()

    def _cartoon_source_image(self) -> Image.Image | None:
        if self.background_check.isChecked():
            return self.cutout_image
        return self.original_image

    def _start_cartoonization(self) -> None:
        source = self._cartoon_source_image()
        if source is None:
            return
        self.regenerate_timer.stop()
        self.cartoon_generation += 1
        job_id = self.cartoon_generation
        self.cartoon_check.setText("正在卡通化…")
        self._set_status("AnimeGANv2 正在本地 GPU 推理，完成后会自动生成图纸…", ready=False)
        future = self.cartoon_executor.submit(cartoonize_portrait, source.copy())
        future.add_done_callback(lambda completed: self._emit_cartoon(job_id, source, completed))

    def _emit_cartoon(
        self,
        job_id: int,
        source: Image.Image,
        future: Future[Image.Image],
    ) -> None:
        try:
            image = future.result()
        except Exception as error:
            self.cartoon_failed.emit((job_id, str(error)))
        else:
            self.cartoon_completed.emit((job_id, source, image))

    def _cartoon_completed(self, payload: object) -> None:
        job_id, source, image = cast(CartoonPayload, payload)
        if (
            job_id != self.cartoon_generation
            or not self.cartoon_check.isChecked()
            or source is not self._cartoon_source_image()
            or self.closing
        ):
            return
        self.cartoon_source = source
        self.cartoon_image = image
        self.image = image
        self.source_canvas.set_image(image)
        self.cartoon_check.setText("卡通化")
        self._set_status("卡通化完成，正在生成拼豆图纸…", ready=False)
        self._settings_changed()

    def _cartoon_failed(self, payload: object) -> None:
        job_id, message = cast(tuple[int, str], payload)
        if job_id != self.cartoon_generation or self.closing:
            return
        self.cartoon_check.blockSignals(True)
        self.cartoon_check.setChecked(False)
        self.cartoon_check.blockSignals(False)
        self.cartoon_check.setText("卡通化")
        self.image = self._cartoon_source_image()
        if self.image is not None:
            self.source_canvas.set_image(self.image)
        self._show_error("卡通化失败", message)
        self._set_status("已保留未卡通化的照片", ready=False)
        self._settings_changed()

    def _target_dimensions(self) -> tuple[int, int]:
        pixel_size = self.pixel_size_spin.value()
        if self.image is None:
            return 0, 0
        width = (self.image.width + pixel_size - 1) // pixel_size
        height = (self.image.height + pixel_size - 1) // pixel_size
        return width, height

    def _update_size_summary(self, pattern: Pattern | None = None) -> None:
        pixel_size = self.pixel_size_spin.value()
        width, height = self._target_dimensions()
        if not width or not height:
            self.size_summary.setText(f"1 颗 = {pixel_size} × {pixel_size} px")
            return

        capacity = width * height
        if pattern is None:
            result = f"画布 {width} × {height} · 上限 {capacity:,} 颗"
        else:
            capacity = pattern.width * pattern.height
            coverage = pattern.bead_count / capacity
            result = (
                f"画布 {pattern.width} × {pattern.height} · {capacity:,} 格\n"
                f"实际 {pattern.bead_count:,} 颗 · 占 {coverage:.1%}"
            )
        self.size_summary.setText(f"1 颗 = {pixel_size} × {pixel_size} px\n{result}")

    @staticmethod
    def _format_physical_size(millimetres: float) -> str:
        return f"{millimetres / 10:.1f} cm"

    def _update_physical_size_summary(self, pattern: Pattern | None = None) -> None:
        diameter = self.bead_diameter_spin.value()
        if pattern is None:
            width, height = self._target_dimensions()
            if not width or not height:
                self.physical_size_summary.setText("生成图纸后显示底板与主体的实际宽高")
                return
            board_width = width * diameter
            board_height = height * diameter
            self.physical_size_summary.setText(
                f"预计底板 {self._format_physical_size(board_width)} × "
                f"{self._format_physical_size(board_height)}"
            )
            return
        dimensions = calculate_physical_dimensions(pattern, diameter)
        self.physical_size_summary.setText(
            f"底板 {self._format_physical_size(dimensions.board_width_mm)} × "
            f"{self._format_physical_size(dimensions.board_height_mm)}\n"
            f"主体 {self._format_physical_size(dimensions.subject_width_mm)} × "
            f"{self._format_physical_size(dimensions.subject_height_mm)}"
        )

    def _settings_changed(self, _value: object = None) -> None:
        self._update_size_summary()
        self._update_physical_size_summary()
        if not self.adaptive_colors_check.isChecked():
            self.color_summary.setText(f"固定使用最多 {self.colors_spin.value()} 色")
        if (
            self.image is not None
            and not self.closing
            and not (self.background_check.isChecked() and self.cutout_image is None)
            and not (self.cartoon_check.isChecked() and self.cartoon_image is None)
        ):
            self.regenerate_timer.start()

    def choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择照片", "", IMAGE_FILTER)
        if path:
            self.load_image(Path(path))

    def load_image(self, path: Path) -> None:
        try:
            with Image.open(path) as source:
                transposed = ImageOps.exif_transpose(source)
                mode = "RGBA" if "A" in transposed.getbands() else "RGB"
                image = transposed.convert(mode)
        except (OSError, ValueError) as error:
            self._show_error("无法打开照片", str(error))
            return

        self.job_generation += 1
        self.background_generation += 1
        self.cartoon_generation += 1
        self.original_image = image
        self.segmented_image = None
        self.cutout_image = None
        self.cartoon_image = None
        self.cartoon_source = None
        self.image = image
        self._configure_pixel_controls(image)
        self.pattern = None
        self.source_path = path
        self.output_dir = path.parent
        self.source_path_label.setText(str(path))
        self.output_dir_label.setText(str(path.parent))
        self.output_name_input.setText(f"{path.stem}-beadloom")
        self.source_canvas.set_image(image)
        self.tabs.setCurrentIndex(0)
        self.tabs.setTabEnabled(1, False)
        self.tabs.setTabEnabled(2, False)
        self.usage_list.clear()
        self.usage_list.hide()
        self.usage_summary.setText("正在准备第一版图纸…")
        self._set_status(f"{path.name} · {image.width} × {image.height}", ready=True)
        if self.background_check.isChecked():
            self._start_background_removal()
        elif self.cartoon_check.isChecked():
            self._start_cartoonization()
        else:
            self._settings_changed()

    def _configure_pixel_controls(self, image: Image.Image) -> None:
        longest_side = max(image.width, image.height)
        minimum = 1
        maximum = longest_side
        initial = max(minimum, min(maximum, round(longest_side / 64)))
        self.pixel_size_spin.setRange(minimum, maximum)
        self.size_slider.setRange(minimum, maximum)
        self.size_slider.setPageStep(max(1, (maximum - minimum) // 12))
        self.size_slider.setTickInterval(max(1, (maximum - minimum) // 12))
        self.pixel_min_label.setText(f"{minimum} px/颗 · 更精细")
        self.pixel_max_label.setText(f"{maximum} px/颗 · 更简洁")
        self.size_slider.setValue(initial)

    def choose_palette(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "导入品牌色板", "", "CSV 色板 (*.csv)")
        if not path:
            return
        try:
            palette = load_palette(Path(path))
        except (OSError, ValueError) as error:
            self._show_error("无法导入色板", str(error))
            return
        self.bead_palette = palette
        self.colors_spin.setMaximum(len(palette))
        self.colors_slider.setMaximum(len(palette))
        self.colors_spin.setValue(min(self.colors_spin.value(), len(palette)))
        self.palette_label.setText(f"{Path(path).stem} · {len(palette)} 色")
        self._set_status("品牌色板已导入，正在更新图纸…", ready=False)
        self._settings_changed()

    def choose_output_directory(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择输出目录", str(self.output_dir))
        if path:
            self.output_dir = Path(path)
            self.output_dir_label.setText(path)

    def _conversion_options(self) -> ConversionOptions:
        return ConversionOptions(
            pixel_size=self.pixel_size_spin.value(),
            max_colors=self.colors_spin.value(),
            adaptive_colors=self.adaptive_colors_check.isChecked(),
            dither=self.dither_check.isChecked(),
            alpha_threshold=self.alpha_spin.value(),
            preserve_detail=self.detail_check.isChecked(),
            backend="cuda" if self.cuda_check.isChecked() else "cpu",
        )

    def generate_pattern(self) -> None:
        if self.image is None:
            self._show_error("缺少照片", "请先选择或拖入一张照片。")
            return
        if self.generation_running:
            self.job_generation += 1
            self.generation_pending = True
            self.generate_button.setText("等待更新预览…")
            return
        self.job_generation += 1
        job_id = self.job_generation
        self.generation_running = True
        self.generation_pending = False
        self.generate_button.setEnabled(False)
        self.generate_button.setText("正在更新预览…")
        self.progress_bar.show()
        self._set_status("正在缩放照片并匹配拼豆颜色…", ready=False)
        future = self.executor.submit(
            _convert_and_render,
            job_id,
            self.image.copy(),
            self._conversion_options(),
            self.bead_palette,
        )
        future.add_done_callback(lambda completed: self._emit_conversion(job_id, completed))

    def _emit_conversion(self, job_id: int, future: Future[ConversionPayload]) -> None:
        try:
            payload = future.result()
        except Exception as error:
            self.conversion_failed.emit((job_id, str(error)))
        else:
            self.conversion_completed.emit(payload)

    def _conversion_completed(self, payload: object) -> None:
        job_id, pattern, preview = cast(ConversionPayload, payload)
        if job_id != self.job_generation:
            self.generation_running = False
            if self.generation_pending and not self.closing:
                self.generation_pending = False
                QTimer.singleShot(0, self.generate_pattern)
            return
        self.pattern = pattern
        self.preview_canvas.set_image(preview, pixelated=True)
        self.tabs.setTabEnabled(1, True)
        self.tabs.setTabEnabled(2, False)
        self.tabs.setCurrentIndex(1)
        diagram_cell = _diagram_cell_size(pattern)
        numbered_available = can_render_numbered(pattern, diagram_cell)
        if numbered_available:
            diagram_future = self.diagram_executor.submit(_render_diagram, job_id, pattern)
            diagram_future.add_done_callback(self._emit_diagram)
            self.tabs.setTabToolTip(2, "")
        else:
            canvas_width, canvas_height = numbered_canvas_size(pattern, diagram_cell)
            self.tabs.setTabToolTip(
                2,
                f"编号画布需要 {canvas_width:,} × {canvas_height:,} px，"
                "超过安全显存/内存预算；调大每颗对应的像素数后可查看。",
            )
        self._update_size_summary(pattern)
        self._update_physical_size_summary(pattern)
        self._populate_usage(pattern)
        self._finish_generation()
        color_mode = "自适应" if self.adaptive_colors_check.isChecked() else "手动"
        output_mode = "" if numbered_available else " · 编号图纸过大，已跳过"
        subject_mode = " · 主体分离" if self.background_check.isChecked() else ""
        cartoon_mode = " · AnimeGANv2 卡通化" if self.cartoon_check.isChecked() else ""
        self._set_status(
            f"{pattern.width} × {pattern.height} · {pattern.bead_count} 颗 · "
            f"{len(pattern.usage)} 种颜色（{color_mode}） · "
            f"{'CUDA' if pattern.backend == 'cuda' else 'CPU'}"
            f"{subject_mode}{cartoon_mode}{output_mode}",
            ready=True,
        )

    def _emit_diagram(self, future: Future[DiagramPayload]) -> None:
        try:
            payload = future.result()
        except Exception:
            return
        self.diagram_completed.emit(payload)

    def _diagram_completed(self, payload: object) -> None:
        job_id, diagram = cast(DiagramPayload, payload)
        if job_id != self.job_generation or self.closing:
            return
        self.pattern_canvas.set_image(diagram, pixelated=True)
        self.tabs.setTabEnabled(2, True)

    def _conversion_failed(self, payload: object) -> None:
        job_id, message = cast(tuple[int, str], payload)
        if job_id != self.job_generation:
            self.generation_running = False
            if self.generation_pending and not self.closing:
                self.generation_pending = False
                QTimer.singleShot(0, self.generate_pattern)
            return
        self._finish_generation()
        self._show_error("图纸生成失败", message)
        self._set_status("生成失败，原照片未发生变化", ready=False)

    def _finish_generation(self) -> None:
        self.generation_running = False
        self.generation_pending = False
        self.progress_bar.hide()
        self.generate_button.setEnabled(True)
        self.generate_button.setText("立即更新预览")

    def _populate_usage(self, pattern: Pattern) -> None:
        self.usage_list.clear()
        for color, count in sorted(
            pattern.usage.items(), key=lambda item: (-item[1], item[0].code)
        ):
            swatch = QPixmap(16, 16)
            swatch.fill(QColor(*color.rgb))
            item = QListWidgetItem(QIcon(swatch), f"{color.code}  {color.name}    × {count}")
            item.setToolTip(color.hex)
            self.usage_list.addItem(item)
        self.usage_summary.setText(
            f"共 {pattern.bead_count} 颗拼豆，使用 {len(pattern.usage)} 种颜色"
        )
        self.usage_list.show()

    def export_pattern(self) -> None:
        if self.pattern is None:
            self._show_error("还没有图纸", "请先选择照片并生成拼豆图纸。")
            return
        stem = Path(self.output_name_input.text().strip()).stem
        if not stem:
            self._show_error("缺少文件名", "请输入导出文件名。")
            return
        try:
            files = save_pattern(
                self.pattern,
                self.output_dir,
                stem,
                bead_diameter_mm=self.bead_diameter_spin.value(),
            )
        except (OSError, ValueError) as error:
            self._show_error("无法导出图纸", str(error))
            return
        file_count = 4 if files.pattern is not None else 3
        suffix = "" if files.pattern is not None else "（超大编号图纸已跳过）"
        history_suffix = self._save_export_history(stem, files)
        self._set_status(
            f"已导出 {file_count} 个文件到 {files.preview.parent}{suffix}{history_suffix}",
            ready=True,
        )

    def _save_export_history(self, stem: str, files: OutputFiles) -> str:
        if self.history_repository is None or self.pattern is None or self.original_image is None:
            return "（历史数据库不可用）" if self.history_repository is None else ""
        options = self._conversion_options()
        dimensions = calculate_physical_dimensions(
            self.pattern,
            self.bead_diameter_spin.value(),
        )
        source_path = "" if self.source_path is None else str(self.source_path.resolve())
        draft = HistoryDraft(
            source_path=source_path,
            output_dir=str(self.output_dir.resolve()),
            output_stem=stem,
            source_width=self.original_image.width,
            source_height=self.original_image.height,
            pixel_size=options.pixel_size or 1,
            grid_width=self.pattern.width,
            grid_height=self.pattern.height,
            occupied_width=dimensions.occupied_width,
            occupied_height=dimensions.occupied_height,
            bead_diameter_mm=dimensions.bead_diameter_mm,
            board_width_mm=dimensions.board_width_mm,
            board_height_mm=dimensions.board_height_mm,
            subject_width_mm=dimensions.subject_width_mm,
            subject_height_mm=dimensions.subject_height_mm,
            bead_count=self.pattern.bead_count,
            color_count=len(self.pattern.usage),
            adaptive_colors=options.adaptive_colors,
            dither=options.dither,
            preserve_detail=options.preserve_detail,
            subject_separation=self.background_check.isChecked(),
            subject_model=cast(str, self.subject_model_combo.currentData()),
            cartoonized=self.cartoon_check.isChecked(),
            alpha_threshold=options.alpha_threshold,
            backend=self.pattern.backend,
            preview_path=str(files.preview.resolve()),
            pattern_path=(None if files.pattern is None else str(files.pattern.resolve())),
            csv_path=str(files.csv.resolve()),
            json_path=str(files.json.resolve()),
        )
        try:
            self.history_repository.add(draft)
        except (OSError, sqlite3.Error) as error:
            self.history_error = str(error)
            return "（历史保存失败）"
        return ""

    def show_history(self) -> None:
        if self.history_repository is None:
            self._show_error("历史数据库不可用", self.history_error or "未知错误")
            return
        try:
            entries = self.history_repository.recent()
        except (OSError, sqlite3.Error) as error:
            self._show_error("无法读取历史记录", str(error))
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("导出历史 · Beadloom")
        dialog.resize(720, 520)
        layout = QVBoxLayout(dialog)
        heading = QLabel("最近导出")
        heading.setProperty("role", "sectionTitle")
        layout.addWidget(heading)
        location = QLabel(f"SQLite 数据库：{self.history_repository.path}")
        location.setProperty("role", "muted")
        location.setWordWrap(True)
        layout.addWidget(location)
        history_list = QListWidget()
        for entry in entries:
            draft = entry.draft
            item = QListWidgetItem(
                f"{entry.created_at[:19].replace('T', ' ')}  ·  {draft.output_stem}\n"
                f"{draft.grid_width} × {draft.grid_height} 格  ·  "
                f"{draft.bead_count:,} 颗  ·  "
                f"{self._format_physical_size(draft.subject_width_mm)} × "
                f"{self._format_physical_size(draft.subject_height_mm)}"
            )
            item.setToolTip(
                f"原图：{draft.source_path}\n"
                f"导出：{draft.output_dir}\n"
                f"底板：{self._format_physical_size(draft.board_width_mm)} × "
                f"{self._format_physical_size(draft.board_height_mm)}"
            )
            history_list.addItem(item)
        if not entries:
            history_list.addItem("还没有导出记录")
        layout.addWidget(history_list, 1)
        actions = QHBoxLayout()
        open_location = QPushButton("打开数据库所在目录")
        history_directory = self.history_repository.path.parent
        open_location.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(history_directory)))
        )
        actions.addWidget(open_location)
        actions.addStretch()
        close_button = QPushButton("关闭")
        close_button.clicked.connect(dialog.accept)
        actions.addWidget(close_button)
        layout.addLayout(actions)
        dialog.exec()

    def _set_status(self, text: str, *, ready: bool) -> None:
        self.status_label.setText(text)
        self.status_badge.setText("图纸就绪" if ready and self.pattern is not None else "准备中")
        self.status_badge.setProperty("status", "ready" if ready else "idle")
        self.status_badge.style().unpolish(self.status_badge)
        self.status_badge.style().polish(self.status_badge)

    def _show_error(self, title: str, message: str) -> None:
        QMessageBox.critical(self, title, message)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if urls and urls[0].isLocalFile():
            self.load_image(Path(urls[0].toLocalFile()))
            event.acceptProposedAction()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.closing = True
        self.job_generation += 1
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.diagram_executor.shutdown(wait=False, cancel_futures=True)
        self.background_executor.shutdown(wait=False, cancel_futures=True)
        self.cartoon_executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)


def main() -> None:
    parser = argparse.ArgumentParser(description="照片转拼豆图纸桌面工作台")
    parser.add_argument("image", nargs="?", type=Path, help="启动时打开的照片")
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Beadloom")
    app.setApplicationDisplayName("Beadloom")
    app.setWindowIcon(create_app_icon())
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLE)
    window = BeadloomWindow(args.image)
    window.show()
    signal_timer = QTimer(window)
    signal_timer.setInterval(100)
    signal_timer.timeout.connect(lambda: None)
    signal_timer.start()

    def request_shutdown(_signal_number: int, _frame: object) -> None:
        window.close()
        app.quit()

    signal.signal(signal.SIGINT, request_shutdown)
    signal.signal(signal.SIGTERM, request_shutdown)
    raise SystemExit(app.exec())
