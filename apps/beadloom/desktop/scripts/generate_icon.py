"""Generate Beadloom's application icon with Pillow."""

from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 512
INK = "#10233F"
BLUE = "#1769E0"
LIGHT = "#F4F8FD"
PALE_BLUE = "#A8CCF7"


def main() -> None:
    canvas = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((28, 28, 484, 484), radius=72, fill=INK)
    draw.rounded_rectangle((58, 58, 454, 454), radius=54, fill=BLUE)

    cell = 62
    gap = 12
    origin = 110
    pattern = (
        (0, 1, 1, 0),
        (1, 1, 0, 1),
        (1, 0, 1, 1),
        (0, 1, 1, 0),
    )
    for row, cells in enumerate(pattern):
        for column, enabled in enumerate(cells):
            if not enabled:
                continue
            left = origin + column * (cell + gap)
            top = origin + row * (cell + gap)
            color = LIGHT if (row + column) % 2 == 0 else INK
            draw.rounded_rectangle(
                (left, top, left + cell, top + cell),
                radius=14,
                fill=color,
            )
            draw.ellipse(
                (left + 22, top + 22, left + 40, top + 40),
                fill=BLUE if color == INK else PALE_BLUE,
            )

    output = Path(__file__).resolve().parents[1] / "src-tauri/icons/icon.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


if __name__ == "__main__":
    main()
