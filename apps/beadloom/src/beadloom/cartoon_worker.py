from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image


def _inference_size(width: int, height: int, maximum_side: int = 1024) -> tuple[int, int]:
    scale = min(1.0, maximum_side / max(width, height))
    return max(32, round(width * scale)), max(32, round(height * scale))


def cartoonize(input_path: Path, output_path: Path, repository: Path) -> None:
    import torch  # type: ignore[import-not-found]
    from torchvision.transforms.functional import (  # type: ignore[import-not-found]
        to_pil_image,
        to_tensor,
    )

    sys.path.insert(0, str(repository))
    from model import Generator  # type: ignore[import-not-found]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Generator().to(device)
    weights = repository / "weights/face_paint_512_v2.pt"
    state_dict = torch.load(weights, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    with Image.open(input_path) as source:
        source.load()
        original_size = source.size
        alpha = source.getchannel("A") if "A" in source.getbands() else None
        inference_size = _inference_size(*original_size)
        rgb = source.convert("RGB").resize(inference_size, Image.Resampling.LANCZOS)

    tensor = to_tensor(rgb).unsqueeze(0).mul(2).sub(1).to(device)
    with torch.inference_mode():
        result = model(tensor)[0].cpu().add(1).mul(0.5).clamp(0, 1)
    image = to_pil_image(result).resize(original_size, Image.Resampling.LANCZOS)
    if alpha is not None:
        image.putalpha(alpha)
    image.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repository", required=True, type=Path)
    args = parser.parse_args()
    cartoonize(args.input, args.output, args.repository)


if __name__ == "__main__":
    main()
