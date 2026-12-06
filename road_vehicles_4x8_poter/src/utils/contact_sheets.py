"""Contact sheet and rejection gallery builders for human review gates."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .config import (
    BACKGROUND_CLASSES,
    FOREGROUND_CLASSES,
    NUM_BACKGROUND_CLASSES,
    NUM_FOREGROUND_CLASSES,
    group_id_from_yp,
)


def _checkerboard(size: Tuple[int, int], tile: int = 8) -> Image.Image:
    w, h = size
    yy, xx = np.indices((h, w))
    board = (((xx // tile) + (yy // tile)) % 2).astype(np.uint8)
    rgb = np.where(board[:, :, None] == 0, 215, 175).astype(np.uint8)
    return Image.fromarray(np.repeat(rgb, 3, axis=2), mode="RGB")


def _load_tile(path: Optional[Path | str], tile_size: Tuple[int, int]) -> Image.Image:
    if path is None or not Path(path).is_file():
        img = Image.new("RGB", tile_size, (40, 40, 46))
        draw = ImageDraw.Draw(img)
        draw.text((8, tile_size[1] // 2 - 6), "MISSING", fill=(235, 90, 90))
        return img
    with Image.open(path) as im:
        if im.mode == "RGBA":
            bg = _checkerboard(im.size)
            bg.paste(im, (0, 0), im)
            im_rgb = bg
        else:
            im_rgb = im.convert("RGB")
        im_rgb.thumbnail(tile_size, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", tile_size, (26, 26, 30))
        ox = (tile_size[0] - im_rgb.width) // 2
        oy = (tile_size[1] - im_rgb.height) // 2
        canvas.paste(im_rgb, (ox, oy))
        return canvas


def build_grid_contact_sheet(
    items: Sequence[Tuple[Optional[Path | str], str]],
    output_path: Path,
    cols: int = 8,
    tile_size: Tuple[int, int] = (160, 160),
    header_height: int = 22,
    pad: int = 6,
    title: Optional[str] = None,
) -> Path:
    """Build a labeled grid contact sheet JPEG for visual inspection."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = max(len(items), 1)
    rows = (n + cols - 1) // cols
    title_h = 28 if title else 0
    cell_w = tile_size[0] + pad
    cell_h = tile_size[1] + header_height + pad
    sheet_w = cols * cell_w + pad
    sheet_h = title_h + rows * cell_h + pad

    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((pad, 6), title, fill=(240, 240, 245))

    for idx, (img_path, label) in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * cell_w
        y0 = title_h + pad + r * cell_h
        tile = _load_tile(img_path, tile_size)
        sheet.paste(tile, (x0, y0 + header_height))
        draw.text((x0 + 2, y0 + 3), label[:26], fill=(225, 225, 230))

    sheet.save(output_path, format="JPEG", quality=90)
    return output_path


def build_4x8_group_contact_sheet(
    group_to_image: Mapping[int, Optional[Path | str]],
    output_path: Path,
    tile_size: Tuple[int, int] = (192, 192),
    title: str = "Road-Vehicles 4x8 Contact Sheet (1 sample per group)",
) -> Path:
    """Build the canonical 4-row (FG) x 8-column (BG) contact sheet."""
    items: List[Tuple[Optional[Path | str], str]] = []
    for y in range(NUM_FOREGROUND_CLASSES):
        for place in range(NUM_BACKGROUND_CLASSES):
            gid = group_id_from_yp(y, place)
            label = f"g{gid:02d} {FOREGROUND_CLASSES[y][:4]}/{BACKGROUND_CLASSES[place][:9]}"
            items.append((group_to_image.get(gid), label))
    return build_grid_contact_sheet(
        items=items,
        output_path=output_path,
        cols=NUM_BACKGROUND_CLASSES,
        tile_size=tile_size,
        title=title,
    )
