"""Grid composition, shared by profiling and execution (one implementation, so a correctness
fix in one context can't fail to apply to the other). Ported from
transfer_profiling_calibration/run_experiment.py's build_grid/label_grid, generalized to carry
ImageRecord instead of a script-local dataclass.

Every grid's cell-to-image identity is an explicit GridManifest built before any LLM call goes
out -- never an ordering assumption two independently-maintained lists happen to share.

Remainder policy is explicit: batch_into_grids drops any incomplete tail batch and returns the
dropped records alongside the manifests, rather than silently discarding them the way the
reference implementation's grid path did (num_grids = len(batch) // images_per_grid, with the
remainder never returned or logged anywhere)."""
from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

from tact.datasets.catalog import ImageRecord

CELL_SIZE = (96, 96)
BORDER_WIDTH = 5
BORDER_COLOR = "white"


@dataclass(frozen=True)
class GridCell:
    cell_index: int  # 1-indexed, row-major
    row: int  # 0-indexed
    col: int  # 0-indexed
    record: ImageRecord


@dataclass(frozen=True)
class GridManifest:
    grid_size: int
    cells: tuple[GridCell, ...]


def batch_into_grids(
    records: list[ImageRecord], grid_size: int
) -> tuple[list[GridManifest], list[ImageRecord]]:
    """Groups `records` into grid_size**2-sized batches, in input order. Returns
    (manifests, dropped_records); the incomplete tail batch, if any, is always returned rather
    than lost."""
    n = grid_size * grid_size
    manifests: list[GridManifest] = []
    for start in range(0, len(records) - n + 1, n):
        batch = records[start:start + n]
        cells = tuple(
            GridCell(cell_index=i + 1, row=i // grid_size, col=i % grid_size, record=r)
            for i, r in enumerate(batch)
        )
        manifests.append(GridManifest(grid_size=grid_size, cells=cells))
    n_complete = len(manifests) * n
    dropped = records[n_complete:]
    return manifests, dropped


def build_grid(manifest: GridManifest, cell_size: tuple[int, int] = CELL_SIZE) -> Image.Image:
    """Plain composite: paste each cell's native-resolution image at its manifest position.
    Explicit, stable tile->image identity -- driven entirely by the manifest, never by
    directory-listing order. Only meaningful for grid_size > 1; the grid_size=1 case is the raw
    native image with no compositing (see profiling/execution engines)."""
    g = manifest.grid_size
    cw, ch = cell_size
    canvas_w = g * cw + (g + 1) * BORDER_WIDTH
    canvas_h = g * ch + (g + 1) * BORDER_WIDTH
    canvas = Image.new("RGB", (canvas_w, canvas_h), BORDER_COLOR)
    for cell in manifest.cells:
        img = Image.open(cell.record.abs_path).convert("RGB")
        if img.size != cell_size:
            img = img.resize(cell_size)
        x = BORDER_WIDTH + cell.col * (cw + BORDER_WIDTH)
        y = BORDER_WIDTH + cell.row * (ch + BORDER_WIDTH)
        canvas.paste(img, (x, y))
    return canvas


def label_grid(
    plain: Image.Image, manifest: GridManifest, cell_size: tuple[int, int] = CELL_SIZE
) -> Image.Image:
    """Labeled variant: burns each cell's 1-indexed number into its top-left corner over a solid
    background box, so the digits stay legible against arbitrary image content."""
    labeled = plain.copy()
    draw = ImageDraw.Draw(labeled)
    cw, ch = cell_size
    font = ImageFont.load_default(size=22)
    pad = 2
    for cell in manifest.cells:
        x = BORDER_WIDTH + cell.col * (cw + BORDER_WIDTH)
        y = BORDER_WIDTH + cell.row * (ch + BORDER_WIDTH)
        text = str(cell.cell_index)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.rectangle([x, y, x + tw + 2 * pad, y + th + 2 * pad], fill="black")
        draw.text((x + pad, y - bbox[1] + pad), text, fill="white", font=font)
    return labeled
