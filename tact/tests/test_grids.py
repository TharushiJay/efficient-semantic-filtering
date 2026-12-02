from __future__ import annotations

from PIL import Image

from tact.datasets.catalog import ImageRecord
from tact.grids.builder import (
    BORDER_WIDTH,
    CELL_SIZE,
    batch_into_grids,
    build_grid,
    label_grid,
)
from tact.grids.responses import positive_records_from_response

COLORS = ["red", "green", "blue", "yellow", "purple"]


def _solid_color_records(tmp_path, colors=COLORS) -> list[ImageRecord]:
    records = []
    for i, color in enumerate(colors):
        path = tmp_path / f"img{i}.jpg"
        Image.new("RGB", CELL_SIZE, color).save(path)
        records.append(ImageRecord(dataset="fixture", image_id=f"img{i}.jpg", abs_path=path))
    return records


def _cell_avg_color(image: Image.Image, row: int, col: int) -> tuple[int, int, int]:
    cw, ch = CELL_SIZE
    x = BORDER_WIDTH + col * (cw + BORDER_WIDTH)
    y = BORDER_WIDTH + row * (ch + BORDER_WIDTH)
    # sample the cell's center pixel -- solid-color fixtures make this exact, not approximate
    return image.getpixel((x + cw // 2, y + ch // 2))


def test_batch_into_grids_manifest_is_exact(tmp_path):
    records = _solid_color_records(tmp_path, COLORS[:4])  # exactly 4 -> one 2x2 grid
    manifests, dropped = batch_into_grids(records, grid_size=2)

    assert dropped == []
    assert len(manifests) == 1
    manifest = manifests[0]
    assert len(manifest.cells) == 4
    # row-major, 1-indexed: cell 1 -> (0,0), cell 2 -> (0,1), cell 3 -> (1,0), cell 4 -> (1,1)
    expected_positions = {1: (0, 0), 2: (0, 1), 3: (1, 0), 4: (1, 1)}
    for cell in manifest.cells:
        assert (cell.row, cell.col) == expected_positions[cell.cell_index]
    # manifest order matches input order exactly
    assert [c.record.image_id for c in manifest.cells] == [r.image_id for r in records]


def test_build_grid_round_trip_places_each_image_at_its_manifest_position(tmp_path):
    records = _solid_color_records(tmp_path, COLORS[:4])
    manifests, _ = batch_into_grids(records, grid_size=2)
    composite = build_grid(manifests[0])

    expected_rgb = {
        "red": (255, 0, 0), "green": (0, 128, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0),
    }
    for cell in manifests[0].cells:
        color_name = COLORS[int(cell.record.image_id[3])]  # "img0.jpg" -> index 0
        got = _cell_avg_color(composite, cell.row, cell.col)
        # JPEG is lossy -- allow a few levels of rounding, the point is manifest *position*
        # correctness, not pixel-exact color fidelity.
        assert all(abs(g - e) <= 3 for g, e in zip(got, expected_rgb[color_name])), (
            f"cell {cell.cell_index} ({cell.row},{cell.col}): got {got}, expected {expected_rgb[color_name]}"
        )


def test_remainder_is_dropped_explicitly_not_silently(tmp_path):
    records = _solid_color_records(tmp_path, COLORS)  # 5 records, grid_size=2 -> 4+1 remainder
    manifests, dropped = batch_into_grids(records, grid_size=2)

    assert len(manifests) == 1  # only one complete 2x2 batch
    assert len(dropped) == 1
    assert dropped[0].image_id == records[4].image_id  # the 5th (index-4) record, explicitly returned


def test_label_grid_preserves_size_and_returns_new_image(tmp_path):
    records = _solid_color_records(tmp_path, COLORS[:4])
    manifests, _ = batch_into_grids(records, grid_size=2)
    plain = build_grid(manifests[0])
    labeled = label_grid(plain, manifests[0])

    assert labeled.size == plain.size
    assert labeled is not plain  # label_grid copies, never mutates its input


def test_positive_records_from_response_maps_indices_to_records(tmp_path):
    records = _solid_color_records(tmp_path, COLORS[:4])
    manifests, _ = batch_into_grids(records, grid_size=2)
    manifest = manifests[0]

    result = positive_records_from_response({"positive_indices": [1, 3]}, manifest)
    assert [r.image_id for r in result] == [records[0].image_id, records[2].image_id]


def test_positive_records_from_response_ignores_out_of_range_indices(tmp_path):
    records = _solid_color_records(tmp_path, COLORS[:4])
    manifests, _ = batch_into_grids(records, grid_size=2)
    manifest = manifests[0]

    # index 99 doesn't exist in a 4-cell grid -- must not raise, just be dropped
    result = positive_records_from_response({"positive_indices": [2, 99]}, manifest)
    assert [r.image_id for r in result] == [records[1].image_id]
