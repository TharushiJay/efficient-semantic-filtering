"""Maps a grid LLM operator's structured-output response back to the ImageRecords it refers to,
via the manifest's tile-position identity. No free-text/regex coordinate parsing: SCHEMA_GRID's
`positive_indices` is already validated JSON (a list of integers) by the API's structured-output
contract, so this module's only job is bounds-checking against the manifest -- the schema
guarantees the type, not that each integer is a valid cell index for this particular grid."""
from __future__ import annotations

from tact.datasets.catalog import ImageRecord
from tact.grids.builder import GridManifest


def positive_records_from_response(parsed: dict, manifest: GridManifest) -> list[ImageRecord]:
    """`parsed` is a SCHEMA_GRID-shaped dict: {"positive_indices": [...]}. An index outside the
    manifest's actual range (a model hallucinating a cell number) is silently ignored rather
    than raised -- it's not a malformed response, just a wrong one, which is exactly what
    scoring against ground truth already accounts for."""
    by_index = {cell.cell_index: cell.record for cell in manifest.cells}
    indices = parsed.get("positive_indices") or []
    return [by_index[i] for i in indices if i in by_index]
