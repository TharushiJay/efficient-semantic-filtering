from tact.datasets.catalog import scan_dataset
from tact.datasets.registry import DatasetRegistry
from tact.persistence import db, repository


def test_registry_lists_stl10():
    registry = DatasetRegistry.load()
    assert "stl10" in registry.names()
    ds = registry.get("stl10")
    assert ds.root_path.is_dir()
    assert ds.ground_truth_path.is_file()


def test_db_init_creates_all_tables(tmp_path):
    conn = db.init(tmp_path / "test.db")
    tables = {
        r["name"]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    expected = {
        "datasets", "predicates", "dataset_images", "clip_embedding_caches",
        "reference_runs", "pseudo_gt_labels", "profiling_runs", "operator_profiles",
        "operator_image_observations", "schedule_estimates", "schedule_rankings",
        "execution_runs", "execution_stage_results", "execution_image_results",
    }
    assert expected.issubset(tables)
    conn.close()


def test_catalog_scan_finds_stl10_images():
    registry = DatasetRegistry.load()
    ds = registry.get("stl10")
    records = scan_dataset(ds)
    assert len(records) == 1000
    assert records[0].image_id == "img0.jpg"
    assert all(r.dataset == "stl10" for r in records)
    # sorted rglob -> deterministic, lexicographic order (img0, img1, img10, img100, ...)
    assert [r.image_id for r in records] == sorted(r.image_id for r in records)


def test_catalog_scan_populates_dataset_images(tmp_path):
    registry = DatasetRegistry.load()
    ds = registry.get("stl10")
    records = scan_dataset(ds)

    conn = db.init(tmp_path / "test.db")
    repository.upsert_dataset(conn, ds)
    repository.upsert_dataset_images(conn, records)

    assert repository.count_dataset_images(conn, "stl10") == 1000
    conn.close()
