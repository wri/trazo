"""End-to-end offline smoke path: Step 1.1 gridding through the Step 2 chain."""

import pytest


def test_smoke_runs_end_to_end(tmp_path):
    pytest.importorskip("rasterio", reason="needs the pt2 extra")
    pytest.importorskip("geopandas", reason="needs the core install")
    from trazo.smoke import run

    work = run(tmp_path / "smoke")

    assert (work / "sized256").is_dir()
    assert list((work / "label_masks" / "semantic_3class").glob("*.tif"))
    assert list(work.glob("*.parquet"))


def test_grid_columns_are_shapefile_safe(tmp_path):
    """Shapefile field names truncate at 10 characters.

    The grid columns must survive the default `--output-format shp` unchanged,
    otherwise the documented column names are not the ones users get.
    """
    pytest.importorskip("geopandas", reason="needs the core install")
    import geopandas as gpd

    from trazo.smoke import make_fields, run_gridding

    fields = tmp_path / "fields.shp"
    make_fields(fields, n=8)
    grid_path = run_gridding(fields, tmp_path)

    columns = [c for c in gpd.read_file(grid_path).columns if c != "geometry"]
    too_long = [c for c in columns if len(c) > 10]
    assert not too_long, f"columns truncated by the shapefile driver: {too_long}"
    assert set(columns) == {"chip_id", "chip_area", "cov_area", "cov_pct"}


def test_export_hkl_and_zarr_round_out_the_chain(tmp_path):
    """Steps 2.7 - the optional FTW-style packed archives.

    Documented in the subcommand table but absent from the recommended order,
    and never exercised: both mains were changed to accept argv, so run them.
    """
    pytest.importorskip("rasterio", reason="needs the pt2 extra")
    hickle = pytest.importorskip("hickle", reason="needs the pt2 extra")  # noqa: F841
    pytest.importorskip("zarr", reason="needs the pt2 extra")
    from trazo.pt2_dataprep import export_hkl, export_zarr
    from trazo.smoke import run

    root = tmp_path / "root"
    region = run(root / "region")

    export_hkl.main([
        "--root", str(root), "--mask-type", "semantic_3class", "--overwrite", "--quiet",
    ])
    assert list((region / "hkl").glob("*.hkl")), "export-hkl wrote nothing"

    export_zarr.main([
        "--root", str(root), "--mask-type", "semantic_3class", "--overwrite", "--quiet",
    ])
    assert list(region.glob("*.zarr")), "export-zarr wrote nothing"


def test_finetune_dataset_accepts_a_new_region(tmp_path):
    """Fine-tuning targets regions the FTW country list has never heard of."""
    pytest.importorskip("rasterio", reason="needs the pt2 extra")
    pytest.importorskip("hickle", reason="needs the pt2 extra")
    pytest.importorskip("torchgeo", reason="needs the pt4 extra")
    from trazo.pt2_dataprep import export_hkl
    from trazo.pt4_train.datasets import FTW_finaltraining
    from trazo.smoke import run

    root = tmp_path / "root"
    run(root / "region")
    export_hkl.main([
        "--root", str(root), "--mask-type", "semantic_3class", "--overwrite", "--quiet",
    ])

    sizes = [
        len(FTW_finaltraining(root=str(root), countries=["region"], split=split,
                              load_boundaries=True, verbose=False))
        for split in ("train", "val", "test")
    ]
    assert sum(sizes) > 0, "no samples loaded from a region outside ALL_COUNTRIES"

    with pytest.raises(ValueError, match="nowhere"):
        FTW_finaltraining(root=str(root), countries=["nowhere"], split="train")
