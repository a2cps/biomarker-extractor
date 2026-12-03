from pathlib import Path

import pytest

# entrypoints import mpi4py, which needs an MPI installation.
# tests/test_qsiprep_helpers.py covers the command line and eddy QC without MPI
pytest.importorskip("mpi4py")

from biomarkers import qsiprep_helpers
from biomarkers.entrypoints import qsiprep


def get_entrypoint(**kwargs) -> qsiprep.QSIPRepEntrypoint:
    return qsiprep.QSIPRepEntrypoint(
        ins=[Path("in")], outs=[Path("out")], eddy_params=Path("eddy.json"), **kwargs
    )


def test_get_args_positionals_first():
    args = get_entrypoint().get_args(
        bidsdir=Path("/bids"), outdir=Path("/out"), work_dir=Path("/work")
    )
    assert args[:4] == [
        str(qsiprep.QSIPREP_BIN / "qsiprep"),
        "/bids",
        "/out/qsiprep",
        "participant",
    ]


def test_get_args_force():
    args = get_entrypoint(force=["no-csf-synthstrip", "jacobian"]).get_args(
        bidsdir=Path("/bids"), outdir=Path("/out"), work_dir=Path("/work")
    )
    i = args.index("--force")
    assert args[i : i + 4] == ["--force", "no-csf-synthstrip", "--force", "jacobian"]


def test_get_args_removed_options():
    args = get_entrypoint(mem_mb=1000).get_args(
        bidsdir=Path("/bids"), outdir=Path("/out"), work_dir=Path("/work")
    )
    assert "--fs-license-file" not in args
    assert "--output-resolution" not in args
    assert "--mem_mb" not in args
    assert args[args.index("--mem-mb") + 1] == "1000"


def test_get_args_defaults_are_the_production_command():
    args = get_entrypoint(n_workers=9, mem_mb=32000).get_args(
        bidsdir=Path("/bids"), outdir=Path("/out"), work_dir=Path("/work")
    )
    assert args == qsiprep_helpers.qsiprep_args(
        Path("/bids"),
        Path("/out"),
        Path("/work"),
        eddy_params=Path("eddy.json"),
        n_workers=9,
        mem_mb=32000,
    )


def test_check_outputs_boilerplate(tmp_path: Path):
    logs = tmp_path / "qsiprep" / "logs"
    logs.mkdir(parents=True)
    assert not get_entrypoint(boilerplate_only=True).check_outputs(tmp_path)
    (logs / "CITATION.md").touch()
    assert get_entrypoint(boilerplate_only=True).check_outputs(tmp_path)
    assert not get_entrypoint().check_outputs(tmp_path)


def test_stage_scrubs_and_sets_timeout(tmp_path: Path):
    src = tmp_path / "src"
    (src / "sub-01" / "dwi").mkdir(parents=True)
    sidecar = src / "sub-01" / "dwi" / "sub-01_dwi.json"
    sidecar.write_text('{"StationName": "x", "TotalReadoutTime": 0.1}')
    entrypoint = qsiprep.QSIPRepEntrypoint(
        ins=[src],
        outs=[tmp_path / "out"],
        eddy_params=Path("eddy.json"),
        job_deadline=10**12,
        archive_reserve_s=100,
    )
    dst = entrypoint.stage(tmp_path / "dst")
    staged = (dst / "sub-01" / "dwi" / "sub-01_dwi.json").read_text()
    assert "StationName" not in staged
    assert "TotalReadoutTime" in staged
    # the original is never touched
    assert "StationName" in sidecar.read_text()
    assert entrypoint.timeout is not None and entrypoint.timeout > 100
