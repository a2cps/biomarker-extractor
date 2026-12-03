import json
from pathlib import Path

import pytest

from biomarkers import qsiprep_helpers as qh

BIN = qh.QSIPREP_BIN


def test_qsiprep_args_production_command():
    args = qh.qsiprep_args(
        Path("/bids"),
        Path("/out"),
        Path("/work"),
        eddy_params=Path("/opt/qsiprep_app/eddy_params.json"),
        n_workers=9,
        mem_mb=32000,
    )
    assert args == [
        str(BIN / "qsiprep"),
        "/bids",
        "/out/qsiprep",
        "participant",
        "--notrack",
        "--skip-bids-validation",
        "--force",
        "no-csf-synthstrip",
        "--output-spaces",
        "acpc:res-1p7mm",
        "--output-spaces",
        "MNI152NLin2009cAsym",
        "--hmc-method",
        "eddy",
        "--unringing-method",
        "mrdegibbs",
        "--denoise-method",
        "dwidenoise",
        "--sdc-anat-reference",
        "synb0",
        "--nthreads",
        "9",
        "--omp-nthreads",
        "8",
        "--mem-mb",
        "32000",
        "--eddy-config",
        "/opt/qsiprep_app/eddy_params.json",
        "--work-dir",
        "/work",
        "--resource-monitor",
    ]
    assert "--output-resolution" not in args
    assert "--denoise-config" not in args
    assert "--boilerplate-only" not in args


def test_qsiprep_args_optional_flags():
    args = qh.qsiprep_args(
        Path("/bids"),
        Path("/out"),
        Path("/work"),
        denoise_method="svht",
        denoise_config=Path("/opt/qsiprep_app/denoise_svht_truncate.json"),
        resource_monitor=False,
        boilerplate_only=True,
        sdc_anat_reference=None,
        omp_nthreads=None,
    )
    assert args[args.index("--denoise-method") + 1] == "svht"
    assert args[args.index("--denoise-config") + 1] == (
        "/opt/qsiprep_app/denoise_svht_truncate.json"
    )
    assert args[-1] == "--boilerplate-only"
    for absent in ("--resource-monitor", "--sdc-anat-reference", "--omp-nthreads"):
        assert absent not in args


def test_resolve_denoise_config(tmp_path: Path):
    default = tmp_path / "svht.json"
    assert qh.resolve_denoise_config("dwidenoise", None, default) is None
    assert qh.resolve_denoise_config("dwidenoise", "", default) is None
    assert qh.resolve_denoise_config("none", None, default) is None
    assert qh.resolve_denoise_config("svht", None, default) == default
    assert qh.resolve_denoise_config("svht", "/other.json", default) == Path(
        "/other.json"
    )
    assert qh.resolve_denoise_config("dwidenoise2", "/x.json", None) == Path("/x.json")
    with pytest.raises(ValueError, match="only"):
        qh.resolve_denoise_config("dwidenoise", "/x.json", default)
    with pytest.raises(ValueError, match="needs"):
        qh.resolve_denoise_config("svht", None, None)


def test_job_deadline():
    assert qh.job_deadline({"SLURM_JOB_END_TIME": "1000"}, start=5) == (
        1000.0,
        "SLURM_JOB_END_TIME",
    )
    assert qh.job_deadline({"_tapisMaxMinutes": "2"}, start=5) == (
        125.0,
        "_tapisMaxMinutes",
    )
    both = {"SLURM_JOB_END_TIME": "1000", "_tapisMaxMinutes": "2"}
    assert qh.job_deadline(both, start=5)[1] == "SLURM_JOB_END_TIME"
    assert qh.job_deadline({"SLURM_JOB_END_TIME": "x"}, start=5) == (None, "none")
    assert qh.job_deadline({}, start=5) == (None, "none")


def test_flow_timeout():
    assert qh.flow_timeout(None, reserve=10, now=0) is None
    assert qh.flow_timeout(1000, reserve=100, now=200) == 700
    assert qh.flow_timeout(1000, reserve=100, now=990) == 60


def _write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))


def test_scrub_sidecars(tmp_path: Path):
    dwi = tmp_path / "sub-01" / "ses-V1" / "dwi" / "sub-01_ses-V1_dwi.json"
    fmap = tmp_path / "sub-01" / "ses-V1" / "fmap" / "sub-01_ses-V1_dir-AP_epi.json"
    top = tmp_path / "dataset_description.json"
    listed = tmp_path / "list.json"
    broken = tmp_path / "sub-01" / "broken.json"
    _write_json(
        dwi,
        {
            "PhaseEncodingDirection": "j-",
            "TotalReadoutTime": 0.1,
            "DeviceSerialNumber": "x",
            "dcmmeta_shape": [1],
            "global": {"const": {}},
            "time": {},
            "PerformedProcedureStepStartTime": "x",
            "Nested": {"DeviceSerialNumber": "kept: only top-level keys go"},
        },
    )
    _write_json(fmap, {"IntendedFor": ["ses-V1/dwi/x.nii.gz"], "StationName": "x"})
    _write_json(top, {"Name": "a2cps", "BIDSVersion": "1.8.0"})
    _write_json(listed, [1, 2])
    broken.write_text("{not json")
    before_top = top.read_text()

    removed, failed = qh.scrub_sidecars(tmp_path)

    assert failed == [broken]
    assert removed == {
        "DeviceSerialNumber": 1,
        "dcmmeta_shape": 1,
        "global": 1,
        "time": 1,
        "PerformedProcedureStepStartTime": 1,
        "StationName": 1,
    }
    assert json.loads(dwi.read_text()) == {
        "PhaseEncodingDirection": "j-",
        "TotalReadoutTime": 0.1,
        "Nested": {"DeviceSerialNumber": "kept: only top-level keys go"},
    }
    assert json.loads(fmap.read_text()) == {"IntendedFor": ["ses-V1/dwi/x.nii.gz"]}
    # files without deny-listed keys are not rewritten
    assert top.read_text() == before_top
    assert not list(tmp_path.rglob("*.scrub-tmp"))


def _make_eddy_node(
    work: Path, label: str = "ses_V1", *, field: bool = True, out: str | None = None
) -> tuple[Path, dict[str, Path]]:
    dwi_wf = work / "qsiprep_26_2_wf" / "sub_01_ses_V1_wf" / f"dwi_preproc_{label}_wf"
    eddy_dir = dwi_wf / "hmc_sdc_wf" / "eddy"
    gather = dwi_wf / "hmc_sdc_wf" / "gather_inputs"
    topup = dwi_wf / "hmc_sdc_wf" / "topup"
    mask_dir = dwi_wf / "hmc_sdc_wf" / "pre_eddy_b0_ref_wf"
    for d in (eddy_dir, gather, topup, mask_dir):
        d.mkdir(parents=True, exist_ok=True)
    files = {
        "index": gather / "eddy_index.txt",
        "acqp": gather / "eddy_acqp.txt",
        "bvals": gather / "dwi.bval",
        "bvecs": gather / "dwi.bvec",
        "mask": mask_dir / "mask.nii.gz",
        "imain": gather / "dwi.nii.gz",
        "field": topup / "fieldmap_HZ.nii.gz",
    }
    for f in files.values():
        f.touch()
    base = eddy_dir / "eddy_corrected"
    Path(f"{base}.eddy_parameters").touch()
    field_arg = f" --field={topup / 'fieldmap_HZ'}" if field else ""
    command = (
        f"eddy_cpu --acqp={files['acqp']} --bvals={files['bvals']}"
        f" --bvecs={files['bvecs']}{field_arg} --flm=quadratic"
        f" --imain={files['imain']} --index={files['index']} --initrand"
        f" --mask={files['mask']} --nvoxhp=1000 --out={out or base} --repol"
    )
    (eddy_dir / "command.txt").write_text(command + "\n")
    return base, files


def test_parse_eddy_command(tmp_path: Path):
    base, files = _make_eddy_node(tmp_path)
    command_txt = base.parent / "command.txt"
    options = qh.parse_eddy_command(command_txt)
    assert options["out"] == str(base)
    assert options["flm"] == "quadratic"
    assert "initrand" not in options  # flags without a value are left out
    assert "--initrand" in command_txt.read_text()


def test_eddy_quad_args(tmp_path: Path):
    base, files = _make_eddy_node(tmp_path)
    args = qh.eddy_quad_args(tmp_path, outdir=tmp_path / "out" / "eddyqc")
    assert args == [
        str(BIN / "eddy_quad"),
        str(base),
        "-v",
        "-idx",
        str(files["index"]),
        "-par",
        str(files["acqp"]),
        "-m",
        str(files["mask"]),
        "-b",
        str(files["bvals"]),
        "-f",
        str(files["field"]),
        "-o",
        str(tmp_path / "out" / "eddyqc" / "eddyqc"),
    ]


def test_eddy_quad_args_without_field(tmp_path: Path):
    _make_eddy_node(tmp_path, field=False)
    args = qh.eddy_quad_args(tmp_path, outdir=tmp_path / "out")
    assert "-f" not in args


def test_eddy_quad_args_relative_out(tmp_path: Path):
    base, _ = _make_eddy_node(tmp_path, out="eddy_corrected")
    args = qh.eddy_quad_args(tmp_path, outdir=tmp_path / "out")
    assert args[1] == str(base)


def test_eddy_quad_args_missing_input(tmp_path: Path):
    _, files = _make_eddy_node(tmp_path)
    files["mask"].unlink()
    with pytest.raises(AssertionError, match="missing"):
        qh.eddy_quad_args(tmp_path, outdir=tmp_path / "out")


def test_eddy_quad_args_needs_exactly_one_dwi_workflow(tmp_path: Path):
    with pytest.raises(AssertionError, match="found 0"):
        qh.eddy_quad_args(tmp_path, outdir=tmp_path / "out")
    _make_eddy_node(tmp_path, "ses_V1")
    _make_eddy_node(tmp_path, "ses_V1_run_2")
    with pytest.raises(AssertionError, match="found 2"):
        qh.eddy_quad_args(tmp_path, outdir=tmp_path / "out")


def test_copy_audit_set(tmp_path: Path):
    work = tmp_path / "work"
    base, files = _make_eddy_node(work)
    Path(f"{base}.eddy_outlier_map").touch()
    Path(f"{base}.nii.gz").touch()
    (base.parent / "result_eddy.pklz").touch()
    (base.parent / "_report").mkdir()
    (base.parent / "_report" / "report.rst").touch()
    (work / "qsiprep_26_2_wf" / "resource_monitor.json").touch()
    qsiprep_dir = tmp_path / "out" / "qsiprep"
    crash = qsiprep_dir / "sub-01" / "log" / "20261203-uuid" / "crash-eddy.txt"
    crash.parent.mkdir(parents=True)
    crash.touch()
    (qsiprep_dir / "logs").mkdir()
    (qsiprep_dir / "logs" / "CITATION.md").touch()
    (qsiprep_dir / "sub-01" / "dwi").mkdir()
    (qsiprep_dir / "sub-01" / "dwi" / "big_dwi.nii.gz").touch()

    dst = tmp_path / "audit"
    n_copied = qh.copy_audit_set(work, qsiprep_dir, dst)

    copied = sorted(str(p.relative_to(dst)) for p in dst.rglob("*") if p.is_file())
    eddy_rel = base.parent.relative_to(work)
    gather_rel = files["index"].parent.relative_to(work)
    assert copied == sorted(
        [
            "qsiprep/sub-01/log/20261203-uuid/crash-eddy.txt",
            "qsiprep/logs/CITATION.md",
            f"work/{eddy_rel}/command.txt",
            f"work/{eddy_rel}/eddy_corrected.eddy_parameters",
            f"work/{eddy_rel}/eddy_corrected.eddy_outlier_map",
            f"work/{eddy_rel}/_report/report.rst",
            f"work/{gather_rel}/eddy_index.txt",
            f"work/{gather_rel}/eddy_acqp.txt",
            "work/qsiprep_26_2_wf/resource_monitor.json",
        ]
    )
    assert n_copied == len(copied)


def test_copy_audit_set_without_inputs(tmp_path: Path):
    # e.g., qsiprep failed before writing anything: nothing to copy, no error
    assert qh.copy_audit_set(tmp_path / "work", tmp_path / "qsiprep", tmp_path) == 0


def test_move_tree_contents_and_size(tmp_path: Path):
    src = tmp_path / "work"
    (src / "a" / "b").mkdir(parents=True)
    (src / "a" / "b" / "f.txt").write_text("12345")
    (src / "g.txt").write_text("123")
    assert qh.tree_size(src) == 8
    qh.move_tree_contents(src, tmp_path / "out" / "work")
    assert src.exists() and not list(src.iterdir())
    assert (tmp_path / "out" / "work" / "a" / "b" / "f.txt").read_text() == "12345"
    assert qh.tree_size(tmp_path / "out") == 8
    assert qh.tree_size(None) == 0


def test_resource_line(tmp_path: Path):
    line = qh.resource_line({"work": tmp_path, "missing": None})
    assert "mem_available_mb=" in line
    assert "work_gb=0.00" in line
    assert "missing_gb=0.00" in line


def test_append_log_never_raises(tmp_path: Path):
    log = tmp_path / "wrapper_rank-0.log"
    qh.append_log(log, "a", "b")
    assert log.read_text() == "a\nb\n"
    qh.append_log(tmp_path / "missing" / "x.log", "c")


def test_installed_version(tmp_path: Path):
    site = tmp_path / "lib" / "python3.12" / "site-packages"
    (site / "qsiprep-26.2.0.dist-info").mkdir(parents=True)
    assert qh.installed_version(tmp_path, "qsiprep") == "26.2.0"
    assert qh.installed_version(tmp_path, "dipy") == "unknown"
