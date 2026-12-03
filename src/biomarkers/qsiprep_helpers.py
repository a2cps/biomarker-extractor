"""Helpers for running qsiprep 26.2.0 from the Tapis MPI entrypoint.

Nothing here imports mpi4py, or anything outside the standard library, so these
functions can be unit-tested without MPI. ``QSIPRepEntrypoint`` in
``biomarkers.entrypoints.qsiprep`` puts them together.
"""

from __future__ import annotations

import collections
import datetime
import json
import logging
import os
import shlex
import shutil
import tempfile
import typing
from pathlib import Path

# qsiprep's container image installs qsiprep (and eddy_quad) into a pixi env.
# the env's bin is on PATH via ENV, so no shell-hook is needed (and running
# `bash /shell-hook.sh <cmd>` would not exec <cmd>)
QSIPREP_BIN = Path("/app/.pixi/envs/qsiprep/bin")

# qsiprep 26.2.0 removed --output-resolution. acpc:res-1p7mm keeps every scanner
# on the 1.7 mm grid (the default, acpc:res-nativemin, would put Philips on
# 1.667 mm). The template entry makes qsiprep write the MNI <-> ACPC transforms
# that postdtifit reads; it never resamples the DWI into MNI.
OUTPUT_SPACES = "acpc:res-1p7mm MNI152NLin2009cAsym"

# qsiprep accepts --denoise-config only with these methods (cli/parser.py)
DENOISE_CONFIG_METHODS = frozenset({"dwidenoise2", "svht"})

# Top-level keys deleted from every staged JSON sidecar before qsiprep reads it.
# qsiprep and qsiplan read none of them.
SIDECAR_DENY_KEYS = frozenset(
    {
        # dcmstack dumps
        "global",
        "time",
        # identifying or site-specific DICOM fields
        "AccessionNumber",
        "OriginalAttributesSequence",
        "ReferencedPerformedProcedureStepSequence",
        "StudyID",
        "DeviceSerialNumber",
        "StationName",
        "InstitutionName",
        "InstitutionAddress",
        "InstitutionalDepartmentName",
        "ImageComments",
    }
)
SIDECAR_DENY_PREFIXES = ("dcmmeta_", "PerformedProcedureStep")

# e.g., qsiprep_26_2_wf/sub_01_ses_V1_wf/dwi_preproc_ses_V1_wf
DWI_PREPROC_GLOB = "qsiprep_*_wf/sub_*_wf/dwi_preproc_*_wf"
EDDY_DIR_GLOB = f"{DWI_PREPROC_GLOB}/hmc_sdc_wf/eddy"
GATHER_INPUTS_DIR_GLOB = f"{DWI_PREPROC_GLOB}/hmc_sdc_wf/gather_inputs"

# eddy options that eddy_quad needs
EDDY_QUAD_INPUTS = {"-idx": "index", "-par": "acqp", "-m": "mask", "-b": "bvals"}

# image and pickle files are left out of the audit copy
AUDIT_SKIP_SUFFIXES = (".nii", ".nii.gz", ".pklz")

DIR_PERMISSIONS = 0o750


def extend_arg(
    args: list[str],
    name: str,
    value: str | int | bool | Path | None = None,
) -> None:
    if value:
        match name:
            case "--output-spaces":
                for space in str(value).split(" "):
                    args.extend([name, str(space)])
            case _:
                args.extend([name, str(value)])


def qsiprep_args(
    bidsdir: Path,
    outdir: Path,
    work_dir: Path,
    *,
    eddy_params: Path | None = None,
    force: typing.Sequence[str] | None = ("no-csf-synthstrip",),
    output_spaces: str | None = OUTPUT_SPACES,
    hmc_method: str | None = "eddy",
    unringing_method: str | None = "mrdegibbs",
    denoise_method: str | None = "dwidenoise",
    denoise_config: Path | None = None,
    sdc_anat_reference: str | None = "synb0",
    n_workers: int | None = None,
    omp_nthreads: int | None = 8,
    mem_mb: int | None = None,
    resource_monitor: bool = True,
    boilerplate_only: bool = False,
) -> list[str]:
    """The qsiprep 26.2.0 command line.

    Every setting that has a flag goes on the command line: qsiprep applies the
    parsed command line over --config-file, so a TOML value would be reset by
    the flag's default.
    """
    # positionals go first, because options like --force take nargs="+"
    # and would otherwise consume them
    # qsiprep writes directly into the output dir, so give it a subfolder
    args = [
        str(QSIPREP_BIN / "qsiprep"),
        str(bidsdir),
        str(outdir / "qsiprep"),
        "participant",
        "--notrack",
        "--skip-bids-validation",
    ]
    for f in force or ():
        extend_arg(args, "--force", f)

    to_extend = {
        "--output-spaces": output_spaces,
        "--hmc-method": hmc_method,
        "--unringing-method": unringing_method,
        "--denoise-method": denoise_method,
        "--denoise-config": denoise_config,
        "--sdc-anat-reference": sdc_anat_reference,
        "--nthreads": n_workers,
        "--omp-nthreads": omp_nthreads,
        "--mem-mb": mem_mb,
        "--eddy-config": eddy_params,
        "--work-dir": work_dir,
    }
    for key, value in to_extend.items():
        extend_arg(args, key, value)

    # flags without a value; extend_arg would add one after them
    if resource_monitor:
        args.append("--resource-monitor")
    if boilerplate_only:
        args.append("--boilerplate-only")
    return args


def resolve_denoise_config(
    method: str | None, config: str | Path | None, svht_default: Path | None
) -> Path | None:
    """The --denoise-config to pass for a denoising method.

    qsiprep refuses --denoise-config unless the method is dwidenoise2 or svht.
    The reverse is silent: svht without a config runs svht's own defaults, which
    the rerun rules out. So svht without a config gets ``svht_default``, and a
    config with any other method is an error.
    """
    config = Path(config) if config else None
    if config is not None and method not in DENOISE_CONFIG_METHODS:
        msg = (
            f"A denoise config ({config}) was given, but qsiprep accepts one only "
            f"with --denoise-method dwidenoise2 or svht, not {method!r}"
        )
        raise ValueError(msg)
    if config is None and method == "svht":
        if svht_default is None:
            msg = "--denoise-method svht needs a denoise config"
            raise ValueError(msg)
        config = svht_default
    return config


def job_deadline(
    env: typing.Mapping[str, str], start: float
) -> tuple[float | None, str]:
    """When the batch job will be stopped, as a Unix time, and where that came from.

    ``start`` stands in for the job's start time when only the job's length is
    known (Tapis sets _tapisMaxMinutes). It is later than the true start, so
    that deadline is late by the job's start-up time.
    """
    if end := env.get("SLURM_JOB_END_TIME"):
        try:
            return float(end), "SLURM_JOB_END_TIME"
        except ValueError:
            pass
    if minutes := env.get("_tapisMaxMinutes"):
        try:
            return start + 60 * float(minutes), "_tapisMaxMinutes"
        except ValueError:
            pass
    return None, "none"


def flow_timeout(
    deadline: float | None, reserve: float, now: float, minimum: float = 60.0
) -> float | None:
    """Seconds that qsiprep and eddy_quad may run: until the deadline, minus the
    time kept back for archiving. At least ``minimum``, so that a session with
    no time left fails quickly and its logs are still kept."""
    if deadline is None:
        return None
    return max(minimum, deadline - reserve - now)


def is_denied_key(key: str) -> bool:
    return key in SIDECAR_DENY_KEYS or key.startswith(SIDECAR_DENY_PREFIXES)


def scrub_sidecars(root: Path) -> tuple[collections.Counter[str], list[Path]]:
    """Delete the deny-listed top-level keys from every JSON file under root.

    Works in place, so only ever call it on a staged copy. Returns the number of
    files each key was deleted from, and the files that could not be scrubbed.
    It does not raise for a single bad file, and it never reads out values.
    """
    removed: collections.Counter[str] = collections.Counter()
    failed: list[Path] = []
    for path in sorted(root.rglob("*.json")):
        tmp = path.with_name(f"{path.name}.scrub-tmp")
        try:
            if not path.is_file():
                continue
            with path.open(encoding="utf-8") as f:
                sidecar = json.load(f)
            if not isinstance(sidecar, dict):
                continue
            drop = [key for key in sidecar if is_denied_key(key)]
            if not drop:
                continue
            for key in drop:
                del sidecar[key]
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(sidecar, f, indent=2)
                f.write("\n")
            tmp.replace(path)
            removed.update(drop)
        except Exception:
            failed.append(path)
            tmp.unlink(missing_ok=True)
    return removed, failed


def parse_eddy_command(command_txt: Path) -> dict[str, str]:
    """eddy's ``--key=value`` options, from the command.txt that nipype writes
    into the eddy node's folder. Flags without a value are left out."""
    options = {}
    for token in shlex.split(command_txt.read_text()):
        if token.startswith("--") and "=" in token:
            key, value = token[2:].split("=", 1)
            options[key] = value
    return options


def find_one(root: Path, pattern: str) -> Path:
    found = sorted(root.glob(pattern))
    if len(found) != 1:
        msg = f"Expected exactly one {pattern} under {root}, found {len(found)}"
        raise AssertionError(msg)
    return found[0]


def _image_file(path: Path) -> Path:
    # eddy takes --field without its extension (qsiprep's ExtendedEddy strips it)
    for candidate in (path, Path(f"{path}.nii.gz"), Path(f"{path}.nii")):
        if candidate.is_file():
            return candidate
    return path


def eddy_quad_args(workdir: Path, outdir: Path) -> list[str]:
    """The eddy_quad call, built from the inputs that eddy actually used.

    They are read from the eddy node's command.txt rather than from guessed
    paths, because the mask and the field differ between TOPUP, SynB0 and
    sessions without distortion correction. ``-f`` is passed only if eddy had a
    ``--field``. Raises AssertionError if the work dir does not hold exactly one
    DWI workflow, or if any input is missing.
    """
    command_txt = find_one(workdir, f"{EDDY_DIR_GLOB}/command.txt")
    options = parse_eddy_command(command_txt)

    def resolve(value: str) -> Path:
        # nipype runs eddy in the node folder, so relative paths start there
        p = Path(value)
        return p if p.is_absolute() else command_txt.parent / p

    missing = [k for k in ("out", *EDDY_QUAD_INPUTS.values()) if k not in options]
    if missing:
        msg = f"eddy's command.txt has no {missing}; eddyqc cannot run"
        raise AssertionError(msg)

    base = resolve(options["out"])
    inputs = {flag: resolve(options[key]) for flag, key in EDDY_QUAD_INPUTS.items()}
    if "field" in options:
        inputs["-f"] = _image_file(resolve(options["field"]))

    expected = [*inputs.values(), Path(f"{base}.eddy_parameters")]
    if absent := [str(p) for p in expected if not p.exists()]:
        msg = f"eddyqc cannot run; missing inputs: {absent}"
        raise AssertionError(msg)

    args = [str(QSIPREP_BIN / "eddy_quad"), str(base), "-v"]
    for flag, path in inputs.items():
        args.extend([flag, str(path)])
    args.extend(["-o", str(outdir / "eddyqc")])
    return args


def _keep(path: Path) -> bool:
    return path.is_file() and not path.name.endswith(AUDIT_SKIP_SUFFIXES)


def audit_files(work_dir: Path, qsiprep_dir: Path) -> list[tuple[Path, Path]]:
    """The files kept for auditing a run, as (source, path in the audit folder).

    From the qsiprep output: every subject's log folder (crash files and the
    resolved config) and the global logs. From the work dir: eddy's command and
    text outputs, its acqp/index files, nipype's resource_monitor.json (written
    only when no node crashed) and every node's _report/report.rst (which holds
    the node's peak memory when --resource-monitor is on). Images are left out.
    """
    pairs = []
    for pattern in ("sub-*/log/**/*", "logs/**/*"):
        for src in sorted(qsiprep_dir.glob(pattern)):
            if _keep(src):
                pairs.append((src, Path("qsiprep") / src.relative_to(qsiprep_dir)))

    work_patterns = (
        f"{EDDY_DIR_GLOB}/*",
        f"{GATHER_INPUTS_DIR_GLOB}/*.txt",
        "qsiprep_*_wf/resource_monitor.json",
        "**/_report/report.rst",
    )
    for pattern in work_patterns:
        for src in sorted(work_dir.glob(pattern)):
            if _keep(src):
                pairs.append((src, Path("work") / src.relative_to(work_dir)))
    return pairs


def mkdir_recursive(p: Path, mode: int = DIR_PERMISSIONS) -> None:
    for parent in reversed(p.parents):
        if not parent.exists():
            parent.mkdir(mode=mode)
    if not p.exists():
        p.mkdir(mode=mode)


def copy_audit_set(work_dir: Path, qsiprep_dir: Path, dst: Path) -> int:
    """Copy the audit files (see ``audit_files``) into dst, keeping their relative
    paths. Returns how many were copied. Never raises: it runs while a failed or
    timed-out session is being cleaned up."""
    try:
        pairs = audit_files(work_dir, qsiprep_dir)
    except Exception:
        logging.exception("Could not list the audit files")
        return 0
    n_copied = 0
    for src, rel in pairs:
        try:
            target = dst / rel
            mkdir_recursive(target.parent)
            shutil.copyfile(src, target)
            n_copied += 1
        except Exception:
            logging.exception(f"Could not copy audit file {rel}")
    return n_copied


def move_tree_contents(src: Path, dst: Path) -> None:
    """Move everything inside src into dst. A rename when both are on one file
    system, so keeping a large work dir costs no extra space."""
    mkdir_recursive(dst)
    for child in sorted(src.iterdir()):
        shutil.move(child, dst / child.name)


def tree_size(root: Path | None) -> int:
    """Bytes in the files under root; files that vanish while counting are skipped."""
    if root is None or not root.exists():
        return 0
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
            except OSError:
                pass
    return total


def _meminfo_mb() -> dict[str, int]:
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    out[key] = int(rest.split()[0]) // 1024
    except OSError:
        pass
    return out


def resource_line(dirs: typing.Mapping[str, Path | None]) -> str:
    """One line of node memory, node /tmp use and the size of each dir.

    Several ranks share a node, so memory and /tmp are for the whole node."""
    now = datetime.datetime.now().isoformat(timespec="seconds")
    fields = [now]
    mem = _meminfo_mb()
    fields.append(
        f"mem_total_mb={mem.get('MemTotal', 'n/a')} "
        f"mem_available_mb={mem.get('MemAvailable', 'n/a')}"
    )
    try:
        tmp = shutil.disk_usage(tempfile.gettempdir())
        fields.append(
            f"tmp_used_gb={tmp.used / 1e9:.1f} tmp_free_gb={tmp.free / 1e9:.1f}"
        )
    except OSError:
        fields.append("tmp=n/a")
    for name, path in dirs.items():
        fields.append(f"{name}_gb={tree_size(path) / 1e9:.2f}")
    return " | ".join(fields)


def append_log(log: Path, *lines: str) -> None:
    """Append lines to a log file; never raises."""
    try:
        with open(log, mode="a") as f:
            for line in lines:
                f.write(f"{line}\n")
    except Exception:
        logging.exception(f"Could not write to {log}")


def installed_version(env_root: Path, package: str) -> str:
    """A package's version from its dist-info folder, without importing it."""
    pattern = f"lib/python*/site-packages/{package}-*.dist-info"
    for dist_info in sorted(env_root.glob(pattern)):
        return dist_info.name.removeprefix(f"{package}-").removesuffix(".dist-info")
    return "unknown"
