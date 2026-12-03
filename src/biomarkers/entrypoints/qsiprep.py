import asyncio
import datetime
import json
import logging
import shlex
import shutil
import socket
import tempfile
import time
import typing
from pathlib import Path

import pydantic

from biomarkers import qsiprep_helpers, utils
from biomarkers.entrypoints import tapismpi
from biomarkers.models import qsiprep as qsiprep_models
from biomarkers.qsiprep_helpers import QSIPREP_BIN


def _file_summary(path: Path | None) -> str:
    # small JSON configs, written on one line into the wrapper log
    if path is None:
        return "None"
    try:
        return f"{path}: {json.dumps(json.loads(path.read_text()), sort_keys=True)}"
    except Exception:
        return f"{path}: unreadable"


class QSIPRepEntrypoint(tapismpi.TapisMPIEntrypoint):
    eddy_params: Path
    n_workers: int | None = None
    mem_mb: int | None = None
    output_spaces: str = qsiprep_helpers.OUTPUT_SPACES
    hmc_method: str = "eddy"
    unringing_method: str = "mrdegibbs"
    denoise_method: str = "dwidenoise"
    # only with dwidenoise2 or svht (see qsiprep_helpers.resolve_denoise_config)
    denoise_config: Path | None = None
    # fieldmap-less distortion correction; reaches only DWI series that have no
    # linked fieldmap
    sdc_anat_reference: str | None = "synb0"
    # eddy's thread count follows it, and the thread count changes results
    omp_nthreads: int | None = 8
    resource_monitor: bool = True
    force: typing.Sequence[qsiprep_models.FORCEABLE] | None = ("no-csf-synthstrip",)
    # delete identifying keys from the staged sidecars (never the originals)
    scrub_sidecars: bool = True
    # on success, move the whole work dir into the outputs, so it is archived
    keep_work_dir: bool = False
    # build the workflow and write the methods text, but process nothing
    boilerplate_only: bool = False
    # when the batch job will be stopped (Unix time). qsiprep and eddy_quad get
    # until then, minus archive_reserve_s for archiving every rank's outputs
    job_deadline: float | None = None
    job_deadline_source: str = "none"
    archive_reserve_s: float = 1800.0
    # written at the top of wrapper_rank-<n>.log, e.g., the container image
    provenance: dict[str, str] = pydantic.Field(default_factory=dict)
    resource_log_interval_s: float = 300.0

    _stage_error: str | None = pydantic.PrivateAttr(default=None)
    _stage_notes: list[str] = pydantic.PrivateAttr(default_factory=list)
    _work_dir: Path | None = pydantic.PrivateAttr(default=None)

    def check_outputs(self, output_dir_to_check: Path) -> bool:
        qsiprep_dir = output_dir_to_check / "qsiprep"
        if self.boilerplate_only:
            return (qsiprep_dir / "logs" / "CITATION.md").exists()
        return output_dir_to_check.exists() and (
            len(list(qsiprep_dir.glob("*html"))) > 0
        )

    def get_args(self, bidsdir: Path, outdir: Path, work_dir: Path) -> list[str]:
        return qsiprep_helpers.qsiprep_args(
            bidsdir,
            outdir,
            work_dir,
            eddy_params=self.eddy_params,
            force=self.force,
            output_spaces=self.output_spaces,
            hmc_method=self.hmc_method,
            unringing_method=self.unringing_method,
            denoise_method=self.denoise_method,
            denoise_config=self.denoise_config,
            sdc_anat_reference=self.sdc_anat_reference,
            n_workers=self.n_workers,
            omp_nthreads=self.omp_nthreads,
            mem_mb=self.mem_mb,
            resource_monitor=self.resource_monitor,
            boilerplate_only=self.boilerplate_only,
        )

    def stage(self, dst: Path) -> Path:
        # run() calls stage() before its try/finally. An exception here would end
        # this rank before archive(), and the other ranks would then wait at
        # archive()'s barriers. So nothing below may raise: a problem is kept in
        # _stage_error, and run_flow() fails this session before qsiprep starts.
        dst = super().stage(dst)
        if self.scrub_sidecars:
            try:
                removed, failed = qsiprep_helpers.scrub_sidecars(dst)
                counts = dict(sorted(removed.items()))
                self._stage_notes.append(f"sidecar keys deleted (files): {counts}")
                if failed:
                    names = [str(p.relative_to(dst)) for p in failed]
                    self._stage_error = f"could not scrub the sidecars {names}"
            except Exception as e:
                logging.exception("Sidecar scrub failed")
                self._stage_error = f"sidecar scrub failed: {e!r}"
        try:
            # set after staging, which runs one rank at a time and can take long
            if self.job_deadline is not None:
                self.timeout = qsiprep_helpers.flow_timeout(
                    self.job_deadline, self.archive_reserve_s, time.time()
                )
            timeout = "none" if self.timeout is None else f"{self.timeout:.0f}"
            self._stage_notes.append(
                f"timeout_s={timeout} (deadline from {self.job_deadline_source}, "
                f"archive reserve {self.archive_reserve_s:.0f} s)"
            )
        except Exception:
            logging.exception("Could not set the timeout")
        for note in self._stage_notes:
            logging.info(note)
        return dst

    async def run_flow(self, tmpd_in: Path, tmpd_out: Path) -> None:
        # the wrapper's own log. qsiprep's log can't be used: subprocess_manager
        # opens it with mode "w" when qsiprep starts. The name ends in "log", so
        # archive() also copies it to FAILURE_LOG_DST when the session fails
        log = tmpd_out / f"wrapper_rank-{self.RANK}.log"
        self._write_log_header(log)
        sampler = asyncio.create_task(self._sample_resources(log, tmpd_in, tmpd_out))
        try:
            await self._run_qsiprep_and_eddyqc(tmpd_in, tmpd_out, log)
        except BaseException as e:
            # CancelledError means that the timeout was reached
            qsiprep_helpers.append_log(log, f"stopped: {e!r}")
            raise
        finally:
            sampler.cancel()
            qsiprep_helpers.append_log(
                log,
                "end | "
                + qsiprep_helpers.resource_line({"staged": tmpd_in, "out": tmpd_out}),
            )

    async def _run_qsiprep_and_eddyqc(
        self, tmpd_in: Path, tmpd_out: Path, log: Path
    ) -> None:
        if self._stage_error:
            msg = f"Not running qsiprep: {self._stage_error}"
            raise RuntimeError(msg)
        qsiprep_dir = tmpd_out / "qsiprep"
        with tempfile.TemporaryDirectory() as tmpd:
            work_dir = Path(tmpd)
            self._work_dir = work_dir
            qsiprep_ok = False
            try:
                args = self.get_args(
                    bidsdir=tmpd_in, outdir=tmpd_out, work_dir=work_dir
                )
                qsiprep_helpers.append_log(log, f"qsiprep command: {shlex.join(args)}")
                async with utils.subprocess_manager(
                    log=tmpd_out / f"qsiprep_rank-{self.RANK}.log", args=args
                ) as proc:
                    await proc.wait()
                # any nonzero code is a failure, including a kill by a signal
                if proc.returncode != 0:
                    msg = f"qsiprep failed with {proc.returncode=}"
                    raise RuntimeError(msg)
                qsiprep_ok = True
                qsiprep_helpers.append_log(log, "qsiprep finished")
                if self.boilerplate_only:
                    return

                eddy_args = qsiprep_helpers.eddy_quad_args(
                    work_dir, outdir=tmpd_out / "eddyqc"
                )
                qsiprep_helpers.append_log(
                    log, f"eddy_quad command: {shlex.join(eddy_args)}"
                )
                async with utils.subprocess_manager(
                    log=tmpd_out / f"eddyqc_rank-{self.RANK}.log", args=eddy_args
                ) as proc:
                    await proc.wait()
                if proc.returncode != 0:
                    # the session is still archived, without eddyqc but with its log
                    if (eddyqc := tmpd_out / "eddyqc").exists():
                        shutil.rmtree(eddyqc)
                    msg = f"eddyqc failed with {proc.returncode=}"
                    raise RuntimeError(msg)
            finally:
                # runs on success, failure and timeout, before the work dir goes
                self._keep_audit_files(work_dir, qsiprep_dir, tmpd_out, qsiprep_ok, log)
                self._work_dir = None

    def _keep_audit_files(
        self,
        work_dir: Path,
        qsiprep_dir: Path,
        tmpd_out: Path,
        qsiprep_ok: bool,
        log: Path,
    ) -> None:
        # On success, the audit files go into the outputs, which are archived.
        # Otherwise they go to FAILURE_LOG_DST/<session>/audit/ (the folder that
        # archive() fills with the failed session's logs), and qsiprep's output
        # folder is then removed so that archive() detects the failure.
        # Nothing here may raise.
        try:
            if qsiprep_ok:
                dst = tmpd_out / "audit"
            else:
                dst = utils.FAILURE_LOG_DST / self.outs[self.RANK].stem / "audit"
            n_copied = qsiprep_helpers.copy_audit_set(work_dir, qsiprep_dir, dst)
            qsiprep_helpers.append_log(log, f"copied {n_copied} audit files to {dst}")
        except Exception:
            logging.exception("Could not copy the audit files")

        if qsiprep_ok and self.keep_work_dir and not self.boilerplate_only:
            try:
                size = qsiprep_helpers.tree_size(work_dir)
                qsiprep_helpers.move_tree_contents(work_dir, tmpd_out / "work")
                qsiprep_helpers.append_log(
                    log, f"moved the work dir ({size / 1e9:.1f} GB) to <out>/work"
                )
            except Exception:
                logging.exception("Could not keep the work dir")

        if not qsiprep_ok and qsiprep_dir.exists():
            try:
                shutil.rmtree(qsiprep_dir)
            except Exception:
                logging.exception(f"Could not remove {qsiprep_dir}")

    def _write_log_header(self, log: Path) -> None:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        qsiprep_version = qsiprep_helpers.installed_version(
            QSIPREP_BIN.parent, "qsiprep"
        )
        settings = {
            "output_spaces": self.output_spaces,
            "hmc_method": self.hmc_method,
            "unringing_method": self.unringing_method,
            "denoise_method": self.denoise_method,
            "sdc_anat_reference": self.sdc_anat_reference,
            "n_workers": self.n_workers,
            "omp_nthreads": self.omp_nthreads,
            "mem_mb": self.mem_mb,
            "keep_work_dir": self.keep_work_dir,
            "boilerplate_only": self.boilerplate_only,
        }
        qsiprep_helpers.append_log(
            log,
            f"start {now} host={socket.gethostname()} rank={self.RANK} "
            f"usize={self.USIZE} job_id={self.job_id}",
            *(f"{key}={value}" for key, value in sorted(self.provenance.items())),
            f"qsiprep={qsiprep_version}",
            " ".join(f"{key}={value}" for key, value in settings.items()),
            f"eddy_params={_file_summary(self.eddy_params)}",
            f"denoise_config={_file_summary(self.denoise_config)}",
            *self._stage_notes,
        )

    async def _sample_resources(self, log: Path, tmpd_in: Path, tmpd_out: Path) -> None:
        try:
            while True:
                dirs = {"staged": tmpd_in, "work": self._work_dir, "out": tmpd_out}
                qsiprep_helpers.append_log(log, qsiprep_helpers.resource_line(dirs))
                await asyncio.sleep(self.resource_log_interval_s)
        except asyncio.CancelledError:
            raise
        except Exception:
            logging.exception("Resource sampling stopped")
