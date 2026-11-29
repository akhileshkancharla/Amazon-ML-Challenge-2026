"""Build E03 test indexes and run resumable delta inference on Google Colab.

The input archive is intentionally small: it contains the raw test TSVs, code,
model, and precomputed weak-query shards. The large SQLite indexes are rebuilt
on the Colab VM's local SSD. Delta outputs are periodically snapshotted to
Google Drive so a replacement runtime can resume them after rebuilding indexes.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def atomic_copy(source: Path, destination: Path, trim_partial_line: bool = False) -> None:
    """Copy through local and destination temporary files, then replace."""
    if not source.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    local_tmp = source.with_name(source.name + ".snapshot.tmp")
    drive_tmp = destination.with_name(destination.name + ".copying")
    shutil.copyfile(source, local_tmp)
    if trim_partial_line and local_tmp.stat().st_size:
        with local_tmp.open("r+b") as handle:
            handle.seek(0, os.SEEK_END)
            position = handle.tell() - 1
            while position >= 0:
                handle.seek(position)
                if handle.read(1) == b"\n":
                    handle.truncate(position + 1)
                    break
                position -= 1
            if position < 0:
                handle.truncate(0)
    shutil.copyfile(local_tmp, drive_tmp)
    os.replace(drive_tmp, destination)
    local_tmp.unlink(missing_ok=True)


def sync_outputs(local: Path, drive: Path) -> None:
    for shard in (0, 1):
        for suffix in (".identity.json", ".json", ".log", ".err.log"):
            name = f"delta_{shard}{suffix}" if suffix.startswith(".") else f"delta_{shard}{suffix}"
            atomic_copy(local / name, drive / name)
        atomic_copy(local / f"delta_{shard}.tsv", drive / f"delta_{shard}.tsv", True)
    status = {
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sizes": {
            path.name: path.stat().st_size
            for path in local.glob("delta_*.*")
            if path.is_file() and ".snapshot." not in path.name
        },
    }
    temporary = drive / "progress.json.copying"
    temporary.write_text(json.dumps(status, indent=2), encoding="utf-8")
    os.replace(temporary, drive / "progress.json")


def restore_outputs(drive: Path, local: Path) -> None:
    local.mkdir(parents=True, exist_ok=True)
    if not drive.exists():
        return
    for path in drive.glob("delta_*.*"):
        if path.name.endswith(".copying") or path.name == "progress.json":
            continue
        shutil.copyfile(path, local / path.name)


def run_logged(command: list[str], cwd: Path, log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    print("Running:", " ".join(command), flush=True)
    with log.open("a", encoding="utf-8") as output:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            output.write(line)
            output.flush()
        code = process.wait()
    if code:
        tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
        raise RuntimeError(f"Command failed with exit code {code}:\n{tail}")


def ensure_indexes(repo: Path) -> None:
    test_data = repo.parent / "student_resource" / "dataset" / "test"
    blocks = repo / "artifacts" / "e02_test_blocks" / "blocks.sqlite"
    lexical = repo / "artifacts" / "e03_test_slim" / "gallery.sqlite"
    logs = repo / "artifacts" / "colab_logs"
    if not lexical.exists() or not (lexical.parent / "index.json").exists():
        run_logged(
            [sys.executable, "-m", "src.ber.slim_lexical", "--data", str(test_data),
             "--out", "artifacts/e03_test_slim", "--dataset-kind", "test"],
            repo,
            logs / "build_slim_lexical.log",
        )
    if not blocks.exists() or not (blocks.parent / "index.json").exists():
        run_logged(
            [sys.executable, "-m", "src.ber.fast_blocks", "--source", str(test_data),
             "--out", "artifacts/e02_test_blocks", "--dataset-kind", "test"],
            repo,
            logs / "build_fast_blocks.log",
        )


def worker_command(repo: Path, shard: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "src.ber.e03_delta_worker",
        "--sample",
        f"artifacts/e03_all_weak_test/queries_{shard}.tsv",
        "--out",
        f"artifacts/e03_delta_full/delta_{shard}.tsv",
        "--best-max",
        "1.01",
        "--max-tier",
        "2",
        "--numeric-words",
        "2",
        "--numeric-spans",
        "1",
        "--word-operator",
        "AND",
        "--channels",
        "larger_limits,rare_numeric",
        "--max-hours",
        "12",
    ]


def run_workers(repo: Path, drive: Path, checkpoint_seconds: int) -> None:
    local = repo / "artifacts" / "e03_delta_full"
    restore_outputs(drive, local)
    environment = dict(os.environ)
    environment.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })
    processes: list[tuple[int, subprocess.Popen[bytes], object, object]] = []
    for shard in (0, 1):
        stdout = (local / f"delta_{shard}.log").open("a", encoding="utf-8")
        stderr = (local / f"delta_{shard}.err.log").open("a", encoding="utf-8")
        process = subprocess.Popen(
            worker_command(repo, shard), cwd=repo, env=environment, stdout=stdout, stderr=stderr
        )
        processes.append((shard, process, stdout, stderr))
    stop = threading.Event()

    def checkpoint_loop() -> None:
        while not stop.wait(checkpoint_seconds):
            sync_outputs(local, drive)
            print("Checkpointed delta shards to Google Drive", flush=True)

    thread = threading.Thread(target=checkpoint_loop, daemon=True)
    thread.start()
    failures: list[tuple[int, int]] = []
    try:
        for shard, process, _, _ in processes:
            code = process.wait()
            if code:
                failures.append((shard, code))
    finally:
        stop.set()
        thread.join(timeout=5)
        for _, _, stdout, stderr in processes:
            stdout.close()
            stderr.close()
        sync_outputs(local, drive)
    if failures:
        details = []
        for shard, code in failures:
            error_path = local / f"delta_{shard}.err.log"
            tail = "\n".join(error_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
            details.append(f"shard {shard}, exit {code}:\n{tail}")
        raise RuntimeError("\n\n".join(details))


def export_results(repo: Path, drive: Path) -> Path:
    local = repo / "artifacts" / "e03_delta_full"
    required = [local / f"delta_{shard}{suffix}" for shard in (0, 1) for suffix in (".tsv", ".json", ".identity.json")]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing completed outputs: {missing}")
    result = drive.parent / "e03_delta_results.zip"
    temporary = result.with_suffix(".zip.copying")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for path in required:
            archive.write(path, arcname=path.name)
    os.replace(temporary, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("/content/amazon_ml_2026/submissions"))
    parser.add_argument(
        "--drive-checkpoints",
        type=Path,
        default=Path("/content/drive/MyDrive/amazon_ml_2026/e03_checkpoints"),
    )
    parser.add_argument("--checkpoint-seconds", type=int, default=300)
    arguments = parser.parse_args()
    repo = arguments.repo.resolve()
    drive = arguments.drive_checkpoints.resolve()
    if shutil.disk_usage(repo).free < 28 * 1024**3:
        raise RuntimeError("At least 28 GiB of free Colab-local disk is required")
    drive.mkdir(parents=True, exist_ok=True)
    ensure_indexes(repo)
    run_workers(repo, drive, arguments.checkpoint_seconds)
    result = export_results(repo, drive)
    print(f"Completed. Download from Google Drive: {result}", flush=True)


if __name__ == "__main__":
    main()
