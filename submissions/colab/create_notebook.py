"""Generate the Colab handoff notebook with the Python standard library."""
import json
from pathlib import Path


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def main() -> None:
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"name": "E03 Residual Runner", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": [
        markdown(
            """# Amazon ML Challenge 2026 — E03 residual inference

This notebook rebuilds the two large SQLite indexes on the Colab VM's local SSD, resumes two inference shards, checkpoints them to Google Drive every five minutes, and writes `e03_delta_results.zip` to Drive.

Before running:

1. Select **Runtime → Change runtime type → High-RAM → CPU**. A GPU does not accelerate this SQLite workload.
2. Upload `e03_colab_input.zip` to `My Drive/amazon_ml_2026/`.
3. Run every cell in order. Keep the final cell running. If the runtime is replaced, rerun the notebook; completed shard rows are restored from Drive.
"""
        ),
        markdown("## 1. Mount Google Drive"),
        code(
            """from google.colab import drive
drive.mount('/content/drive')"""
        ),
        markdown("## 2. Copy and extract the prepared input bundle"),
        code(
            """from pathlib import Path
import shutil
import zipfile

drive_root = Path('/content/drive/MyDrive/amazon_ml_2026')
input_archive = drive_root / 'e03_colab_input.zip'
local_archive = Path('/content/e03_colab_input.zip')
workspace = Path('/content/amazon_ml_2026')

if not input_archive.exists():
    raise FileNotFoundError(f'Upload the prepared archive to {input_archive}')

shutil.copy2(input_archive, local_archive)
with zipfile.ZipFile(local_archive) as archive:
    archive.extractall('/content')

repo = workspace / 'submissions'
assert (repo / 'src/ber/e03_delta_worker.py').exists()
assert (workspace / 'student_resource/dataset/test/test_source2.tsv').exists()
print(f'Workspace ready: {repo}')"""
        ),
        markdown("## 3. Install the locked dependencies"),
        code(
            """%cd /content/amazon_ml_2026/submissions
!python -m pip install -q --upgrade pip
!python -m pip install -q -r requirements.lock"""
        ),
        markdown("## 4. Verify RAM and local disk"),
        code(
            """import os
import shutil

memory_gib = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024**3
disk = shutil.disk_usage('/content')
print(f'RAM: {memory_gib:.1f} GiB')
print(f'Free local disk: {disk.free / 1024**3:.1f} GiB')
if disk.free < 28 * 1024**3:
    raise RuntimeError('Select a runtime with at least 28 GiB of free local disk')
if memory_gib < 12:
    raise RuntimeError('Select a High-RAM runtime before continuing')"""
        ),
        markdown(
            """## 5. Build indexes and run both inference shards

This is the long-running cell. Index construction and inference may take several hours. Progress is saved under `My Drive/amazon_ml_2026/e03_checkpoints/`."""
        ),
        code(
            """!python colab/run_e03_colab.py \\
  --repo /content/amazon_ml_2026/submissions \\
  --drive-checkpoints /content/drive/MyDrive/amazon_ml_2026/e03_checkpoints \\
  --checkpoint-seconds 300"""
        ),
        markdown("## 6. Confirm the exported result"),
        code(
            """from pathlib import Path

result = Path('/content/drive/MyDrive/amazon_ml_2026/e03_delta_results.zip')
if not result.exists():
    raise FileNotFoundError('The inference cell has not completed successfully')
print(f'Result ready: {result}')
print(f'Size: {result.stat().st_size / 1024**2:.1f} MiB')"""
        ),
    ]}
    output = Path(__file__).with_name("e03_residual_runner.ipynb")
    output.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
