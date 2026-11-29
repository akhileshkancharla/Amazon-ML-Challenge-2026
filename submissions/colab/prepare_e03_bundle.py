"""Create the minimal input archive consumed by e03_residual_runner.ipynb."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def files(repo: Path) -> list[tuple[Path, str]]:
    root = repo.parent
    selected: list[tuple[Path, str]] = []
    directories = [
        (repo / "src", "submissions/src"),
        (repo / "colab", "submissions/colab"),
        (repo / "artifacts" / "e03_all_weak_test", "submissions/artifacts/e03_all_weak_test"),
        (root / "student_resource" / "dataset" / "test", "student_resource/dataset/test"),
    ]
    for directory, prefix in directories:
        for path in sorted(directory.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and not path.name.endswith((".pyc", ".tmp")):
                selected.append((path, f"{prefix}/{path.relative_to(directory).as_posix()}"))
    individual = [
        (repo / "trained" / "e03_validation_model.txt", "submissions/trained/e03_validation_model.txt"),
        (repo / "requirements.lock", "submissions/requirements.lock"),
        (repo / "pyproject.toml", "submissions/pyproject.toml"),
        (repo / "artifacts" / "e03_delta_full" / "delta_0.tsv", "submissions/artifacts/e03_delta_full/delta_0.tsv"),
        (repo / "artifacts" / "e03_delta_full" / "delta_0.identity.json", "submissions/artifacts/e03_delta_full/delta_0.identity.json"),
        (repo / "artifacts" / "e03_delta_full" / "delta_1.tsv", "submissions/artifacts/e03_delta_full/delta_1.tsv"),
        (repo / "artifacts" / "e03_delta_full" / "delta_1.identity.json", "submissions/artifacts/e03_delta_full/delta_1.identity.json"),
    ]
    selected.extend(individual)
    missing = [str(path) for path, _ in selected if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing bundle inputs: {missing}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, default=Path("artifacts/colab/e03_colab_input.zip"))
    arguments = parser.parse_args()
    repo = arguments.repo.resolve()
    output = arguments.out if arguments.out.is_absolute() else repo / arguments.out
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".zip.tmp")
    manifest = []
    selected = files(repo)
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for index, (path, archive_name) in enumerate(selected, 1):
            print(f"[{index}/{len(selected)}] {archive_name}", flush=True)
            archive.write(path, arcname=f"amazon_ml_2026/{archive_name}")
            manifest.append({"path": archive_name, "bytes": path.stat().st_size, "sha256": sha256(path)})
        archive.writestr(
            "amazon_ml_2026/bundle_manifest.json",
            json.dumps({"files": manifest}, indent=2),
        )
    temporary.replace(output)
    result = {"archive": str(output), "bytes": output.stat().st_size, "sha256": sha256(output), "files": len(manifest)}
    output.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
