from __future__ import annotations

import hashlib
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class ImportRecord:
    source_path: str
    stored_path: str
    filename: str
    sha256: str
    file_size_bytes: int
    status: str

    def to_dict(self) -> dict:
        return asdict(self)


def validate_image(path: Path) -> tuple[bool, str]:
    """Check extension and whether Pillow can decode the image."""
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False, f"Unsupported file type: {path.suffix or '(no extension)'}"

    try:
        with Image.open(path) as image:
            image.verify()
    except Exception as exc:
        return False, f"Cannot read image: {exc}"

    return True, "OK"


def load_rgb(path: Path) -> Image.Image:
    """Load an image as RGB while respecting its EXIF orientation."""
    with Image.open(path) as image:
        oriented = ImageOps.exif_transpose(image)
        return oriented.convert("RGB").copy()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_destination(raw_dir: Path, filename: str, digest: str) -> Path:
    """Avoid overwriting existing files; reuse an identical existing file."""
    candidate = raw_dir / filename
    if not candidate.exists():
        return candidate

    try:
        if sha256_file(candidate) == digest:
            return candidate
    except OSError:
        pass

    stem, suffix = Path(filename).stem, Path(filename).suffix
    counter = 2
    while True:
        candidate = raw_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        try:
            if sha256_file(candidate) == digest:
                return candidate
        except OSError:
            pass
        counter += 1


def import_original(source: Path, raw_dir: Path) -> ImportRecord:
    """Copy an unchanged original into raw_dir without overwriting anything."""
    source = source.expanduser().resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)

    valid, reason = validate_image(source)
    if not valid:
        raise ValueError(f"{source.name}: {reason}")

    digest = sha256_file(source)
    destination = _unique_destination(raw_dir, source.name, digest)

    if destination.exists():
        status = "already_imported"
    else:
        shutil.copy2(source, destination)
        status = "imported"

    return ImportRecord(
        source_path=str(source),
        stored_path=str(destination.resolve()),
        filename=destination.name,
        sha256=digest,
        file_size_bytes=destination.stat().st_size,
        status=status,
    )


def import_many(paths: Iterable[Path], raw_dir: Path) -> tuple[list[ImportRecord], list[tuple[Path, str]]]:
    records: list[ImportRecord] = []
    errors: list[tuple[Path, str]] = []

    for path in paths:
        try:
            records.append(import_original(Path(path), raw_dir))
        except Exception as exc:
            errors.append((Path(path), str(exc)))

    return records, errors
