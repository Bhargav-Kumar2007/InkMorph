from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


MANIFEST_VERSION = 1


def update_import_manifest(processed_dir: Path, records: list[dict], analyses: list[dict] | None = None) -> Path:
    metadata_dir = processed_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = metadata_dir / "import_manifest.json"

    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {"version": MANIFEST_VERSION, "imports": []}
    else:
        data = {"version": MANIFEST_VERSION, "imports": []}

    imports = data.setdefault("imports", [])
    known_hashes = {item.get("sha256") for item in imports}
    for record in records:
        if record.get("sha256") not in known_hashes:
            imports.append({
                **record,
                "imported_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            known_hashes.add(record.get("sha256"))

    data["version"] = MANIFEST_VERSION
    data["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
    saved_analyses = data.setdefault("analyses", {})
    for item in (analyses or []):
        saved_analyses[item["filename"]] = item

    manifest_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path
