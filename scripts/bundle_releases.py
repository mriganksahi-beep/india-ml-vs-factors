"""Pack the downloaded release PDFs into zip files of at most ~9 MB each.

So the whole set can be copied off Google Drive in a few files (a Drive
connector reads files up to 10 MB) and the parser can be re-run anywhere with
`python scripts/probe_index_releases.py --parse-only`.

Output: data/interim/releases/bundles/releases_NN.zip
"""
import zipfile

from imvf.config import load_config, repo_path

LIMIT = 9_000_000


def main() -> None:
    rel = repo_path(load_config()["paths"]["interim"]) / "releases"
    out = rel / "bundles"
    out.mkdir(exist_ok=True)
    for old in out.glob("releases_*.zip"):
        old.unlink()
    part, size, zf = 0, 0, None
    files = sorted((rel / "pdf").glob("*.pdf"))
    for f in files:
        n = f.stat().st_size
        if zf is None or size + n > LIMIT:
            if zf:
                zf.close()
            part += 1
            zf = zipfile.ZipFile(out / f"releases_{part:02d}.zip", "w", zipfile.ZIP_DEFLATED)
            size = 0
        zf.write(f, f.name)
        size += n
    if zf:
        zf.close()
    print(f"{len(files)} PDFs in {part} bundles under {out}")


if __name__ == "__main__":
    main()
