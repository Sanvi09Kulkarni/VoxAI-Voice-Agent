from pathlib import Path

OUTPUT_DIR = Path("output").resolve()


def safe_path(filename: str) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    p = (OUTPUT_DIR / filename).resolve()
    if not p.is_relative_to(OUTPUT_DIR):
        raise ValueError(f"Blocked path outside output/: {filename}")
    return p
