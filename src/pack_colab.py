"""Pack what Colab needs into data/colab/marketwizard_colab.zip. Upload it to your own Drive only.

It holds src/, the 2017-2023 price grid and the small model's results. Never 2024 or later.
"""
import zipfile

import pandas as pd

from make_examples import EVENTS
from state import GRID, ROOT, load_grid


def main():
    assert load_grid()["sessions"].max() < pd.Timestamp("2024-01-01"), "locked years must not leave this laptop"
    out = ROOT / "data" / "colab" / "marketwizard_colab.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    files = [*sorted((ROOT / "src").glob("*.py")), *sorted(p for p in GRID.iterdir() if p.is_file()),
             EVENTS / "read_predictions.parquet", EVENTS / "read.parquet"]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT))
    print(f"{out}  {out.stat().st_size / 1e6:.0f} MB, {len(files)} files")


if __name__ == "__main__":
    main()
