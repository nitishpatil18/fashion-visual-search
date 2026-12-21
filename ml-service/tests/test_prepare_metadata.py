import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from prepare_metadata import clean  # noqa: E402


def test_drops_rows_without_an_image_and_adds_img_path(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for i in (1, 3):
        (img_dir / f"{i}.jpg").write_bytes(b"x")
    styles = pd.DataFrame({"id": [1, 2, 3], "articleType": ["Shirts", "Jeans", "Watches"]})

    out = clean(styles, img_dir)

    assert out["id"].tolist() == [1, 3]                     # row 2 has no image
    assert out["img_path"].tolist() == ["images/1.jpg", "images/3.jpg"]
    assert out.index.tolist() == [0, 1]                      # index is reset


def test_keeps_original_order(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for i in (5, 2, 9):
        (img_dir / f"{i}.jpg").write_bytes(b"x")
    styles = pd.DataFrame({"id": [9, 5, 2]})
    assert clean(styles, img_dir)["id"].tolist() == [9, 5, 2]
