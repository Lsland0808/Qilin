import numpy as np
import pandas as pd
from PIL import Image
from extract_visual import shard
from validate_visual import cosine, validate


class Mock:
    def encode(self, images):
        return np.eye(len(images), 3584, dtype=np.float16)


def test_shard(tmp_path):
    image = tmp_path / "ok.png"
    Image.new("RGB", (64, 64)).save(image)
    corrupt = tmp_path / "bad.png"
    corrupt.write_text("bad")
    part = pd.DataFrame(
        dict(note_idx=[1, 2, 3, 4], path=[image, "", corrupt, tmp_path / "absent"])
    )
    f = tmp_path / "cache.npz"
    x, s = shard(f, part, Mock())
    assert s.tolist() == ["ok", "empty", "decode", "missing"]
    assert validate(x, s).sum() == 1 and cosine(x[:1], x[:1]) == 1
    assert np.array_equal(x, shard(f, part, None)[0])
    with np.testing.assert_raises(ValueError):
        shard(f, part.iloc[::-1], None)
