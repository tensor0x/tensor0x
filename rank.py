"""Measure low-rank reconstructions of the 1,024 by 1,024 disc in cover.svg."""

import base64
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RANKS = (1, 4, 16, 64)


def matrix():
    cover = ElementTree.parse(ROOT / "cover.svg")
    disc = cover.find(".//*[@id='cd']/{*}image")
    uri = disc.attrib["{http://www.w3.org/1999/xlink}href"]
    with Image.open(BytesIO(base64.b64decode(uri.split(",")[1]))) as image:
        gray = np.asarray(image.convert("L"), dtype=float) / 255
    # Average non-overlapping blocks before factoring the intensity matrix.
    return gray.reshape(256, 4, 256, 4).mean(axis=(1, 3))


def approximations(x, ranks=RANKS):
    u, s, vh = np.linalg.svd(x, full_matrices=False)
    for k in ranks:
        estimate = (u[:, :k] * s[:k]) @ vh[:k]
        retained = np.sum(s[:k] ** 2) / np.sum(s ** 2)
        yield k, retained, estimate


if __name__ == "__main__":
    x = matrix()
    for k, retained, estimate in approximations(x):
        error = np.linalg.norm(x - estimate) / np.linalg.norm(x)
        print(f"rank {k:2d} | energy {retained:.2%} | relative error {error:.2%}")
