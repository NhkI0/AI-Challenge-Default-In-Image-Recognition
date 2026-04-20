import numpy as np

from itermask2d.evaluation.metrics import image_auroc, pixel_auroc


def test_image_auroc_perfect_separation():
    scores = np.array([0.1, 0.2, 0.9, 0.95])
    labels = np.array([0, 0, 1, 1])
    assert image_auroc(scores, labels) == 1.0


def test_image_auroc_inverted():
    scores = np.array([0.9, 0.95, 0.1, 0.2])
    labels = np.array([0, 0, 1, 1])
    assert image_auroc(scores, labels) == 0.0


def test_pixel_auroc_perfect():
    hm = np.array([[[0.0, 0.9], [0.0, 0.8]]])
    gt = np.array([[[0, 1], [0, 1]]])
    assert pixel_auroc(hm, gt) == 1.0
