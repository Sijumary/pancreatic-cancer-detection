"""Tumor slice segmentation Dataset subclassing the unified `CTSegmentationDataset`."""

from __future__ import annotations

from training.dataset import CTSegmentationDataset


class TumorDataset(CTSegmentationDataset):
    """Dataset for pancreatic tumor mass segmentation (`label == 2`)."""

    pass
