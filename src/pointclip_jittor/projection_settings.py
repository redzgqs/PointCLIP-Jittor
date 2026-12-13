"""Projection resolution, camera distance and view weights from PointCLIP Table 1."""
from typing import NamedTuple, Tuple


class ProjectionSetting(NamedTuple):
    resolution: int
    distance: float
    weights: Tuple[int, ...]


TABLE1 = {
    "modelnet10": ProjectionSetting(100, 1.7, (2, 5, 7, 10, 5, 6)),
    "modelnet40": ProjectionSetting(121, 1.6, (3, 9, 5, 4, 5, 4)),
    "scanobjectnn": ProjectionSetting(196, 1.8, (3, 10, 7, 4, 1, 0)),
}
