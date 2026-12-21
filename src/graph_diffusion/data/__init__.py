"""
graph_diffusion.data
====================

Data loading, dataset definitions, and graph transforms for aerodynamic
boundary mesh generation.
"""

from graph_diffusion.data.airfoil_normal import (
    AirfoilNormalOffsetDataset,
    build_airfoil_sampling_template,
    naca0012_template,
    project_airfoil_to_normal_offset,
    reconstruct_airfoil_from_normal_offset,
)
from graph_diffusion.data.base_dataset import BaseGraphDataset
from graph_diffusion.data.dataloader import GraphDataLoader
from graph_diffusion.data.pOnEllipse import (
    DatasetDownloader,
    DatasetUrl,
    pOnEllipseDataset,
)
from graph_diffusion.data.pOnEllipseConditional import pOnEllipseConditionalDataset
from graph_diffusion.data.transforms import (
    AddSelfLoops,
    BaseTransform,
    Compose,
    ComputeAngularEdgeFeatures,
    ComputeArcLengthEdgeFeatures,
    KNNGraph,
    NormalizeNodeFeatures,
)

__all__ = [
    "AirfoilNormalOffsetDataset",
    "BaseGraphDataset",
    "GraphDataLoader",
    "DatasetUrl",
    "DatasetDownloader",
    "build_airfoil_sampling_template",
    "naca0012_template",
    "pOnEllipseDataset",
    "pOnEllipseConditionalDataset",
    "project_airfoil_to_normal_offset",
    "reconstruct_airfoil_from_normal_offset",
    "BaseTransform",
    "NormalizeNodeFeatures",
    "AddSelfLoops",
    "KNNGraph",
    "Compose",
    "ComputeAngularEdgeFeatures",
    "ComputeArcLengthEdgeFeatures",
]
