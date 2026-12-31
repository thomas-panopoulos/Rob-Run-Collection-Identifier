"""Shared data models, aliases, and application-specific exceptions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np


CatalogSize: TypeAlias = tuple[int, int]
ImageRect: TypeAlias = tuple[int, int, int, int]
InventoryBox: TypeAlias = ImageRect


class ClassificationError(Exception):
    """Invalid image, catalog, or inventory geometry."""


class SyncError(Exception):
    """A safe, user-displayable synchronization error."""


@dataclass(frozen=True)
class Template:
    slug: str
    name: str
    icon: str
    width_cells: int
    height_cells: int
    color: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True)
class ItemMatch:
    slug: str
    name: str
    icon: str
    column: int
    row: int
    width_cells: int
    height_cells: int
    confidence: float
    ambiguous: bool


@dataclass(frozen=True)
class PreparedTemplate:
    """Precomputed masked correlation statistics for a template variant."""

    centred: np.ndarray
    weight: np.ndarray
    count: float
    energy: float


@dataclass(frozen=True)
class TemplateVariant:
    gray: np.ndarray
    mask: np.ndarray
    color: np.ndarray
    prepared: PreparedTemplate


CoarseTemplate: TypeAlias = tuple[tuple[int, int], PreparedTemplate]
TemplateCandidate: TypeAlias = tuple[float, Template, ImageRect]


@dataclass(frozen=True)
class PreparedItem:
    template: Template
    variants: tuple[TemplateVariant, ...]
    coarse: tuple[CoarseTemplate, ...]
    max_width: int
    max_height: int


TemplateGroups: TypeAlias = dict[CatalogSize, list[Template]]
FeatureBankCache: TypeAlias = tuple[TemplateGroups, list[PreparedItem]]


__all__ = [
    "CatalogSize",
    "ClassificationError",
    "CoarseTemplate",
    "FeatureBankCache",
    "ImageRect",
    "InventoryBox",
    "ItemMatch",
    "PreparedItem",
    "PreparedTemplate",
    "SyncError",
    "Template",
    "TemplateCandidate",
    "TemplateGroups",
    "TemplateVariant",
]
