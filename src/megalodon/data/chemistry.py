"""Canonical chemical vocabulary and charge bounds shared across LoQI and Megalodon."""

from __future__ import annotations

# Full 17-element vocabulary matching checkpoint atom_classes (h.num_classes=17).
FULL_ATOM_ENCODER: dict[str, int] = {
    "H": 0,
    "B": 1,
    "C": 2,
    "N": 3,
    "O": 4,
    "F": 5,
    "Al": 6,
    "Si": 7,
    "P": 8,
    "S": 9,
    "Cl": 10,
    "As": 11,
    "Br": 12,
    "I": 13,
    "Hg": 14,
    "Bi": 15,
    "Se": 16,
}

FULL_ATOM_DECODER: dict[int, str] = {idx: sym for sym, idx in FULL_ATOM_ENCODER.items()}

# 14-element subset supported by LoQI inference and bundled AIMNet2 wB97M/CPCM weights.
SUPPORTED_ELEMENTS: set[str] = {
    "H",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Si",
    "P",
    "S",
    "Cl",
    "As",
    "Br",
    "I",
    "Se",
}

MIN_FORMAL_CHARGE: int = -2
MAX_FORMAL_CHARGE: int = 3
CHARGE_OFFSET: int = 2
DEFAULT_CHARGES_DICT: dict[int, int] = {
    charge: charge + CHARGE_OFFSET for charge in range(MIN_FORMAL_CHARGE, MAX_FORMAL_CHARGE + 1)
}
