"""A vectorized CFR+ solver for heads-up poker river subgames."""
from .cards import parse_board, parse_card, parse_range, card_str
from .tree import BetConfig, build_tree
from .solver import RiverSolver

__all__ = [
    "BetConfig",
    "RiverSolver",
    "build_tree",
    "card_str",
    "parse_board",
    "parse_card",
    "parse_range",
]
