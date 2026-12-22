"""Betting tree for a heads-up river subgame.

Player 0 is out of position (OOP) and acts first, player 1 is in position (IP).
Chip amounts are measured in whatever unit ``pot`` uses; ``stack`` is the
effective stack each player has behind at the start of the river.
"""
from dataclasses import dataclass, field


@dataclass(eq=False)
class Node:
    kind: str  # "action", "fold" or "showdown"
    player: int = -1  # acting player ("action") or the player who folded ("fold")
    contrib: tuple = (0.0, 0.0)  # chips each player has put in on the river
    actions: list = field(default_factory=list)
    children: list = field(default_factory=list)
    id: int = -1


@dataclass
class BetConfig:
    oop_bets: tuple = (0.5, 1.0)  # bet sizes as a fraction of the pot
    ip_bets: tuple = (0.5, 1.0)
    raises: tuple = (1.0,)  # raise sizes as a fraction of the pot after calling
    max_raises: int = 1
    allin: bool = False  # always offer an all-in option too


def _fmt(x):
    return f"{x:.1f}".rstrip("0").rstrip(".")


def _targets(fracs, opp, pot, stack, allin):
    """Total river contributions the acting player can move to."""
    out = [min(opp + f * (pot + 2 * opp), stack) for f in fracs]
    if allin:
        out.append(stack)
    return sorted({round(t, 6) for t in out if t > opp + 1e-9})


def build_tree(pot, stack, cfg=None):
    """Return ``(root, action_nodes)``. Action nodes get consecutive ids."""
    cfg = cfg or BetConfig()
    action_nodes = []

    def make_action(player, contrib):
        node = Node("action", player, contrib)
        node.id = len(action_nodes)
        action_nodes.append(node)
        return node

    def showdown(contrib):
        return Node("showdown", -1, contrib)

    def fold(player, contrib):
        return Node("fold", player, contrib)

    def add(node, label, child):
        node.actions.append(label)
        node.children.append(child)

    def build(contrib, player, facing, n_raises):
        node = make_action(player, contrib)
        me, opp = contrib[player], contrib[1 - player]
        if facing:
            add(node, "fold", fold(player, contrib))
            called = list(contrib)
            called[player] = opp
            add(node, "call", showdown(tuple(called)))
            if n_raises < cfg.max_raises and opp < stack - 1e-9:
                for target in _targets(cfg.raises, opp, pot, stack, cfg.allin):
                    new = list(contrib)
                    new[player] = target
                    label = f"raise to {_fmt(target)}" + (" (all-in)" if target >= stack - 1e-9 else "")
                    add(node, label, build(tuple(new), 1 - player, True, n_raises + 1))
        else:
            if player == 0:
                add(node, "check", build(contrib, 1, False, 0))
            else:
                add(node, "check", showdown(contrib))
            fracs = cfg.oop_bets if player == 0 else cfg.ip_bets
            if me < stack - 1e-9:
                for target in _targets(fracs, opp, pot, stack, cfg.allin):
                    new = list(contrib)
                    new[player] = target
                    label = f"bet {_fmt(target - me)}" + (" (all-in)" if target >= stack - 1e-9 else "")
                    add(node, label, build(tuple(new), 1 - player, True, 0))
        return node

    root = build((0.0, 0.0), 0, False, 0)
    return root, action_nodes
