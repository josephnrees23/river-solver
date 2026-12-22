"""Vectorized CFR+ for a heads-up river subgame.

Every action node stores regrets for *all* of a player's hands at once, so one
tree traversal updates the whole range. Utilities are zero-sum: half the
starting pot is treated as each player's own money.
"""
import numpy as np

from .cards import evaluate7, parse_board, parse_range
from .tree import BetConfig, build_tree


class RiverSolver:
    def __init__(self, pot, stack, cfg, w0, w1, showdown, compat, hands0=None, hands1=None):
        """
        w0, w1:    range weights, shape (n0,), (n1,)
        showdown:  (n0, n1) matrix, +1 if OOP hand beats IP hand, -1 if loses, 0 tie
        compat:    (n0, n1) matrix, 1 if the two hands share no card (else 0)
        """
        self.pot = float(pot)
        self.stack = float(stack)
        self.cfg = cfg or BetConfig()
        self.root, self.action_nodes = build_tree(self.pot, self.stack, self.cfg)
        self.w0 = np.asarray(w0, dtype=float) / np.sum(w0)
        self.w1 = np.asarray(w1, dtype=float) / np.sum(w1)
        self.n = (len(self.w0), len(self.w1))
        self.V = np.asarray(compat, dtype=float)
        self.M = self.V * np.asarray(showdown, dtype=float)
        self.hands = (hands0, hands1)
        self.regret = {nd.id: np.zeros((len(nd.actions), self.n[nd.player])) for nd in self.action_nodes}
        self.strat_sum = {nd.id: np.zeros((len(nd.actions), self.n[nd.player])) for nd in self.action_nodes}
        self.iterations = 0

    @classmethod
    def from_board(cls, board, oop_range, ip_range, pot, stack, cfg=None):
        board = parse_board(board) if isinstance(board, str) else list(board)
        r0 = parse_range(oop_range, board) if isinstance(oop_range, str) else oop_range
        r1 = parse_range(ip_range, board) if isinstance(ip_range, str) else ip_range
        hands0, hands1 = list(r0), list(r1)
        rank0 = np.array([evaluate7(board + list(h)) for h in hands0])
        rank1 = np.array([evaluate7(board + list(h)) for h in hands1])
        inc0 = np.zeros((len(hands0), 52))
        inc1 = np.zeros((len(hands1), 52))
        for i, (a, b) in enumerate(hands0):
            inc0[i, a] = inc0[i, b] = 1
        for j, (a, b) in enumerate(hands1):
            inc1[j, a] = inc1[j, b] = 1
        compat = (inc0 @ inc1.T) == 0
        showdown = np.sign(rank0[:, None] - rank1[None, :])
        w0 = np.array([r0[h] for h in hands0])
        w1 = np.array([r1[h] for h in hands1])
        return cls(pot, stack, cfg, w0, w1, showdown, compat, hands0, hands1)

    # ------------------------------------------------------------------ CFR+
    def _strategy(self, node):
        pos = np.maximum(self.regret[node.id], 0.0)
        tot = pos.sum(axis=0)
        strat = np.full(pos.shape, 1.0 / len(node.actions))
        ok = tot > 0
        strat[:, ok] = pos[:, ok] / tot[ok]
        return strat

    def average_strategy(self, node):
        s = self.strat_sum[node.id]
        tot = s.sum(axis=0)
        avg = np.full(s.shape, 1.0 / len(node.actions))
        ok = tot > 0
        avg[:, ok] = s[:, ok] / tot[ok]
        return avg

    def _terminal(self, node, r0, r1):
        """Counterfactual values (u0, u1) at a showdown or fold node."""
        if node.kind == "showdown":
            amt = self.pot / 2 + node.contrib[0]
            return amt * (self.M @ r1), -amt * (self.M.T @ r0)
        f = node.player  # who folded
        amt = self.pot / 2 + node.contrib[f]
        if f == 1:
            return amt * (self.V @ r1), -amt * (self.V.T @ r0)
        return -amt * (self.V @ r1), amt * (self.V.T @ r0)

    def _cfr(self, node, r0, r1, t):
        if node.kind != "action":
            return self._terminal(node, r0, r1)
        p = node.player
        strat = self._strategy(node)
        reach_p = r0 if p == 0 else r1
        self.strat_sum[node.id] += t * reach_p * strat  # linear averaging

        n_actions = len(node.actions)
        child_p = np.empty((n_actions, self.n[p]))
        opp_total = np.zeros(self.n[1 - p])
        for a, child in enumerate(node.children):
            if p == 0:
                u0, u1 = self._cfr(child, r0 * strat[a], r1, t)
                child_p[a], opp_total = u0, opp_total + u1
            else:
                u0, u1 = self._cfr(child, r0, r1 * strat[a], t)
                child_p[a], opp_total = u1, opp_total + u0
        node_p = (strat * child_p).sum(axis=0)
        reg = self.regret[node.id]
        reg += child_p - node_p
        np.maximum(reg, 0.0, out=reg)  # the "+" in CFR+
        return (node_p, opp_total) if p == 0 else (opp_total, node_p)

    def solve(self, iterations, log_every=50):
        """Run CFR+ and return a list of (iteration, exploitability % of pot)."""
        history = []
        for _ in range(iterations):
            self.iterations += 1
            self._cfr(self.root, self.w0, self.w1, self.iterations)
            if log_every and self.iterations % log_every == 0:
                history.append((self.iterations, self.exploitability_pct()))
        return history

    # --------------------------------------------------------- exploitability
    def _best_response(self, node, p, opp_reach):
        if node.kind != "action":
            if node.kind == "showdown":
                amt = self.pot / 2 + node.contrib[0]
                return amt * (self.M @ opp_reach) if p == 0 else -amt * (self.M.T @ opp_reach)
            f = node.player
            amt = self.pot / 2 + node.contrib[f]
            sign = 1.0 if f != p else -1.0
            return sign * amt * ((self.V @ opp_reach) if p == 0 else (self.V.T @ opp_reach))
        if node.player == p:
            vals = [self._best_response(c, p, opp_reach) for c in node.children]
            return np.max(vals, axis=0)
        avg = self.average_strategy(node)
        return sum(self._best_response(c, p, opp_reach * avg[a]) for a, c in enumerate(node.children))

    def exploitability(self):
        """Average best-response gain per player against the average strategy, in chips."""
        v0 = self.w0 @ self._best_response(self.root, 0, self.w1)
        v1 = self.w1 @ self._best_response(self.root, 1, self.w0)
        return (v0 + v1) / 2

    def exploitability_pct(self):
        return 100.0 * self.exploitability() / self.pot

    # ---------------------------------------------------------------- reports
    def report(self, max_depth=3):
        """Range-wide action frequencies of the average strategy."""
        lines = []

        def walk(node, r0, r1, depth, path):
            if node.kind != "action" or depth > max_depth:
                return
            p = node.player
            avg = self.average_strategy(node)
            reach = r0 if p == 0 else r1
            total = reach.sum()
            if total <= 0:
                return
            freqs = (avg * reach).sum(axis=1) / total
            who = "OOP" if p == 0 else "IP"
            where = " > ".join(path) if path else "start"
            acts = ", ".join(f"{a} {100 * q:.0f}%" for a, q in zip(node.actions, freqs))
            lines.append(f"{who} ({where}): {acts}")
            for a, child in enumerate(node.children):
                if p == 0:
                    walk(child, r0 * avg[a], r1, depth + 1, path + [node.actions[a]])
                else:
                    walk(child, r0, r1 * avg[a], depth + 1, path + [node.actions[a]])

        walk(self.root, self.w0, self.w1, 1, [])
        return lines
