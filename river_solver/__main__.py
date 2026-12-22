"""Command line interface: ``python -m river_solver --board ... --oop ... --ip ...``"""
import argparse

from .solver import RiverSolver
from .tree import BetConfig


def _floats(text):
    return tuple(float(x) for x in text.split(",") if x.strip())


def main():
    ap = argparse.ArgumentParser(description="Solve a heads-up poker river subgame with CFR+.")
    ap.add_argument("--board", required=True, help='five cards, e.g. "Ks Qs 2h 7d 3c"')
    ap.add_argument("--oop", required=True, help='out-of-position range, e.g. "AA,KK,AKs:0.5"')
    ap.add_argument("--ip", required=True, help="in-position range")
    ap.add_argument("--pot", type=float, default=100.0)
    ap.add_argument("--stack", type=float, default=300.0, help="effective stack behind")
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--oop-bets", default="0.5,1.0", help="bet sizes as pot fractions")
    ap.add_argument("--ip-bets", default="0.5,1.0")
    ap.add_argument("--raises", default="1.0", help="raise sizes as fractions of the pot after calling")
    ap.add_argument("--max-raises", type=int, default=1)
    ap.add_argument("--allin", action="store_true", help="always offer all-in")
    ap.add_argument("--report-depth", type=int, default=3)
    ap.add_argument("--plot", help="save an exploitability-vs-iteration plot to this path")
    args = ap.parse_args()

    cfg = BetConfig(_floats(args.oop_bets), _floats(args.ip_bets), _floats(args.raises), args.max_raises, args.allin)
    solver = RiverSolver.from_board(args.board, args.oop, args.ip, args.pot, args.stack, cfg)
    print(f"OOP combos: {solver.n[0]}, IP combos: {solver.n[1]}, tree nodes: {len(solver.action_nodes)}")
    history = solver.solve(args.iterations, log_every=max(1, args.iterations // 10))
    for it, expl in history:
        print(f"iteration {it:>6}: exploitability {expl:.3f}% of pot")
    print()
    for line in solver.report(args.report_depth):
        print(line)

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        its = [h[0] for h in history]
        ex = [h[1] for h in history]
        plt.figure(figsize=(6, 4))
        plt.plot(its, ex, marker="o")
        plt.yscale("log")
        plt.xlabel("CFR+ iterations")
        plt.ylabel("exploitability (% of pot)")
        plt.title("Convergence")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(args.plot, dpi=150)
        print(f"\nsaved plot to {args.plot}")


if __name__ == "__main__":
    main()
