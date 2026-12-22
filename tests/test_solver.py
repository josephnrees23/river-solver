import numpy as np

from river_solver import BetConfig, RiverSolver
from river_solver.cards import evaluate5, parse_cards, parse_range, parse_board


def score(text):
    return evaluate5(parse_cards(text))


def test_hand_category_ordering():
    ordered = [
        "AsKsQsJsTs",  # royal flush
        "9s9h9d9c2s",  # quads
        "KsKhKdQsQh",  # full house
        "As2s5s9sJs",  # flush
        "9c8d7h6s5c",  # straight
        "QcQdQh2s3d",  # trips
        "AcAdKhKs2c",  # two pair
        "AcAd9h5s2c",  # pair
        "AsKd7h4c2s",  # high card
    ]
    scores = [score(h) for h in ordered]
    assert scores == sorted(scores, reverse=True)


def test_wheel_is_lowest_straight_and_ties_ignore_suits():
    assert score("9c8d7h6s5c") > score("As2d3h4s5c") > score("QcQdQh2s3d")
    assert score("AsKd7h4c2s") == score("AhKc7d4s2c")


def test_range_parsing_counts_and_blockers():
    assert len(parse_range("AA")) == 6
    assert len(parse_range("AKs")) == 4
    assert len(parse_range("AKo")) == 12
    assert len(parse_range("AK")) == 16
    assert len(parse_range("TT+")) == 5 * 6
    board = parse_board("As Kd 7h 4c 2s")
    assert len(parse_range("AA", board)) == 3  # the ace of spades is on the board


def test_toy_game_matches_the_analytic_equilibrium():
    """Nuts-or-air vs a bluff catcher, pot 1, bet 1, no raises.

    Theory: OOP always bets the nuts and bluffs half the time with air
    (a third of the betting range is bluffs); IP calls half the time.
    """
    w0, w1 = np.array([0.5, 0.5]), np.array([1.0])
    strength0, strength1 = np.array([3, 1]), np.array([2])
    showdown = np.sign(strength0[:, None] - strength1[None, :])
    cfg = BetConfig(oop_bets=(1.0,), ip_bets=(), raises=(), max_raises=0)
    solver = RiverSolver(1.0, 1e9, cfg, w0, w1, showdown, np.ones((2, 1)))
    solver.solve(4000, log_every=0)

    root_avg = solver.average_strategy(solver.root)  # rows: check, bet 1
    assert root_avg[1, 0] > 0.99  # nuts always bet
    assert abs(root_avg[1, 1] - 0.5) < 0.05  # air bluffs about half the time
    ip_node = solver.root.children[1]
    assert abs(solver.average_strategy(ip_node)[1, 0] - 0.5) < 0.05  # call about half the time
    assert solver.exploitability_pct() < 0.5


def test_exploitability_falls_on_a_real_board():
    solver = RiverSolver.from_board(
        "Ks Qs 2h 7d 3c",
        "AA,KK,QQ,JJ,AKs,AQs,KQs,JTs,AKo",
        "AA,KK,QQ,TT,99,AKs,AQs,KJs,QJs,JTs,T9s,AKo",
        pot=100,
        stack=300,
    )
    history = solver.solve(300, log_every=100)
    assert history[-1][1] < history[0][1]
    assert history[-1][1] < 1.0  # under 1% of the pot
