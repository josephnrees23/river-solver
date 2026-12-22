"""Cards, hand evaluation and range parsing.

Cards are integers 0..51: ``rank * 4 + suit`` with ranks 2..A -> 0..12 and
suits c, d, h, s -> 0..3.
"""
from itertools import combinations

RANKS = "23456789TJQKA"
SUITS = "cdhs"


def parse_card(text):
    text = text.strip()
    if len(text) != 2 or text[0].upper() not in RANKS or text[1].lower() not in SUITS:
        raise ValueError(f"bad card: {text!r}")
    return RANKS.index(text[0].upper()) * 4 + SUITS.index(text[1].lower())


def card_str(card):
    return RANKS[card >> 2] + SUITS[card & 3]


def parse_cards(text):
    s = text.replace(" ", "").replace(",", "")
    if len(s) % 2:
        raise ValueError(f"bad card string: {text!r}")
    return [parse_card(s[i:i + 2]) for i in range(0, len(s), 2)]


def parse_board(text):
    board = parse_cards(text)
    if len(board) != 5 or len(set(board)) != 5:
        raise ValueError("a river board needs exactly 5 distinct cards")
    return board


def evaluate5(cards):
    """Score a 5-card hand. Higher is better; equal scores are ties."""
    ranks = sorted((c >> 2 for c in cards), reverse=True)
    flush = len({c & 3 for c in cards}) == 1
    counts = {}
    for r in ranks:
        counts[r] = counts.get(r, 0) + 1
    groups = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    ordered = [r for r, _ in groups]
    shape = [n for _, n in groups]

    straight_high = None
    if len(counts) == 5:
        if ranks[0] - ranks[4] == 4:
            straight_high = ranks[0]
        elif ranks == [12, 3, 2, 1, 0]:  # A-2-3-4-5, the wheel
            straight_high = 3

    if straight_high is not None and flush:
        category, kickers = 8, [straight_high]
    elif shape == [4, 1]:
        category, kickers = 7, ordered
    elif shape == [3, 2]:
        category, kickers = 6, ordered
    elif flush:
        category, kickers = 5, ranks
    elif straight_high is not None:
        category, kickers = 4, [straight_high]
    elif shape == [3, 1, 1]:
        category, kickers = 3, ordered
    elif shape == [2, 2, 1]:
        category, kickers = 2, ordered
    elif shape == [2, 1, 1, 1]:
        category, kickers = 1, ordered
    else:
        category, kickers = 0, ranks

    score = category
    for i in range(5):
        score = score * 13 + (kickers[i] if i < len(kickers) else 0)
    return score


def evaluate7(cards):
    """Best 5-card score out of 7 cards (5 board + 2 hole)."""
    return max(evaluate5(c) for c in combinations(cards, 5))


def _suited(hi, lo):
    return [(hi * 4 + s, lo * 4 + s) for s in range(4)]


def _offsuit(hi, lo):
    return [(hi * 4 + a, lo * 4 + b) for a in range(4) for b in range(4) if a != b]


def expand_token(token):
    """Expand one range token into card pairs.

    Supported: pairs (``TT``), ``AKs`` / ``AKo`` / ``AK`` (both), a plus suffix
    (``TT+``, ``ATs+``) and specific hands (``AsKd``).
    """
    plus = token.endswith("+")
    core = token[:-1] if plus else token
    if len(core) == 4 and core[1].lower() in SUITS and core[3].lower() in SUITS:
        return [(parse_card(core[:2]), parse_card(core[2:]))]
    if len(core) not in (2, 3):
        raise ValueError(f"bad range token: {token!r}")
    r1, r2 = RANKS.index(core[0].upper()), RANKS.index(core[1].upper())
    kind = core[2].lower() if len(core) == 3 else ""
    if kind not in ("", "s", "o"):
        raise ValueError(f"bad range token: {token!r}")

    combos = []
    if r1 == r2:
        for r in (range(r1, 13) if plus else [r1]):
            combos += [(r * 4 + a, r * 4 + b) for a in range(4) for b in range(a + 1, 4)]
        return combos
    hi, lo = max(r1, r2), min(r1, r2)
    for low in (range(lo, hi) if plus else [lo]):
        if kind in ("", "s"):
            combos += _suited(hi, low)
        if kind in ("", "o"):
            combos += _offsuit(hi, low)
    return combos


def parse_range(text, board=()):
    """Parse ``"AA,KK,AKs:0.5,QJo"`` into ``{(card, card): weight}``.

    Combos that collide with the board are dropped.
    """
    blocked = set(board)
    weights = {}
    for raw in text.split(","):
        raw = raw.strip()
        if not raw:
            continue
        token, _, w = raw.partition(":")
        weight = float(w) if w else 1.0
        for a, b in expand_token(token.strip()):
            if a in blocked or b in blocked or a == b:
                continue
            weights[tuple(sorted((a, b)))] = weight
    if not weights:
        raise ValueError("range is empty after removing board cards")
    return weights
