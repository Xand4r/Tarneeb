from enum import IntEnum
import random

CARD_RANK_NAMES = {11: "J", 12: "Q", 13: "K", 14: "A"}

class Suit(IntEnum):
    CLUBS = 0
    DIAMONDS = 1
    HEARTS = 2
    SPADES = 3

SYMBOLS = {Suit.HEARTS: "♥", Suit.DIAMONDS: "♦", Suit.SPADES: "♠", Suit.CLUBS: "♣"}

class Card:

    def __init__(self, suit: Suit, rank: int) -> None:
        self.suit = suit
        self.rank = rank

    def __str__(self) -> str:
        return f"{SYMBOLS[self.suit]}{CARD_RANK_NAMES.get(self.rank, str(self.rank))} "

    def __repr__(self) -> str:
        return str(self)
    def __eq__(self, other) -> bool:
        if not isinstance(other, Card):
            return NotImplemented
        return self.suit == other.suit and self.rank == other.rank
    def __hash__(self) -> int:
        return hash((self.suit, self.rank))

class Deck:
    def __init__(self) -> None:
        self.cards = [
            Card(suit, rank) for suit in Suit for rank in range(2, 15)
        ]
    def shuffle(self, rng: random.Random) -> None:
        rng.shuffle(self.cards)

    def deal(self, n_players = 4) -> list[list[Card]]:
        hands = [[] for _ in range(n_players)]
        for i, card in enumerate(self.cards):
            hands[i % n_players].append(card)
        return hands