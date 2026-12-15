"""Rerank invented movie suggestions without loading a model or dataset."""

from fnscrs_extensions import Collaborative, Turn

MOVIES = {
    0: "Fog Over Alder Pier",
    1: "A Kite for June",
    2: "Birch Street Cafe",
    3: "The Lighthouse Cipher",
    4: "Paper Comets",
}
RANKING = [2, 3, 4]  # Already filtered to remove previously mentioned movies.


def scenarios():
    # In 30 invented training turns, the same earlier mention leads to two suggestions.
    turns = [Turn((0,), (3,))] * 24 + [Turn((0,), (4,))] * 6
    reranker = Collaborative(turns, set(MOVIES))
    # Scaling the logits preserves their normalized order and gaps but changes entropy.
    close = [0.5, 0.4, 0.0]
    sharp = [20 * score for score in close]
    for movie, logits in [(0, close), (1, close), (0, sharp)]:
        result = reranker.rerank(RANKING, logits, [movie], strength=0.5)
        yield movie, logits, result, reranker.support[movie]


def titles(ids):
    return " > ".join(MOVIES[i] for i in ids)


def main():
    print("Fictional dialogue, training counts and logits. No model is loaded.")
    print("Before:", titles(RANKING))
    for movie, logits, result, support in scenarios():
        print("\nGuide: What was the last movie you watched?")
        print(f"Viewer: I just watched {MOVIES[movie]}. What should I watch next?")
        print(f"Training turns with this movie: {support} | Model logits: {logits}")
        print("After: ", titles(result))


if __name__ == "__main__":
    main()
