"""Observe one loss gradient and one reranking decision with invented movie IDs."""

import torch

from fnscrs_extensions import Collaborative, Turn, log_weights, training_turns, weighted_loss


def main():
    names = ["Seen", "Target", "Also correct", "First extra", "Last extra", "Other"]
    entities = {name: i for i, name in enumerate(names)}
    context = dict(context=["I like quiet mysteries."], entity=["Seen"])
    real = [dict(**context, rec=["Target", "Also correct"])]
    synthetic = [dict(**context, rec=["First extra", "Target", "Last extra"])]
    movies = set(entities.values())
    (turn,) = training_turns(real, synthetic, entities, movies)

    logits = torch.tensor([[0.0, 1.0, 2.0, 2.0, -1.0, 0.0]], requires_grad=True)
    target = entities["Target"]
    print("arm   loss     gradient (also correct, first extra, last extra)")
    for arm in "BCDE":
        offsets = log_weights(turn, target, arm)
        loss = weighted_loss(logits, torch.tensor([target]), [offsets])
        (grad,) = torch.autograd.grad(loss, logits)
        print(f"{arm}     {loss.item():.4f}   {grad[0, 2]:.4f}  {grad[0, 3]:.4f}  {grad[0, 4]:.4f}")

    # History filtering happens before reranking. Use a separate synthetic training history.
    cf = Collaborative([Turn((0,), (4,))] * 25, movies)
    order = [1, 3, 4]
    result = cf.rerank(order, [1.0, 1.0, 1.0], turn.history, strength=0.25)
    print("tied model ranking", order)
    print("reranked with history", result)


if __name__ == "__main__":
    main()
