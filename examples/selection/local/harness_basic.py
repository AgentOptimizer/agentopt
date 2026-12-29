"""Run a complete offline search with a direct Python Agent."""
import os

from agentopt import ModelHarnessPair, ModelSelector, current_evaluation


class Agent:
    def __init__(self, models):
        self.pair = models["solver"]

    def run(self, question):
        ctx = current_evaluation()
        ctx.report_usage("answer", model=self.pair.model, prompt_tokens=10, completion_tokens=2)
        return question.upper() if self.pair.harness == "uppercase" else question


def search(agent, models, **kwargs):
    if os.getenv("AGENTOPT_GATEWAY_URL"):
        raise RuntimeError("Unset AGENTOPT_GATEWAY_URL for this local example")
    prices = {m: {"input_price": 1, "output_price": 2} for m in ("small", "large")}
    selector = ModelSelector(agent=agent, models=models, model_prices=prices, method="gittins",
                             dataset=[("yes", "YES"), ("no", "NO")],
                             eval_fn=lambda expected, actual: expected == actual,
                             checkpoint_path=None, upload=False, batch_size=2, **kwargs)
    result = selector.select_best(show_ui=False, parallel=False)
    winner = result.recommendations[0]
    print("Recommended", winner.model_name, "accuracy", winner.accuracy)
    return result


if __name__ == "__main__":
    result = search(Agent, {"solver": [ModelHarnessPair("small", "echo"), ModelHarnessPair("large", "uppercase")]})
