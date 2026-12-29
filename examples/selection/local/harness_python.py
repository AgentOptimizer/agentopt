"""Compare two user-defined harness configurations without network access."""

from agentopt import Check, CheckState, ModelSelector, adapter_pair


class Rewrite:
    harness = "rewrite"
    harness_version = "1"

    def __init__(self, style):
        self.harness_config_id = style

    def validate_local(self, model):
        if model != "small":
            return Check(CheckState.FAILED, "Choose the installed small model")
        return Check(CheckState.PASS, "Local model ready")

    def run(self, model, question, context):
        # The two local operations simulate receipts from an unproxied harness.
        draft = question.upper() if self.harness_config_id == "upper" else question.lower()
        context.report_usage("draft", model=model, prompt_tokens=10, completion_tokens=2)
        answer = draft.strip()
        context.report_usage("review", model="reviewer", cost_usd=0.002)
        return answer


def main():
    candidates = [adapter_pair("small", Rewrite(style)) for style in ("upper", "lower")]
    selector = ModelSelector(
        models={"solver": candidates},
        dataset=[(" yes ", "YES"), ("no", "NO")],
        eval_fn=lambda expected, actual: expected == actual,
        model_prices={"small": {"input_price": 1, "output_price": 2}},
        checkpoint_path=None, upload=False,
    )
    result = selector.select_best(show_ui=False)
    best = result.get_best()
    print("Recommended", best.model_name, "accuracy", best.accuracy)
    print("Search spend (simulated USD)", result.selection_cost)
    return result


if __name__ == "__main__":
    main()
