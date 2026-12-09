"""User-facing explanations shared by selection dashboards and terminal output."""

STOP_REASON_MESSAGES = {
    "user_stopped": "You requested a stop.",
    "question_budget": "The next batch would exceed the evaluation limit.",
    "search_cost_budget": "Stopped at the spending limit or before a batch that would exceed it.",
    "search_cost_unknown": "Stopped because the cost of a request could not be determined.",
    "warm_start_budget": "The budget could not cover all initial samples.",
    "gittins_stop": "The algorithm recommended stopping and automatic stopping was enabled.",
    "all_arms_completed": "Finished evaluating all configurations.",
    "direction_eta_numerical_floor": "The search reached its numerical stopping limit.",
    "evaluation_failed": "Stopped because an evaluation failed.",
    "completed": "The search completed.",
}


def stop_reason_message(reason):
    return STOP_REASON_MESSAGES.get(reason, (reason or "The search ended.").replace("_", " "))


def final_stop_message(snapshot, *, total_cells=None):
    message = stop_reason_message(snapshot.stop_reason)
    if snapshot.stop_reason != "question_budget":
        return message
    matrix = getattr(snapshot, "matrix", None)
    if total_cells is None and matrix is not None:
        total_cells = len(matrix.configurations) * len(matrix.question_ids)
    if not total_cells:
        return message
    completed = snapshot.total_evaluations
    percentage = f"{100 * completed / total_cells:.2f}".rstrip("0").rstrip(".")
    return f"{message} Completed {completed:,} of {total_cells:,} evaluations ({percentage}%)."
