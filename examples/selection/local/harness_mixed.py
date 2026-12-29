"""Run two user-defined roles concurrently with mixed plain and paired candidates."""
import asyncio

from agentopt import ModelHarnessPair, current_evaluation, model_harness_pairs
from harness_basic import search


class Agent:
    def __init__(self, models):
        self.models = models

    async def run(self, question):
        ctx = current_evaluation()

        async def work(role):
            candidate = self.models[role]
            model = candidate.model if isinstance(candidate, ModelHarnessPair) else candidate
            with ctx.role(role):
                # Both roles may use the same model. Each call ID belongs to this evaluation.
                await asyncio.sleep(0)
                ctx.report_usage(f"{role}/draft", model=model, cost_usd=.001 if model == "small" else .002)
                if getattr(candidate, "harness", None) == "uppercase":
                    return question.upper()
                return question

        # Join all tasks before returning so late calls cannot escape the evaluation.
        async with asyncio.TaskGroup() as group:
            planner = group.create_task(work("planner"))
            solver = group.create_task(work("solver"))
        return solver.result() if planner.result() == solver.result() else question


if __name__ == "__main__":
    result = search(Agent, {"planner": ["small", ModelHarnessPair("large", "uppercase")],
                            "solver": model_harness_pairs({"echo": "small", "uppercase": "large"})})
    for row in result:
        for point in row.datapoint_results:
            assert sorted(call.role for call in point.calls) == ["planner", "solver"]
