"""Shared execution graph and accounting for the reference-style MAC-SQL agent."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from threading import Lock
from typing import Protocol, TypedDict
from uuid import uuid4

from langgraph.graph import END, StateGraph

from .context import ContextPolicy
from .dataset import Question
from .tools import SQLiteTools


ROLES = ("selector", "decomposer", "refiner")


class RoleOutputError(ValueError):
    """The model did not provide a usable role response."""


@dataclass(frozen=True)
class ModelReply:
    text: str
    input_tokens: int
    output_tokens: int
    response_id: str = ""
    simulated: bool = False
    raw_usage: dict = field(default_factory=dict)


class RoleModel(Protocol):
    def __call__(self, *, role: str, model: str, messages: list[dict],
                 max_output_tokens: int) -> ModelReply: ...


class JsonlTrace:
    """Append events from one process to a local JSONL file."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()

    def __call__(self, event):
        line = json.dumps(event, ensure_ascii=False, allow_nan=False)
        with self.lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


@dataclass(frozen=True)
class WorkflowConfig:
    tools: SQLiteTools
    model: RoleModel
    context: ContextPolicy = field(default_factory=ContextPolicy)
    max_repairs: int = 3
    trace: object = None

    def __post_init__(self):
        if not isinstance(self.max_repairs, int) or not 0 <= self.max_repairs <= 10:
            raise ValueError("max_repairs must be an integer between 0 and 10")


class WorkflowState(TypedDict, total=False):
    question: Question
    run_id: str
    selected_schema: dict
    full_schema: dict
    sql: str
    feedback: dict
    repair_count: int
    schema_refresh_count: int
    coverage: dict
    plan: list
    unchanged_sql: bool
    semantic_status: str


class ReferenceGraphAgent:
    """Bounded three-role graph; subclasses supply the MAC-SQL role behavior."""

    def __init__(self, models, *, config: WorkflowConfig):
        if set(models) != set(ROLES) or any(not isinstance(m, str) or not m for m in models.values()):
            raise ValueError(f"models must contain exactly {ROLES}, with model-name strings")
        self.models = dict(models)
        self.config = config
        graph = StateGraph(WorkflowState)
        graph.add_node("select_schema", self._select)
        graph.add_node("decompose", self._decompose)
        graph.add_node("execute", self._execute)
        graph.add_node("refine", self._refine)
        graph.set_entry_point("select_schema")
        graph.add_edge("select_schema", "decompose")
        graph.add_edge("decompose", "execute")
        graph.add_conditional_edges("execute", self._next, {"refine": "refine", "end": END})
        graph.add_edge("refine", "execute")
        self.graph = graph.compile()

    def _event(self, state, event, **fields):
        if self.config.trace is not None:
            self.config.trace({"event": event, "run_id": state["run_id"],
                               "question_id": state["question"].question_id,
                               "models": self.models, **fields})

    def _execute(self, state):
        feedback = self.config.tools.compile_sql_readonly(state['question'].db_id, state['sql'])
        self._event(state, 'sql_validation', sql=state['sql'], feedback=feedback,
                    repair_count=state['repair_count'])
        if feedback['status'] == 'ok':
            feedback = self.config.tools.execute_sql_readonly(state['question'].db_id, state['sql'])
        self._event(state, 'execution', sql=state['sql'], feedback=feedback,
                    repair_count=state['repair_count'])
        return {"feedback": feedback}

    def run(self, input_data: Question):
        if not isinstance(input_data, Question):
            raise TypeError("run() accepts Question, which deliberately has no gold SQL field")
        state = {"question": input_data, "run_id": uuid4().hex, "repair_count": 0,
                 "schema_refresh_count": 0, "unchanged_sql": False,
                 "semantic_status": "disabled"}
        self._event(state, "workflow_started")
        try:
            result = self.graph.invoke(state, {"recursion_limit": 20 + 2 * self.config.max_repairs})
        except Exception as error:
            self._event(state, "workflow_failed", error_type=type(error).__name__)
            raise
        self._event(state, "workflow_completed", sql=result["sql"],
                    status=result["feedback"]["status"], repair_count=result["repair_count"],
                    schema_refresh_count=result["schema_refresh_count"],
                    semantic_status="disabled", semantic_review_count=0,
                    semantic_revision_count=0)
        return result["sql"]
