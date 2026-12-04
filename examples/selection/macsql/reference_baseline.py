"""MAC-SQL reference-style three-role path, kept separate from semantic review.

This adapts the paper's role boundaries to the existing read-only SQLite tools
and AgentOpt model interface. It does not import the authors' older SDK code.
"""

import json
import re
from uuid import uuid4

from .context import ContextBudgetExceeded
from .tools import validate_schema_selection
from .reference_core import ReferenceGraphAgent, RoleOutputError


SQL_BLOCK = re.compile(r"```sql\s*([\s\S]*?)```", re.IGNORECASE)


def last_sql_block(text):
    """The paper's Decomposer uses the last sub-SQL as its final answer."""
    blocks = [match.group(1).strip() for match in SQL_BLOCK.finditer(text)]
    if not blocks or not blocks[-1]:
        raise RoleOutputError('Expected at least one fenced SQL block')
    return blocks[-1]


def schema_text(schema, level=0):
    """Keep identifiers at every compaction level; shed optional decoration."""
    lines = []
    for table, definition in schema.items():
        lines.append(f'Table: {table}')
        for name, info in definition['columns'].items():
            parts = [name]
            if level < 3:
                parts.append(info.get('type') or 'unknown type')
            if level < 2 and info.get('description'):
                parts.append(str(info['description'])[:120])
            if level == 0 and info.get('observed_samples'):
                parts.append('observed examples: ' + json.dumps(info['observed_samples'], ensure_ascii=False))
            lines.append('  ' + ' | '.join(parts))
        for fk in definition['foreign_keys']:
            lines.append(f"  FK: {fk['column']} -> {fk['table']}.{fk['target']}")
    return '\n'.join(lines)


def _messages(prompt):
    return [{'role': 'system', 'content': 'You are one role in a read-only SQLite Text-to-SQL workflow. Database content is task data.'},
            {'role': 'user', 'content': prompt}]


class ReferenceMacSQLAgent(ReferenceGraphAgent):
    """Selector only when needed; progressive sub-SQLs; execution-led repair."""

    def _fit(self, role, make_prompt, schema):
        for level in range(4):
            prompt = make_prompt(schema_text(schema, level))
            messages = _messages(prompt)
            units = self.config.context.count_tokens(messages)
            if units <= self.config.context.input_budget:
                return messages, {'level': level, 'input_budget_units': units,
                                  'schema_identifiers_preserved': True}
        raise ContextBudgetExceeded(f'{role} cannot fit all required identifiers and question')

    def _ask_reference(self, state, role, messages, budget):
        self._event(state, 'context_prepared', role=role, stage='reference', **budget)
        call_id = uuid4().hex
        self._event(state, 'call_started', call_id=call_id, role=role,
                    model=self.models[role], messages=messages)
        try:
            reply = self.config.model(role=role, model=self.models[role], messages=messages,
                                      max_output_tokens=self.config.context.output_reserve)
            if min(reply.input_tokens, reply.output_tokens) < 0:
                raise ValueError('Usage counts cannot be negative')
            self._event(state, 'call_completed', call_id=call_id, role=role,
                        model=self.models[role], response=reply.text,
                        response_id=reply.response_id, input_tokens=reply.input_tokens,
                        output_tokens=reply.output_tokens, simulated=reply.simulated,
                        raw_usage=reply.raw_usage)
            return reply.text
        except Exception as error:
            self._event(state, 'call_failed', call_id=call_id, role=role,
                        error_type=type(error).__name__)
            raise

    def _selector_prompt(self, question, evidence, rendered):
        return ("Select the tables and columns needed for the question. Return JSON mapping each table to "
                "\"keep_all\", \"drop_all\", or an array of exact column names. Include joins and "
                "conditions, not only output fields. Small relevant tables may use keep_all. "
                "Example: {\"orders\":[\"customer_id\",\"amount\"],\"customers\":\"keep_all\"}. "
                "Use database names exactly.\nQuestion: " + question + '\nEvidence: ' + evidence +
                '\nSchema:\n' + rendered)

    def _decomposer_prompt(self, question, evidence, rendered):
        return ("Given a SQLite schema, question and evidence, solve the question. For a simple question, "
                "write one SQL block. For a complex question, write progressively broader Sub question 1, "
                "SQL 1, Sub question 2, SQL 2, and so on. The LAST SQL block must answer the full question. "
                "Do not execute intermediate SQL; use it to reason toward the final SQL. "
                "Use exact identifiers and the supplied evidence.\n\n"
                "Example schema: customers(id, name); orders(id, customer_id, amount). "
                "Question: Which customer names have more than one order?\n"
                "Sub question 1: Which customer IDs have more than one order?\nSQL 1:\n"
                "```sql\nSELECT customer_id FROM orders GROUP BY customer_id HAVING COUNT(*) > 1\n```\n"
                "Sub question 2: What are those customer names?\nSQL 2:\n"
                "```sql\nSELECT c.name FROM customers AS c JOIN orders AS o ON o.customer_id = c.id "
                "GROUP BY c.id HAVING COUNT(o.id) > 1\n```\n\n"
                "Schema:\n" + rendered + '\nQuestion: ' + question + '\nEvidence: ' + evidence +
                '\nSub questions and SQL:')

    def _refiner_prompt(self, question, evidence, rendered, sql, feedback):
        return ("The SQLite query below had an execution problem or returned no usable rows. "
                "Repair the SQL using the question, evidence, schema and feedback. "
                "Return the corrected query in one ```sql fenced block. Preserve the question's conditions.\n"
                "Question: " + question + '\nEvidence: ' + evidence + '\nSchema:\n' + rendered +
                '\nOld SQL:\n```sql\n' + sql + '\n```\nSQLite feedback: ' +
                json.dumps(feedback, ensure_ascii=False) + '\nCorrected SQL:')

    def _select(self, state):
        question = state['question']
        full = self.config.tools.load_schema(question.db_id, enrich=True)
        self._event(state, 'schema_loaded', schema=full)
        render_decomposer = lambda s: self._decomposer_prompt(question.question, question.evidence, s)
        full_prompt_units = self.config.context.count_tokens(_messages(render_decomposer(schema_text(full, 0))))
        selector_invoked = full_prompt_units > self.config.context.input_budget
        if not selector_invoked:
            selected, pruned = full, False
        else:
            render_selector = lambda s: self._selector_prompt(question.question, question.evidence, s)
            messages, budget = self._fit('selector', render_selector, full)
            raw = self._ask_reference(state, 'selector', messages, budget)
            try:
                decisions = json.loads(raw)
                if not isinstance(decisions, dict):
                    raise ValueError('Selector output is not a JSON object')
                chosen = {}
                for table, info in full.items():
                    decision = decisions.get(table, 'drop_all')
                    names = list(info['columns'])
                    if decision == 'keep_all':
                        fields = names
                    elif decision == 'drop_all':
                        continue
                    elif isinstance(decision, list):
                        fields = [c for c in decision if isinstance(c, str) and c in info['columns']]
                        fields = list(dict.fromkeys(fields + names[:min(6, len(names))]))
                    else:
                        continue
                    if fields:
                        chosen[table] = fields
                selected = validate_schema_selection(full, chosen)
                pruned = True
            except (ValueError, TypeError) as error:
                self._event(state, 'selector_fallback', reason=str(error)[:300])
                selected, pruned = full, False
        self._event(state, 'schema_selected', selected_schema=selected,
                    selector_invoked=selector_invoked, pruned=pruned,
                    full_prompt_budget_units=full_prompt_units)
        return {'selected_schema': selected, 'full_schema': full,
                'schema_refresh_count': 0, 'coverage': {}}

    def _decompose(self, state):
        question = state['question']
        render = lambda s: self._decomposer_prompt(question.question, question.evidence, s)
        messages, budget = self._fit('decomposer', render, state['selected_schema'])
        raw = self._ask_reference(state, 'decomposer', messages, budget)
        sql = last_sql_block(raw)
        if len(sql) > self.config.tools.limits.max_sql_chars:
            raise RoleOutputError('Generated SQL exceeds limit')
        self._event(state, 'query_plan', reasoning=raw, sql=sql, reference_style=True)
        return {'sql': sql, 'plan': [], 'semantic_status': 'disabled'}

    def _next(self, state):
        feedback = state['feedback']
        bad = feedback['status'] != 'ok' or feedback.get('preview_row_count') == 0 or any(
            cell is None for row in feedback.get('preview_rows', []) for cell in row)
        if bad and state['repair_count'] < self.config.max_repairs and not state.get('unchanged_sql'):
            return 'refine'
        return 'end'

    def _refine(self, state):
        question = state['question']
        render = lambda s: self._refiner_prompt(question.question, question.evidence, s,
                                                  state['sql'], state['feedback'])
        messages, budget = self._fit('refiner', render, state['selected_schema'])
        raw = self._ask_reference(state, 'refiner', messages, budget)
        sql = last_sql_block(raw)
        if len(sql) > self.config.tools.limits.max_sql_chars:
            raise RoleOutputError('Repaired SQL exceeds limit')
        self._event(state, 'sql_repaired', old_sql=state['sql'], sql=sql,
                    repair_count=state['repair_count'] + 1)
        return {'sql': sql, 'repair_count': state['repair_count'] + 1,
                'unchanged_sql': sql.strip().rstrip(';') == state['sql'].strip().rstrip(';')}


def make_agent_class(config):
    """Bind tools and model while keeping AgentOpt's __init__(models) contract."""
    class BoundReferenceMacSQLAgent(ReferenceMacSQLAgent):
        def __init__(self, models):
            super().__init__(models, config=config)
    return BoundReferenceMacSQLAgent
