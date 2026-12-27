"""Read-only hints for an AgentOpt plan. Never import the target project."""
import ast
import importlib.metadata
import json
import os
import sys
from pathlib import Path

SKIP = {"node_modules", "venv", "env", "build", "dist", "__pycache__", "vendor", "site"}
LIMIT = 500


def inventory(root):
    calls, examples, scorers, skipped = [], [], [], 0
    scanned = 0
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith(".")
                         and not (Path(folder) / d).is_symlink()
                         and not (hasattr(os.path, "isjunction") and os.path.isjunction(Path(folder) / d)))
        for name in sorted(files):
            path = Path(folder) / name
            if name.startswith(".") or path.suffix not in {".py", ".jsonl"}:
                continue
            if any(word in name.lower() for word in ("secret", "credential", "token", "password")):
                continue
            if scanned >= LIMIT:
                return calls, examples, scorers, skipped, True
            scanned += 1
            try:
                if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
                    skipped += 1
                    continue
                rel = path.relative_to(root).as_posix()
                if path.suffix == ".jsonl":
                    if any(word in name.lower() for word in ("test", "eval", "benchmark", "sample", "holdout")):
                        rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
                        pairs = sum(isinstance(row, dict) and "input" in row and "expected" in row for row in rows)
                        examples.append({"file": rel, "rows": len(rows), "input_expected_pairs": pairs})
                    continue
                tree = ast.parse(path.read_text(encoding="utf-8-sig"))
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in {
                        "eval_fn", "score", "score_fn", "scorer", "evaluate", "grade", "exact_match",
                    }:
                        scorers.append({"file": rel, "line": node.lineno, "function": node.name})
                    if isinstance(node, ast.Call):
                        for arg in node.keywords:
                            if arg.arg in ("model", "model_name", "model_id", "models"):
                                calls.append({"file": rel, "line": node.lineno, "argument": arg.arg})
            except (OSError, ValueError, SyntaxError, RecursionError):
                skipped += 1
    return calls, examples, scorers, skipped, False


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve(strict=True)
    if not root.is_dir():
        raise SystemExit("Pass the project directory")
    try:
        version = importlib.metadata.version("agentopt-py")
    except importlib.metadata.PackageNotFoundError:
        version = None
    calls, examples, scorers, skipped, truncated = inventory(root)
    print(json.dumps(dict(python=sys.version.split()[0], agentopt=version, model_call_hints=calls,
                          dataset_hints=examples, scorer_hints=scorers,
                          skipped=skipped, truncated=truncated), indent=2))
