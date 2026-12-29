"""Publish the agent instructions as raw files, without Markdown rendering."""
from pathlib import Path
from shutil import copyfile


def on_post_build(config, **kwargs):
    source = Path(config.config_file_path).parent / ".codex/skills/agentopt"
    for name in ("start.md", "SKILL.md", "scripts/inspect_project.py", "scripts/check_result.py",
                 "references/selection.md"):
        target = Path(config.site_dir) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source / name, target)
