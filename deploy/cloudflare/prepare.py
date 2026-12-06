"""Stage the same pure-Python validation and projection code used by the package."""
from pathlib import Path
from shutil import copyfile
import sys

here = Path(__file__).resolve().parent
package = here.parents[1] / "src" / "agentopt"
target = Path(sys.argv[1]) if len(sys.argv) == 2 else here / ".worker-src"
target.mkdir(exist_ok=True)
for source in (here / "entry.py", here / "archive.py",
               package / "submission_format.py", package / "submission_projection.py"):
    copyfile(source, target / source.name)
(target / "index_schema.py").write_text("SCHEMA = " + repr((here / "schema.sql").read_text()) + "\n")
