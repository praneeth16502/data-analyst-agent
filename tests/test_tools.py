import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from agent.tools import run_python


def test_model_code_cannot_see_secrets_in_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    path = tmp_path / "sales.csv"
    pd.DataFrame({"sales": [1.0, 2.0]}).to_csv(path, index=False)
    result = run_python("import os; print(sorted(os.environ)); print(df['sales'].sum())", path)
    assert result.ok, result.stderr
    assert "OPENAI_API_KEY" not in result.stdout and "sk-test" not in result.stdout
    assert "3.0" in result.stdout  # the data still loads without the parent's environment


def test_secret_values_are_redacted_from_output(tmp_path, monkeypatch):
    # The child can't see the key in its own environment, but same-user code may find it elsewhere
    # (the parent's environment, a file). Whatever route it takes, the exact value must not come back.
    key = "sk-test-redaction-0123456789"
    monkeypatch.setenv("OPENAI_API_KEY", key)
    path = tmp_path / "sales.csv"
    pd.DataFrame({"sales": [1.0]}).to_csv(path, index=False)
    result = run_python(f"print('found:', {key!r}); raise SystemExit('err ' + {key!r})", path)
    assert key not in result.stdout and key not in result.stderr
    assert "found: [REDACTED]" in result.stdout and "[REDACTED]" in result.stderr


@pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="Linux /proc only")
def test_parent_environment_route_is_redacted(tmp_path):
    # The real leak found in review: the agent's code reads its PARENT's environment via /proc. /proc shows a
    # process's environment as it started, so start a fresh parent with the key, as the user's shell does.
    key = "sk-test-parent-env-0123456789"
    path = tmp_path / "sales.csv"
    pd.DataFrame({"sales": [1.0]}).to_csv(path, index=False)
    code = "import os; print(open(f'/proc/{os.getppid()}/environ').read().replace(chr(0), chr(10)))"
    parent = ("import sys; from agent.tools import run_python; "
              "r = run_python(sys.argv[1], sys.argv[2]); print(r.stdout); print(r.stderr)")
    env = {**os.environ, "OPENAI_API_KEY": key}
    out = subprocess.run([sys.executable, "-c", parent, code, str(path)], env=env, capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1]).stdout
    assert "OPENAI_API_KEY=[REDACTED]" in out  # the route exists, and the value is removed
    assert key not in out
