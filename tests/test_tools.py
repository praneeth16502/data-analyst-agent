import pandas as pd

from agent.tools import run_python


def test_model_code_cannot_see_secrets_in_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    path = tmp_path / "sales.csv"
    pd.DataFrame({"sales": [1.0, 2.0]}).to_csv(path, index=False)
    result = run_python("import os; print(sorted(os.environ)); print(df['sales'].sum())", path)
    assert result.ok, result.stderr
    assert "OPENAI_API_KEY" not in result.stdout and "sk-test" not in result.stdout
    assert "3.0" in result.stdout  # the data still loads without the parent's environment
