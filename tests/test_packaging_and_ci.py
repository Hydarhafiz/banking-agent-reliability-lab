"""Static validation tests for Docker, HF Spaces packaging, and GitHub Actions CI."""

from __future__ import annotations

from pathlib import Path


def test_dockerfile_and_dockerignore_enforce_slim_non_root_hf_packaging() -> None:
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "useradd -m -u 1000 user" in dockerfile
    assert "USER user" in dockerfile
    assert "PORT=7860" in dockerfile
    assert "EXPOSE 7860" in dockerfile
    assert "--no-default-groups" in dockerfile
    assert "src/eval_harness" not in dockerfile
    assert "artifacts" not in dockerfile
    assert "vendor" not in dockerfile
    assert "web_app.main:app" in dockerfile

    dockerignore = Path(".dockerignore").read_text(encoding="utf-8")
    for required_entry in (
        ".git/",
        "artifacts/",
        "vendor/",
        ".venv/",
        ".env",
        "data/.embeddings_cache/",
    ):
        assert required_entry in dockerignore

    compose = Path("docker-compose.yml").read_text(encoding="utf-8")
    assert "7860:7860" in compose


def test_ci_workflow_and_hf_guide_exist_with_expected_gates() -> None:
    ci_yml = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "uv run ruff format --check src tests" in ci_yml
    assert "uv run ruff check src tests" in ci_yml
    assert "uv run pytest -v" in ci_yml

    hf_doc = Path("docs/deployment_hf_spaces.md").read_text(encoding="utf-8")
    assert "sdk: docker" in hf_doc
    assert "app_port: 7860" in hf_doc
    assert "OPENROUTER_API_KEY" in hf_doc
    assert "SANDBOX_ACCESS_CODE" in hf_doc
