"""Phase 5 verification: notebooks JSON/AST, live queue CLI, autopost.yml <-> config.py parity."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _strip_notebook_magics(source: str) -> str:
    """Comment out IPython % / ! magic lines before compile-checking a code cell."""
    cleaned_lines: list[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("%", "!")):
            cleaned_lines.append("# " + line)
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def test_notebooks() -> None:
    specs = [
        (
            PROJECT_ROOT / "notebooks" / "kaggle_runner.ipynb",
            ("UserSecretsClient", "STOP_AFTER", "LOCAL_VIDEO_PATH", "COOKIES_PATH", "IST"),
        ),
        (
            PROJECT_ROOT / "notebooks" / "colab_runner.ipynb",
            ("google.colab", "userdata", "MOUNT_GOOGLE_DRIVE", "STOP_AFTER", "IST"),
        ),
    ]
    for nb_path, required_markers in specs:
        assert nb_path.is_file(), f"Missing notebook: {nb_path}"
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data.get("nbformat") == 4, f"{nb_path.name} must be nbformat v4"
        cells = data.get("cells")
        assert isinstance(cells, list) and len(cells) >= 4

        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        assert len(code_cells) == 4, (
            f"{nb_path.name}: expected 4 clean code cells, found {len(code_cells)}"
        )

        combined_source = ""
        for idx, cell in enumerate(code_cells, start=1):
            raw_src = "".join(cell.get("source", []))
            combined_source += "\n" + raw_src
            sanitized = _strip_notebook_magics(raw_src)
            compile(sanitized, filename=f"{nb_path.name}:cell_{idx}", mode="exec")

        for marker in required_markers:
            assert marker in combined_source, f"{nb_path.name} missing marker '{marker}'"

    print("[PASS] Kaggle & Colab notebooks valid nbformat v4 JSON (all 8 code cells compile cleanly).")


def test_workflow_config_secret_parity() -> None:
    wf_path = PROJECT_ROOT / ".github" / "workflows" / "autopost.yml"
    wf_text = wf_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(wf_text)
    assert isinstance(parsed, dict)

    wf_secrets = set(re.findall(r"secrets\.([A-Z0-9_]+)", wf_text))
    config_text = (PROJECT_ROOT / "core" / "config.py").read_text(encoding="utf-8")
    config_env_vars = set(re.findall(r'os\.getenv\("([A-Z0-9_]+)"\)', config_text))

    # Every secret referenced in autopost.yml MUST exist in core/config.py (zero typos!)
    unknown_in_config = sorted(wf_secrets - config_env_vars)
    assert not unknown_in_config, (
        f"autopost.yml references secret(s) missing from core/config.py: {unknown_in_config}"
    )

    # Every publisher/queue env var in core/config.py MUST be forwarded in autopost.yml
    worker_only_vars = {
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GROQ_API_KEY",
        "WHISPER_MODEL",
        "YT_COOKIES_PATH",
        "PIXABAY_API_KEY",
        "PEXELS_API_KEY",
        "CHANNEL_BRAND_NAME",
        "CHANNEL_WATERMARK_TEXT",
        "MAX_CLIP_SIZE_MB",
        "ALLOW_SYNTHETIC_BGM",
    }
    expected_publisher_vars = config_env_vars - worker_only_vars
    missing_in_workflow = sorted(expected_publisher_vars - wf_secrets)
    assert not missing_in_workflow, (
        f"Publisher env var(s) in core/config.py missing from autopost.yml: {missing_in_workflow}"
    )

    print(
        f"[PASS] autopost.yml <-> core/config.py 1:1 secret parity verified "
        f"({len(wf_secrets)} secrets matched, 0 typos, 0 missing)."
    )


def test_cli_helpers_and_live_queue() -> None:
    for script in ("scripts/queue_status.py", "scripts/refresh_ig_token.py"):
        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / script), "--help"],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
        )
        assert proc.returncode == 0, f"{script} --help failed: {proc.stderr}"

    # Live Supabase queue status check (human table + JSON mode)
    q_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "queue_status.py")],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
    )
    assert q_proc.returncode == 0, f"queue_status.py failed: {q_proc.stderr}\n{q_proc.stdout}"
    print("[PASS] Live python scripts/queue_status.py output:")
    for line in q_proc.stdout.strip().splitlines():
        print(f"       {line}")

    qj_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "queue_status.py"), "--json"],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
    )
    assert qj_proc.returncode == 0, f"queue_status.py --json failed: {qj_proc.stderr}"
    parsed_json = json.loads(qj_proc.stdout)
    assert isinstance(parsed_json, list), "Expected JSON list from queue_status.py --json"
    print(f"[PASS] queue_status.py --json returned valid JSON list ({len(parsed_json)} row(s)).")


def test_readme_sections() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    for heading in ("## Architecture", "## Secrets Checklist", "## Quick Start", "assets/bgm/", "assets/sfx/"):
        assert heading in readme, f"README.md missing expected section '{heading}'"
    print("[PASS] README.md documentation sections verified.")


def main() -> int:
    print("=" * 72)
    print("ClipForge-OS Phase 5 Verification Suite")
    print("=" * 72)
    test_notebooks()
    test_workflow_config_secret_parity()
    test_cli_helpers_and_live_queue()
    test_readme_sections()
    print("=" * 72)
    print("All Phase 5 checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
