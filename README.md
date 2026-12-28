# drone-security-agent
# Project Rules
- Be terse. Zero preamble, zero post-edit summaries, zero tool narration.
- Only create or edit files explicitly named in the prompt. Never scan unrelated files.
- When editing existing files, output minimal diffs—never rewrite untouched code.
- Python 3.11+, Pydantic v2, strict type hints, modular functions.
- Never hardcode API keys; always load from environment variables (.env).
