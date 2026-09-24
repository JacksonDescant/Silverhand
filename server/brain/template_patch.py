"""Make Gemma 4's chat template render history exactly the way it was generated, so the prefix cache can hit.

With thinking off, Gemma 4's template appends an empty thought channel to the generation prompt
('<|turn>model\\n<|channel>thought\\n<channel|>'), but renders past model turns without it. Each new prompt
therefore diverges from the cached previous prompt a few tokens before its end. On sliding-window layers,
mlx-vlm can only restore a cached state whose tokens are an exact prefix of the new prompt, so every turn
paid for a full prefill (~750 ms at ~1.7K tokens, measured 2026-09-24).

The patch emits the same empty thought channel at the start of past model turns when thinking is off.
It's idempotent: the original template is saved next to it, and scripts/run_brain.py applies it at every launch.
"""

from pathlib import Path

MARKER = "{#- silverhand: cache-consistent history -#}"
ANCHOR = "{%- if not continue_same_model_turn -%}\n        {{- '<|turn>' + role + '\\n' }}\n"
PATCH = (
    "{%- if not continue_same_model_turn -%}\n"
    "        {{- '<|turn>' + role + '\\n' }}\n"
    f"        {MARKER}\n"
    "        {%- if role == 'model' and not enable_thinking | default(false) -%}"
    "{{- '<|channel>thought\\n<channel|>' -}}{%- endif -%}\n"
)


def ensure_cache_consistent_template(model_dir: Path) -> str:
    """Patch model_dir/chat_template.jinja if needed. Returns 'patched', 'already patched', or 'not applicable'."""
    template_path = model_dir / "chat_template.jinja"
    if not template_path.exists():
        return "not applicable"
    template = template_path.read_text()
    if MARKER in template:
        return "already patched"
    if template.count(ANCHOR) != 1 or "<|channel>thought\\n<channel|>" not in template:
        return "not applicable"
    backup = model_dir / "chat_template.original.jinja"
    if not backup.exists():
        backup.write_text(template)
    template_path.write_text(template.replace(ANCHOR, PATCH))
    return "patched"
