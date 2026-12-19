"""V5.2 waist-accessory instructions; a generation hint, not a pixel guarantee."""

POLICY_ID = "preserve-waist-accessories-v1"
PROMPT_MAX_CHARS = 600
WAIST_GUARD = (
    "Preserve existing waist accessories from the camera image. "
    "Do not add a belt or buckle."
)


def guard_prompt(prompt):
    """Reserve the beginning of the instruction for the wearer-preservation rule.

    All conditioning modes, including free-form prompts, pass through here.
    Applying the rule twice leaves the prompt unchanged. The character limit
    stays the same as the inherited model/server contract.
    """
    text = str(prompt or "").strip()
    if text.startswith(WAIST_GUARD):
        text = text[len(WAIST_GUARD):].lstrip()
    return (WAIST_GUARD + " " + text).rstrip()[:PROMPT_MAX_CHARS]
