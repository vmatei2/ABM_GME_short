"""Build a self-contained explainer page: a template from docs/story/ with the shared CSS and JS and its data inlined."""

import json
from pathlib import Path

STORY_DIR = Path(__file__).resolve().parent.parent / "docs" / "story"


def render(template: str, data: dict) -> str:
    """The page as one HTML string: /*COMMON_CSS*/, /*COMMON_JS*/ and /*DATA*/ in `template` (a file in docs/story)
    replaced by docs/story/common.css, docs/story/common.js and `data` as JSON."""
    page = (STORY_DIR / template).read_text()
    text = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")  # never closes the script element early
    for marker, content in (("/*COMMON_CSS*/", (STORY_DIR / "common.css").read_text()),
                            ("/*COMMON_JS*/", (STORY_DIR / "common.js").read_text()),
                            ("/*DATA*/", text)):
        if page.count(marker) != 1:
            raise ValueError(f"{template} must contain {marker} exactly once")
        page = page.replace(marker, content)
    return page
