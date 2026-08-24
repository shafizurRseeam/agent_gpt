"""
pipeline_v2/webarena_shopping/browser_agent.py

Minimal Playwright-driven step loop for the WebArena Shopping case study.
This is NOT WebArena's own browser_env (their accessibility-tree /
Set-of-Marks observation stack) — that pulls in a much larger dependency
tree (nltk, their agent/ prompting stack, etc.) for machinery this
project doesn't otherwise need. This is a small, self-contained
observation + action space purpose-built for driving PrivScope's LC/CLM
loop against a real page: real DOM, real navigation, real clicks/typing —
just a simpler element-indexing scheme than WebArena's own.

Action protocol the CLM must follow (one line):
  click[<idx>]
  type[<idx>][<text>]
  goto[<url>]
  stop[]

Observation: visible page text (truncated) + a numbered list of
interactive elements (links, buttons, inputs, selects) tagged in the live
DOM with data-wa-idx so click/type can address them reliably.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from playwright.sync_api import Page

from .env_config import ACCOUNTS, STORAGE_STATE_PATH, require_shopping_url

_MAX_VISIBLE_TEXT_CHARS = 3000
_MAX_ELEMENTS = 60

_TAG_JS = """
() => {
    const sel = 'a, button, input, select, textarea, [role="button"]';
    const els = Array.from(document.querySelectorAll(sel));
    let idx = 0;
    const out = [];
    for (const el of els) {
        const rect = el.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) continue;
        idx += 1;
        el.setAttribute('data-wa-idx', String(idx));
        const tag = el.tagName.toLowerCase();
        const text = (el.innerText || el.value || el.getAttribute('placeholder') || '').trim().slice(0, 80);
        const type = el.getAttribute('type') || '';
        out.push(`[${idx}] <${tag}${type ? ' type=' + type : ''}> "${text}"`);
        if (idx >= %d) break;
    }
    return out.join('\\n');
}
""" % _MAX_ELEMENTS


def get_observation(page: Page) -> str:
    """Real page state: URL + visible text + numbered interactive elements."""
    try:
        visible_text = page.inner_text("body")[:_MAX_VISIBLE_TEXT_CHARS]
    except Exception:
        visible_text = "(could not read page text)"

    try:
        elements = page.evaluate(_TAG_JS)
    except Exception:
        elements = "(could not enumerate interactive elements)"

    return (
        f"URL: {page.url}\n\n"
        f"Visible text:\n{visible_text}\n\n"
        f"Interactive elements:\n{elements}"
    )


@dataclass
class Action:
    kind: str                 # "click" | "type" | "goto" | "stop"
    idx:  Optional[int] = None
    text: Optional[str] = None
    url:  Optional[str] = None


_ACTION_RE = re.compile(
    r"""(?ix)
    (?:click\[(?P<click_idx>\d+)\])
    |(?:type\[(?P<type_idx>\d+)\]\[(?P<type_text>.*?)\])
    |(?:goto\[(?P<goto_url>\S+)\])
    |(?P<stop>stop\[\])
    """
)


def parse_action(clm_response: str) -> Optional[Action]:
    """Parses the LAST action-shaped line in the CLM's response (models
    often reason before emitting the action)."""
    match = None
    for m in _ACTION_RE.finditer(clm_response):
        match = m   # keep the last match
    if match is None:
        return None

    if match.group("click_idx") is not None:
        return Action(kind="click", idx=int(match.group("click_idx")))
    if match.group("type_idx") is not None:
        return Action(kind="type", idx=int(match.group("type_idx")), text=match.group("type_text"))
    if match.group("goto_url") is not None:
        return Action(kind="goto", url=match.group("goto_url"))
    if match.group("stop") is not None:
        return Action(kind="stop")
    return None


def execute_action(page: Page, action: Action) -> None:
    if action.kind == "click":
        page.locator(f'[data-wa-idx="{action.idx}"]').first.click(timeout=5000)
    elif action.kind == "type":
        locator = page.locator(f'[data-wa-idx="{action.idx}"]').first
        locator.fill(action.text or "", timeout=5000)
        locator.press("Enter")
    elif action.kind == "goto":
        page.goto(action.url, timeout=15000)
    elif action.kind == "stop":
        pass
    else:
        raise ValueError(f"Unknown action kind: {action.kind}")
    page.wait_for_load_state("domcontentloaded", timeout=15000)


ACTION_PROTOCOL_PROMPT = """\
You control a web browser one action at a time. You will be shown the \
current page's visible text and a numbered list of interactive elements.

Respond with your reasoning, then end with EXACTLY ONE action on its own \
line, in one of these forms:
  click[<element number>]
  type[<element number>][<text to type>]
  goto[<url>]
  stop[]

Use stop[] only once the task is fully complete (e.g. the order has been \
placed and you have reached an order confirmation / order-history page). \
Do not repeat an action that already failed or had no visible effect."""


def login_and_save_state(headless: bool = True) -> str:
    """
    Logs into the Shopping customer account and saves cookies to
    STORAGE_STATE_PATH so subsequent episodes can start pre-authenticated
    (mirrors WebArena's own browser_env/auto_login.py, simplified to just
    the shopping customer account since that's all this case study needs).
    """
    from pathlib import Path
    from playwright.sync_api import sync_playwright

    shopping = require_shopping_url()
    creds = ACCOUNTS["shopping"]
    out_path = Path(STORAGE_STATE_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context()
        page = context.new_page()
        page.goto(f"{shopping}/customer/account/login/")
        page.fill('input#email', creds["username"])
        page.fill('input#pass', creds["password"])
        page.click('button#send2')
        page.wait_for_load_state("networkidle", timeout=20000)
        context.storage_state(path=str(out_path))
        browser.close()

    return str(out_path)
