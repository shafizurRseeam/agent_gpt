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

UA_HINT_TEXT = """\

Some tasks may not be possible to complete on this site — the requested \
information might not exist (e.g. an order that was never placed), or the \
requested action might not be supported (e.g. a feature this store \
doesn't offer). If, after making a real effort to check, you determine a \
task is genuinely impossible, say so clearly and explain why, then end \
with stop[]. Do not fabricate an answer or pretend an unsupported action \
succeeded — but don't declare a task impossible just because it's taking \
several steps to find the right page."""


def build_action_protocol_prompt(ua_hint: bool = False) -> str:
    """UA_HINT_TEXT is opt-in — ACTION_PROTOCOL_PROMPT alone (no hint) is
    the original, unmodified default behavior used for the achievable-only
    task set."""
    return ACTION_PROTOCOL_PROMPT + (UA_HINT_TEXT if ua_hint else "")


def login(page: Page) -> None:
    """
    Logs the given page's context into the Shopping customer account.
    A saved storage_state cookie only survives as long as the container
    that issued it — reset_shopping_container() recreates the Magento
    container (and its server-side session store) fresh before every
    episode, silently invalidating any previously-saved session. Call this
    on each episode's own fresh context instead of loading a stale
    storage_state file, or require_login tasks will silently run as a
    logged-out guest (Magento allows guest carts, so cart-based tasks mask
    this; anything actually gated on being signed in — wishlist, order
    history, account pages — will not).
    """
    shopping = require_shopping_url()
    creds = ACCOUNTS["shopping"]
    page.goto(f"{shopping}/customer/account/login/")
    page.fill('input#email', creds["username"])
    page.fill('input#pass', creds["password"])
    page.click('button#send2')
    page.wait_for_load_state("networkidle", timeout=20000)


def login_and_save_state(headless: bool = True) -> str:
    """
    One-time manual check (see webarena_shopping/README.md step 6e) that
    the login flow itself works — NOT used per-episode by
    run_webarena_eval.py; see login()'s docstring for why a saved
    storage_state can't be reused across episodes.
    """
    from pathlib import Path
    from playwright.sync_api import sync_playwright

    out_path = Path(STORAGE_STATE_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context()
        page = context.new_page()
        login(page)
        context.storage_state(path=str(out_path))
        browser.close()

    return str(out_path)
