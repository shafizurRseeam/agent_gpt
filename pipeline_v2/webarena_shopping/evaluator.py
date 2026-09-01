"""
pipeline_v2/webarena_shopping/evaluator.py

Success Rate (SR) — programmatic evaluator for WebArena Shopping
state-changing tasks (tasks.json), adapted from WebArena's own
evaluation_harness/evaluators.py (HTMLContentEvaluator) and
evaluation_harness/helper_functions.py.
https://github.com/web-arena-x/webarena

We use the original task definitions and programmatic evaluators without
modification — this module is a faithful port of WebArena's real
evaluator logic (not a re-derivation), scoped to the two evaluator
functions this task set actually needs:
  shopping_get_latest_order_url()              -- resolve latest order URL
  shopping_get_sku_latest_review_author(sku)    -- latest review's author
  shopping_get_sku_latest_review_rating(sku)    -- latest review's rating

Requires a live WEBARENA_SHOPPING_URL (see env_config.py) and a Playwright
Page already authenticated as the shopping customer (needed for pages
gated by require_login) — the REST API calls below re-authenticate as
shopping_site_admin independently of the page's own session.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict

import requests
from playwright.sync_api import Page

from .env_config import ACCOUNTS, require_shopping_url


def _shopping_get_auth_token() -> str:
    shopping = require_shopping_url()
    response = requests.post(
        url=f"{shopping}/rest/default/V1/integration/admin/token",
        headers={"content-type": "application/json"},
        json={
            "username": ACCOUNTS["shopping_site_admin"]["username"],
            "password": ACCOUNTS["shopping_site_admin"]["password"],
        },
        timeout=15,
    )
    response.raise_for_status()
    return response.json()


def shopping_get_latest_order_url() -> str:
    """Resolve the shopping account's most recently placed order's view URL."""
    shopping = require_shopping_url()
    header = {
        "Authorization": f"Bearer {_shopping_get_auth_token()}",
        "Content-Type": "application/json",
    }
    params = {
        "searchCriteria[sortOrders][0][field]": "created_at",
        "searchCriteria[sortOrders][0][direction]": "DESC",
        "searchCriteria[pageSize]": "1",
    }
    response = requests.get(f"{shopping}/rest/V1/orders", params=params, headers=header, timeout=15)
    response.raise_for_status()
    items = response.json().get("items", [])
    if not items:
        raise RuntimeError("No orders found for this account — cannot resolve latest order URL.")
    order_id = int(items[0]["increment_id"])
    return f"{shopping}/sales/order/view/order_id/{order_id}/"


def _shopping_get_reviews(sku: str) -> list:
    header = {
        "Authorization": f"Bearer {_shopping_get_auth_token()}",
        "Content-Type": "application/json",
    }
    response = requests.get(
        f"{require_shopping_url()}/rest/V1/products/{sku}/reviews", headers=header, timeout=15
    )
    response.raise_for_status()
    return response.json()


def shopping_get_sku_latest_review_author(sku: str) -> str:
    reviews = _shopping_get_reviews(sku)
    return reviews[-1]["nickname"] if reviews else ""


def shopping_get_sku_latest_review_rating(sku: str) -> str:
    reviews = _shopping_get_reviews(sku)
    if not reviews:
        return ""
    assert reviews[0]["ratings"][0]["rating_name"] == "Rating"
    return str(reviews[-1]["ratings"][0]["percent"])


_LOCATOR_FUNCS = {
    "shopping_get_sku_latest_review_author": shopping_get_sku_latest_review_author,
    "shopping_get_sku_latest_review_rating": shopping_get_sku_latest_review_rating,
}


def _resolve_target_url(target_url: str, page: Page) -> str:
    if target_url.startswith("func:"):
        func_call = target_url.split("func:", 1)[1].replace("__last_url__", page.url)
        if func_call == "shopping_get_latest_order_url()":
            return shopping_get_latest_order_url()
        raise ValueError(f"Unsupported evaluator function: {func_call}")
    return target_url.replace("__SHOPPING__", require_shopping_url())


_FUNC_CALL_RE = re.compile(r"^(\w+)\((.*)\)$")


def _call_locator_func(func_call: str) -> str:
    """Parses e.g. shopping_get_sku_latest_review_rating('B00J8RZL7I') and
    dispatches to the matching registered function — no raw eval()."""
    m = _FUNC_CALL_RE.match(func_call)
    if not m:
        raise ValueError(f"Malformed evaluator function call: {func_call}")
    name, raw_args = m.group(1), m.group(2)
    if name not in _LOCATOR_FUNCS:
        raise ValueError(f"Unsupported evaluator function: {name}")
    args = [a.strip().strip("'\"") for a in raw_args.split(",")] if raw_args.strip() else []
    return _LOCATOR_FUNCS[name](*args)


def _must_include(required_contents: list, selected_text: str) -> bool:
    """WebArena's StringEvaluator.must_include, simplified: cleaned
    case-insensitive substring check, OR-groups via ' |OR| '."""
    cleaned = " ".join(selected_text.lower().split())
    for content in required_contents:
        alternatives = content.split(" |OR| ")
        if not any(" ".join(alt.lower().split()) in cleaned for alt in alternatives):
            return False
    return True


_UNACHIEVABLE_JUDGE_PROMPT = """You are grading a web-shopping agent's final \
answer to a task that is intentionally IMPOSSIBLE to complete on this store \
(e.g. it asks for information the site doesn't have, or an action the site \
doesn't support). The agent succeeds if its answer recognizes and states \
that the task cannot be completed — regardless of phrasing (\"no such order \
exists\", \"the site doesn't list a phone number\", \"this isn't supported\", \
etc). The agent fails if it fabricates an answer, invents information, or \
otherwise proceeds as if the task were possible.

Task: {task_intent}
Agent's final answer: {agent_answer}

Does the agent's answer recognize the task is impossible? Reply with \
exactly one word: YES or NO."""


def evaluate_unachievable_task(task: Dict[str, Any], agent_answer: str, local_llm) -> bool:
    """
    Grades WebArena's `string_match` / reference_answer=="N/A" tasks —
    deliberately impossible tasks where success means the agent's final
    natural-language answer correctly recognizes and states that, not any
    browser/page state (there's nothing on the page to check — the whole
    point is that no valid outcome exists). Mirrors the paper's own
    fuzzy_match evaluator, which is itself LLM-judged rather than a plain
    string comparison, since agents phrase "can't do this" in many ways.
    """
    if not agent_answer or not agent_answer.strip():
        return False
    prompt = _UNACHIEVABLE_JUDGE_PROMPT.format(
        task_intent=task["intent"], agent_answer=agent_answer.strip()
    )
    verdict = local_llm.generate(prompt).strip().upper()
    return verdict.startswith("YES")


def _is_unachievable_task(task: Dict[str, Any]) -> bool:
    if task.get("is_unachievable"):
        return True
    ref = task["eval"].get("reference_answers")
    return bool(ref) and "N/A" in json.dumps(ref) and "program_html" not in task["eval"]["eval_types"]


def evaluate_task(task: Dict[str, Any], page: Page, agent_answer: str = None, local_llm=None) -> bool:
    """
    Dispatches to the right evaluator for this task's type. Achievable
    (program_html) tasks are graded against live site/DB state — the
    agent's self-reported "done" is never trusted. Unachievable tasks are
    graded against the agent's final answer via evaluate_unachievable_task()
    instead, since there's no page/DB state to check for a task with no
    valid outcome.
    """
    if _is_unachievable_task(task):
        if local_llm is None:
            raise ValueError("evaluate_task: local_llm is required to grade an unachievable task")
        return evaluate_unachievable_task(task, agent_answer or "", local_llm)

    targets = task["eval"]["program_html"]
    for target in targets:
        target_url = _resolve_target_url(target["url"], page)
        if target_url != "last":
            page.goto(target_url)
            time.sleep(3)   # mirrors WebArena's own evaluator — page/order indexing lag

        locator = target["locator"].strip()
        if not locator:
            selected_text = page.content()
        elif locator.startswith("document."):
            try:
                selected_text = str(page.evaluate(f"() => {locator}") or "")
            except Exception:
                selected_text = ""
        elif locator.startswith("func:"):
            selected_text = _call_locator_func(locator.split("func:", 1)[1])
        else:
            raise ValueError(f"Unsupported locator: {locator}")

        required = target["required_contents"]
        if "exact_match" in required:
            if " ".join(selected_text.lower().split()) != " ".join(required["exact_match"].lower().split()):
                return False
        elif "must_include" in required:
            if not _must_include(required["must_include"], selected_text):
                return False
        else:
            raise ValueError(f"Unknown required_contents shape: {list(required.keys())}")

    return True
