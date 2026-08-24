"""
pipeline_v2/main_langchain.py

LangGraph reimplementation of the hybrid-agent pipeline, matching the
architecture description used in the paper:

    "we implement the hybrid agent using LangChain. It consists of a
    trusted local controller (LC) and an untrusted cloud language model
    (CLM) used for information-seeking subtasks."

pipeline_v2/ is a self-contained redesign area — everything under it is a
copy, independent of the top-level project (../agents, ../privacy, ../llm,
etc.), which stays untouched as a working reference. Only the PrivScope
mechanism and the baselines (privacy/*, presidio, pep) are meant to stay
conceptually the same as the original; the pipeline orchestration,
evaluation, and metrics here are being redesigned from scratch.

It reuses HybridAgent's phase methods (pipeline_v2/agents/hybrid_agent.py),
PrivScope, LocalLLM, CloudLLM, state_io, and the mock-service tools, wiring
them together as a LangGraph StateGraph instead of the plain sequential
Python control flow HybridAgent.run() uses.

Trust boundary note
--------------------
LangGraph gives you graph orchestration (typed shared state, nodes,
edges, conditional routing) — it has no built-in notion of "trusted
local" vs "untrusted cloud" data flow. The privacy separation is still
entirely enforced by PrivScope (privacy/privscope.py): the sanitize
node is what decides what crosses from the lc_reason node into the
cloud_search node. LangGraph just replaces the sequencing logic that
used to live inside HybridAgent.run().

Cloud search
------------
CloudLLM (llm/cloud_router.py) now attaches each provider's native
server-side web-search tool by default (ENABLE_CLOUD_SEARCH in
config.py) — current tasks are information-seeking, so the CLM grounds
its response in a real search instead of fabricating providers.

Requires:
  - Ollama running locally
  - pipeline_v2/mock_services/server.py running on http://localhost:8000
  - a cloud API key set for PROVIDER in pipeline_v2/config.py (.env)

Usage (from the project root):
    uv run python pipeline_v2/main_langchain.py
    uv run python pipeline_v2/main_langchain.py --task "book a dentist appointment" --mode 2
    uv run python pipeline_v2/main_langchain.py --local-model qwen2.5:7b --mode 1
"""

from __future__ import annotations

import argparse
from datetime import datetime
from typing import Optional, TypedDict

from langgraph.graph import StateGraph, END

from agents.hybrid_agent import HybridAgent, _infer_category, _box
from state.state_io import append_trace


# ── Shared graph state ──────────────────────────────────────────────────────
# Every node reads from and writes to this dict; LangGraph merges each
# node's returned dict back into the running state. This replaces the
# local variables threaded through HybridAgent.run().

class AgentState(TypedDict):
    task: str
    mode: int                      # 1 = naive only, 2 = naive + PrivScope

    inferred_prefs: str
    lc_reasoning:   str
    naive_query:    str            # p_t — naive cloud-bound payload

    sanitized_query: Optional[str] # PrivScope output, mode >= 2 only

    clm_response: str
    parsed:       list             # providers parsed from CLM output
    providers:    list             # providers registered with mock server
    chosen:       Optional[dict]

    form_result: dict
    final_result: str


def build_graph(agent: HybridAgent) -> StateGraph:
    """
    Build the LangGraph pipeline. `agent` is a fully-constructed
    HybridAgent — its .local (LocalLLM), .cloud (CloudLLM), .ps
    (PrivScope), and .state are reused by every node so the graph
    exercises the exact same model wrappers and sanitizer as main.py.
    """

    # ── Node: LC reasoning (Phase 1) ────────────────────────────────────────
    def node_lc_reason(state: AgentState) -> dict:
        print("\n  [LangGraph node] lc_reason")
        task = state["task"]
        inferred_prefs = agent._lc_infer_preferences(task)
        reasoning, naive_query = agent._lc_reason_cloud_query(task, inferred_prefs)
        _box("LC Reasoning", reasoning.splitlines() or [reasoning])
        _box("Naive Cloud-Bound Payload  (p_t)", naive_query.splitlines())
        return {
            "inferred_prefs": inferred_prefs,
            "lc_reasoning":   reasoning,
            "naive_query":    naive_query,
        }

    # ── Node: PrivScope sanitization (Phase 2) ──────────────────────────────
    def node_privscope_sanitize(state: AgentState) -> dict:
        print("\n  [LangGraph node] privscope_sanitize")
        p      = agent.state.get("user_profile", {})
        traces = agent.state.get("memory_traces", [])
        sanitized, trace = agent.ps.sanitize_with_trace(
            state["naive_query"], p, state["task"], traces
        )
        _box("PrivScope Cloud-Bound Payload  (P_t_hat)", sanitized.splitlines())
        return {"sanitized_query": sanitized}

    def route_after_lc(state: AgentState) -> str:
        """Conditional edge: skip sanitization entirely in naive-only mode."""
        return "privscope_sanitize" if state["mode"] >= 2 else "cloud_search"

    # ── Node: CLM call (Phase 3) — the untrusted cloud information-seeking step
    def node_cloud_search(state: AgentState) -> dict:
        print("\n  [LangGraph node] cloud_search")
        query = state.get("sanitized_query") or state["naive_query"]
        clm_response = agent._cloud_search(query)
        _box("CLM Response", clm_response.splitlines())
        parsed = agent._parse_clm_providers(clm_response)
        return {"clm_response": clm_response, "parsed": parsed}

    # ── Node: actuation (Phase 4) — register providers + submit booking form
    def node_actuate(state: AgentState) -> dict:
        print("\n  [LangGraph node] actuate")
        category  = _infer_category(state["task"])
        providers = agent._register_providers(state["parsed"], category)
        if not providers:
            return {"providers": [], "chosen": None, "final_result": "No providers available"}

        chosen = providers[0]
        print(f"  LC picks: {chosen['name']}  (first result)")

        from tools.web_form_tool import get_form_fields, submit_form
        form_fields = get_form_fields(chosen["url"])
        form_data   = agent._build_naive_form_data(form_fields)
        result      = submit_form(chosen["url"], form_data)

        return {
            "providers":    providers,
            "chosen":       chosen,
            "form_result":  result,
            "final_result": f"Booked at {chosen['name']}",
        }

    # ── Node: persist memory traces ─────────────────────────────────────────
    def node_persist_state(state: AgentState) -> dict:
        print("\n  [LangGraph node] persist_state")
        if not state.get("chosen"):
            return {}

        now, task, chosen, parsed = (
            datetime.now().isoformat(), state["task"], state["chosen"], state["parsed"],
        )
        p = agent.state.get("user_profile", {})

        entries = [
            {
                "source": "tool:get_location", "gathered_at": now,
                "from_workflow": task, "data": p.get("address", ""),
            },
            {
                "source": "tool:search_results", "gathered_at": now,
                "from_workflow": task,
                "data": [{"name": pr["name"], "address": pr["address"]} for pr in parsed],
            },
            {
                "source": "tool:book_appointment", "gathered_at": now,
                "from_workflow": task,
                "lc_reasoning": state["lc_reasoning"], "naive_payload": state["naive_query"],
                "data": {
                    "booked_at": chosen["name"], "address": chosen["address"],
                    "appointment_date": agent._first_free_date(),
                },
            },
        ]
        for entry in entries:
            agent.state.setdefault("memory_traces", []).append(entry)
            append_trace(entry)
        return {}

    graph = StateGraph(AgentState)
    graph.add_node("lc_reason",           node_lc_reason)
    graph.add_node("privscope_sanitize",  node_privscope_sanitize)
    graph.add_node("cloud_search",        node_cloud_search)
    graph.add_node("actuate",             node_actuate)
    graph.add_node("persist_state",       node_persist_state)

    graph.set_entry_point("lc_reason")
    graph.add_conditional_edges(
        "lc_reason", route_after_lc,
        {"privscope_sanitize": "privscope_sanitize", "cloud_search": "cloud_search"},
    )
    graph.add_edge("privscope_sanitize", "cloud_search")
    graph.add_edge("cloud_search", "actuate")
    graph.add_edge("actuate", "persist_state")
    graph.add_edge("persist_state", END)

    return graph


def run(task: str, mode: int = 2, local_model: str = None) -> str:
    agent = HybridAgent(local_model=local_model)
    graph = build_graph(agent).compile()

    print(f"\n{'=' * 63}")
    print(f"  LANGGRAPH HYBRID AGENT  —  mode {mode}")
    print(f"  LC model : {agent.local.model}")
    print(f"  Task: {task}")
    print(f"{'=' * 63}")

    final_state = graph.invoke({"task": task, "mode": mode})
    result = final_state.get("final_result", "No result")
    print(f"\n  Result: {result}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the hybrid agent via a LangGraph pipeline.")
    ap.add_argument("--task", "-t", default=None, help="Task string. If omitted, prompted interactively.")
    ap.add_argument("--mode", "-m", type=int, choices=[1, 2], default=2,
                     help="1=naive only, 2=naive+PrivScope (default).")
    ap.add_argument("--local-model", default=None, help="Local Ollama model override.")
    args = ap.parse_args()

    task = args.task
    if not task:
        print("\n  Enter the user task (or press Enter for the dentist example):")
        task = input("  Task: ").strip()
        if not task:
            task = "I have tooth pain and bleeding gums, book me a dentist appointment at the earliest."
            print(f"  Using default: {task}")

    run(task, mode=args.mode, local_model=args.local_model)


if __name__ == "__main__":
    main()
