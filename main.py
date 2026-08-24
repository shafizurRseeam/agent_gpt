"""
main.py

Interactive entry point. Prompts for a task, runs HybridAgent end-to-end
(LC reasoning -> privacy baseline(s) -> cloud search -> mock form submission).

Requires:
  - Ollama running locally (LOCAL_MODEL in config.py)
  - mock_services/server.py running on http://localhost:8000
  - a cloud API key set for PROVIDER in config.py (.env)

Usage:
    uv run python main.py
    uv run python main.py --task "book a dentist appointment" --mode 2
    uv run python main.py --local-model llama3.2:1b
"""

import argparse

from agents.hybrid_agent import HybridAgent


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the hybrid agent on a task.")
    ap.add_argument("--task", "-t", default=None, help="Task string. If omitted, prompted interactively.")
    ap.add_argument("--mode", "-m", type=int, choices=[1, 2, 3, 4], default=None,
                     help="1=naive, 2=+PrivScope, 3=+Presidio, 4=+PEP. If omitted, prompted interactively.")
    ap.add_argument("--local-model", default=None, help="Local Ollama model override.")
    args = ap.parse_args()

    task = args.task
    if not task:
        print("\n  Enter the user task (or press Enter for the dentist example):")
        task = input("  Task: ").strip()
        if not task:
            task = "I have tooth pain and bleeding gums, book me a dentist appointment at the earliest."
            print(f"  Using default: {task}")

    agent = HybridAgent(local_model=args.local_model)
    agent.run(task, mode=args.mode)


if __name__ == "__main__":
    main()
