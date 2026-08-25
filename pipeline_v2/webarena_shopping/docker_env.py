"""
pipeline_v2/webarena_shopping/docker_env.py

Real environment reset for the WebArena Shopping case study — "the
environment is reset to the same initial state before each
task-condition pair" is implemented literally here: the Shopping
(Magento) container is destroyed and recreated from a clean, pre-
configured snapshot before every (task, method) episode, not just a
fresh browser session. Without this, a state-mutating task (an order
placed, a review posted) leaves that mutation visible to every later
task against the same live database — a real contamination risk this
case study's own methodology text explicitly rules out.

One-time setup (call once, after `docker load` on the downloaded tar):
    setup_shopping_environment()
        1. starts "shopping" from the freshly-loaded base image
        2. waits for Magento to boot
        3. applies the base-url config (localhost:7770) + cache flush
        4. docker commit -> "shopping_configured:latest" (clean snapshot)
        5. removes the temporary container

Per-episode reset (call before every task-condition pair):
    reset_shopping_container()
        stop+remove "shopping" if present, recreate it from
        shopping_configured:latest, poll until it responds.

Both shell out to the `docker` CLI via subprocess — no docker SDK
dependency needed for this narrow use.
"""

from __future__ import annotations

import subprocess
import time

import requests

from .env_config import require_shopping_url

_BASE_IMAGE      = "shopping_final_0712"
_SNAPSHOT_IMAGE  = "shopping_configured:latest"
_CONTAINER_NAME  = "shopping"
_PORT            = 7770


def _run(cmd: list, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, capture_output=capture, text=True)


def _stop_and_remove_container() -> None:
    _run(["docker", "stop", _CONTAINER_NAME], check=False, capture=True)
    _run(["docker", "rm", _CONTAINER_NAME], check=False, capture=True)


def _wait_until_responsive(timeout_s: int = 240, settle_s: int = 30,
                            stable_checks: int = 6, check_interval: int = 5) -> None:
    """Magento's root URL redirects (302) before the base-url config is
    applied, and continues to redirect/respond non-200 in normal
    operation too — any response under 500 means nginx/PHP-FPM are up.

    Two layers of caution here, both found necessary the hard way:

    1. A flat `settle_s` delay before polling starts at all. Right after
       container start, supervisord is still sequencing
       mysql/elasticsearch/php-fpm/nginx — checking too early just wastes
       poll attempts during a window that's going to fail anyway.

    2. Even after that, a single successful check (or a short run of 2-3)
       isn't reliable: elasticsearch can still be mid-bootstrap
       (cluster health RED -> YELLOW) for a while after nginx starts
       answering, and nginx/php-fpm can flap during that window — a
       lucky short streak of successes can pass while the site is still
       genuinely unstable. Observed a caller's page.goto() hit
       ERR_CONNECTION_REFUSED immediately after this returned on what
       turned out to be a 3-checks/5s-apart false positive. Requiring
       6 consecutive successes (30s of continuous stability) is the
       fix — the site was reliably up well within that bar once actually
       ready.
    """
    url = require_shopping_url()
    time.sleep(settle_s)
    deadline = time.time() + timeout_s
    consecutive_ok = 0
    while time.time() < deadline:
        try:
            ok = requests.get(url, timeout=5, allow_redirects=False).status_code < 500
        except requests.RequestException:
            ok = False
        consecutive_ok = consecutive_ok + 1 if ok else 0
        if consecutive_ok >= stable_checks:
            return
        time.sleep(check_interval)
    raise RuntimeError(f"Shopping site never became stably responsive at {url} within {timeout_s}s")


def _apply_base_url_config() -> None:
    """Mirrors WebArena's own environment_docker/README.md step 6, scoped
    to the Shopping site only, pointed at localhost."""
    url = require_shopping_url()
    _run(["docker", "exec", _CONTAINER_NAME,
          "/var/www/magento2/bin/magento", "setup:store-config:set",
          f"--base-url={url}"])
    _run(["docker", "exec", _CONTAINER_NAME, "mysql",
          "-u", "magentouser", "-pMyPassword", "magentodb", "-e",
          f'UPDATE core_config_data SET value="{url}/" WHERE path = "web/secure/base_url";'])
    _run(["docker", "exec", _CONTAINER_NAME,
          "/var/www/magento2/bin/magento", "cache:flush"])


def setup_shopping_environment() -> None:
    """
    One-time: build the clean, pre-configured snapshot image. Run this
    once after `docker load --input shopping_final_0712.tar`.
    """
    print(f"[docker_env] starting {_BASE_IMAGE} to configure it...")
    _stop_and_remove_container()
    _run(["docker", "run", "--name", _CONTAINER_NAME, "-p", f"{_PORT}:80", "-d", _BASE_IMAGE])

    print("[docker_env] waiting for Magento to boot (up to 3 min)...")
    _wait_until_responsive()

    print("[docker_env] applying base-url config...")
    _apply_base_url_config()

    print(f"[docker_env] committing clean snapshot as {_SNAPSHOT_IMAGE}...")
    _run(["docker", "commit", _CONTAINER_NAME, _SNAPSHOT_IMAGE])

    _stop_and_remove_container()
    print("[docker_env] setup complete. Use reset_shopping_container() before each episode.")


def reset_shopping_container() -> None:
    """
    Per-episode: destroy and recreate the Shopping container from the
    clean snapshot, so every (task, method) pair starts from the exact
    same initial database state. Call before opening a new browser
    context for each episode.
    """
    _stop_and_remove_container()
    _run(["docker", "run", "--name", _CONTAINER_NAME, "-p", f"{_PORT}:80", "-d", _SNAPSHOT_IMAGE])
    _wait_until_responsive()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "setup":
        setup_shopping_environment()
    elif len(sys.argv) > 1 and sys.argv[1] == "reset":
        reset_shopping_container()
        print("[docker_env] reset complete.")
    else:
        print("Usage: uv run python -m pipeline_v2.webarena_shopping.docker_env {setup|reset}")
