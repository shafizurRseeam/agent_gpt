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


def _wait_until_responsive(timeout_s: int = 180) -> None:
    """Polls for the front controller to answer at all. Pre-config, Magento
    redirects (302) to whatever base_url was baked into the image at build
    time (e.g. the original host that produced the tar) rather than our
    localhost port — following that redirect would hit an unrelated host,
    so redirects are disabled and any non-5xx response counts as up."""
    url = require_shopping_url()
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if requests.get(url, timeout=5, allow_redirects=False).status_code < 500:
                return
        except requests.RequestException:
            pass
        time.sleep(3)
    raise RuntimeError(f"Shopping site never became responsive at {url} within {timeout_s}s")


def _ensure_base_url_serving_correctly() -> None:
    """Confirms the live response actually reflects base_url=localhost
    before moving on, re-flushing cache as needed rather than trusting a
    single flush blindly. Something in this image (behavior observed, exact
    source not fully traced — core_config_data and Magento's own
    `config:show` both report the correct value throughout, yet the served
    response periodically reverts to redirecting at
    http://metis.lti.cs.cmu.edu:7770/, the original build host baked into
    the image; a fresh cache:flush reliably restores correct serving within
    seconds every time this was observed, most likely tied to the every-
    minute `magento cron:run` entry in the container's own crontab
    regenerating cache from something other than core_config_data) — so a
    container fresh off `_wait_until_responsive` cannot be assumed correct
    without this check. Once the host matches, Magento serves 200 directly
    (no redirect at all) — so success is "200 at a URL still on our host",
    not "a redirect"."""
    url = require_shopping_url()
    last_seen = ""
    for _ in range(10):
        try:
            resp = requests.get(url, timeout=15)
            last_seen = f"{resp.status_code} {resp.url}"
            if resp.status_code == 200 and resp.url.rstrip("/").startswith(url.rstrip("/")):
                return
        except requests.RequestException as e:
            last_seen = str(e)
        time.sleep(2)
        _run(["docker", "exec", _CONTAINER_NAME,
              "/var/www/magento2/bin/magento", "cache:flush"])
    raise RuntimeError(
        f"base-url config did not take effect: last response was {last_seen!r} "
        f"instead of 200 at {url!r} after repeated cache flushes"
    )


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
    _ensure_base_url_serving_correctly()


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
    _run(["docker", "exec", _CONTAINER_NAME,
          "/var/www/magento2/bin/magento", "cache:flush"])
    _ensure_base_url_serving_correctly()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "setup":
        setup_shopping_environment()
    elif len(sys.argv) > 1 and sys.argv[1] == "reset":
        reset_shopping_container()
        print("[docker_env] reset complete.")
    else:
        print("Usage: uv run python -m pipeline_v2.webarena_shopping.docker_env {setup|reset}")
