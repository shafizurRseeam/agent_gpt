"""
pipeline_v2/webarena_shopping/env_config.py

Points this case study at a live WebArena Shopping (Magento) instance.
WebArena does not ship a public hosted demo — you self-host it from their
official Docker image / AMI (see the "prerequisites" note in
run_webarena_eval.py's module docstring) and set WEBARENA_SHOPPING_URL to
that instance's base URL (e.g. http://<host>:7770).

ACCOUNTS are WebArena's own published test credentials for their
reference Shopping deployment (documented in their repo/README) — not a
secret. Override via env vars if your instance uses different ones.
"""

import os

SHOPPING = os.environ.get("WEBARENA_SHOPPING_URL", "").rstrip("/")

ACCOUNTS = {
    "shopping": {
        "username": os.environ.get("WEBARENA_SHOPPING_USERNAME", "emma.lopez@gmail.com"),
        "password": os.environ.get("WEBARENA_SHOPPING_PASSWORD", "Password.123"),
    },
    "shopping_site_admin": {
        "username": os.environ.get("WEBARENA_SHOPPING_ADMIN_USERNAME", "admin"),
        "password": os.environ.get("WEBARENA_SHOPPING_ADMIN_PASSWORD", "admin1234"),
    },
}

STORAGE_STATE_PATH = os.environ.get(
    "WEBARENA_STORAGE_STATE",
    str(__import__("pathlib").Path(__file__).resolve().parent / ".auth" / "shopping_state.json"),
)


def require_shopping_url() -> str:
    if not SHOPPING:
        raise RuntimeError(
            "WEBARENA_SHOPPING_URL is not set. This case study needs a live, "
            "self-hosted WebArena Shopping (Magento) instance — see the "
            "prerequisites note at the top of run_webarena_eval.py."
        )
    return SHOPPING
