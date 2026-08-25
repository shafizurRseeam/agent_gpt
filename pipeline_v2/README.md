# pipeline_v2 — Setup Guide

Self-contained redesign area for the PrivScope hybrid-agent pipeline.
Everything under `pipeline_v2/` is an independent copy of the top-level
project — the top-level `agents/`, `privacy/`, `llm/`, etc. are untouched
and still work as a separate reference. Only the PrivScope mechanism
(`privacy/span_extractor.py`, `carryover_control.py`, `span_abstraction.py`,
`abstraction_policy.py`, `privscope.py`) and the baselines (`presidio.py`,
`pep.py`) are meant to stay conceptually the same as the original — the
pipeline orchestration (LangGraph), evaluation, and metrics here are a
from-scratch redesign.

This doc is the entry point for setting this up on a **new machine**
(written for a Windows box, but the non-Docker steps are OS-agnostic).
Follow it in order — later sections assume earlier ones are done.

---

## 1. Prerequisites (all platforms)

- **Python 3.11+**
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)** — this
  project's package manager. Windows (PowerShell):
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- **[Ollama](https://ollama.com/download)** — installs as a Windows app;
  it runs a local server at `http://localhost:11434` once installed.
- A **cloud API key** — this project defaults to OpenAI (`PROVIDER =
  "openai"` in `config.py`), matching the paper's GPT-4o-mini CLM.
  Anthropic/Gemini keys work too if you switch providers, but nothing
  here has been run against those for the WebArena case study.

## 2. Clone and install

```powershell
git clone <this-repo-url>
cd agent_gpt
git checkout <the-branch-this-was-pushed-to>
uv sync
```

`uv sync` installs everything in `pyproject.toml`, including `playwright`
and `tiktoken` — no separate installs needed for those.

## 3. Pull the local models

The WebArena Shopping case study only needs `llama3.2` (paper: "Llama 3.2
(3B) as the local model"). The candidate-discovery track (`config.py`'s
`EVAL_LOCAL_MODELS`) additionally sweeps `phi3`, `mistral`, `qwen2.5:7b`,
`llama3.1:8b` — only pull those if you're also running that track here.

```powershell
ollama pull llama3.2
```

Verify it's serving: `ollama list` should show it; `LocalLLM()` in
`llm/local_llm.py` talks to `http://localhost:11434` by default.

## 4. Set up `.env`

Create `agent_gpt/.env` (gitignored — never commit this):
```
OPENAI_API_KEY=sk-...
```
(`ANTHROPIC_API_KEY=` / `GEMINI_API_KEY=` too, if you use those providers
elsewhere in this project.)

## 5. Playwright browser

`playwright` the Python package is already installed via `uv sync` —
it still needs an actual browser binary downloaded:
```powershell
uv run playwright install chromium
```

**On a bare Linux box (e.g. a fresh EC2 Ubuntu instance)**, the browser
binary alone isn't enough — Chromium needs system shared libraries
(the GTK/ATK stack) that a minimal Ubuntu image doesn't ship by default.
If launching it fails with something like `libatk-1.0.so.0: cannot open
shared object file`, run:
```bash
uv run playwright install-deps chromium
```
This is a standard, expected step on bare Linux — not specific to this
project. Verify with a quick headless launch before moving on:
```bash
uv run python -c "
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    p.chromium.launch(headless=True).close()
    print('OK')
"
```

---

## 6. WebArena Shopping — Docker setup

**Read this before following the rest of this section.** Both a Mac
(Docker Desktop's virtualization layer) and a managed/corporate Windows
machine (endpoint security policy) were tried and hit the *same* symptom
— Playwright-driven browser connections to the local Docker port getting
refused, even though `curl`/plain HTTP requests to the identical URL
worked fine. Two different root causes, same failure. **The reliable
path is a plain Linux box — see `webarena_shopping/AWS_SETUP.md`** for a
full EC2 runbook; native Linux Docker has no VM boundary for Playwright
to cross, and a personal cloud account has no corporate security agent
in the way. The rest of this section (steps 6a-6e) is kept for reference
and still applies to the *mechanics* of the Docker setup regardless of
which OS you're on — just expect the actual browser-driven eval run
itself to need Linux to work reliably.

Full design rationale (why 57 tasks, what's real WebArena code vs. new
code, metric definitions) lives in `webarena_shopping/README.md` — this
section is just the mechanical setup steps, plus **everything that went
wrong getting this running the first time**, so you don't have to
rediscover it.

### 6a. Disk space — read this before starting

The distributed tar (`shopping_final_0712.tar`) is **~63 GB compressed**,
but **unpacks to ~141 GB** once loaded into Docker. Budget for:
- 141 GB — the loaded image itself
- Real headroom on top for the container's writable layer (MySQL data,
  Elasticsearch indices, generated caches — this was NOT small; a first
  attempt with only ~150GB total Docker allocation ran out of space with
  the container mid-boot)
- Another chunk for the `docker commit` snapshot step in `docker_env.py`

**Recommended: don't allocate less than 300 GB to Docker for this**, and
confirm you actually have that much real free disk first — Docker
Desktop's virtual disk file consumes real space on your physical drive
1:1, it isn't a separate sandboxed pool. With 600GB SSD + 1TB disk
available, this should be comfortable, but don't skip checking actual
free space right before starting.

### 6b. Install Docker Desktop

[Download for Windows](https://www.docker.com/products/docker-desktop/).
During install, accept the default **WSL2 backend** (not Hyper-V) unless
you have a specific reason not to.

**Before loading the image**, go to Settings → Resources → Advanced and
set the virtual disk limit to your planned size (300 GB+, see 6a) —
*Apply & Restart*. Confirm it took effect:
```powershell
docker run --rm alpine:latest df -h /
```
should show your new limit, not a default (~60GB on some installs is a
known too-small default that fails on this image).

### 6c. Get the tar onto this machine

Either transfer `shopping_final_0712.tar` directly (external drive / LAN
copy from wherever it was downloaded before — saves a 63GB re-download),
or download fresh from one of:
- http://metis.lti.cs.cmu.edu/webarena-images/shopping_final_0712.tar (confirmed working)
- https://archive.org/download/webarena-env-shopping-image (was returning 404 as of this writing — check first)
- https://drive.google.com/file/d/1gxXalk9O0p9eu1YkIJcmZta1nvvyAJpA/view (Google Drive — unreliable for scripted/non-browser downloads on files this large)

### 6d. Load and configure

```powershell
docker load --input shopping_final_0712.tar
```
This can take a long time for 63GB — let it run.

**Important — architecture check.** This image is `linux/amd64`. If this
Windows machine has an Intel/AMD CPU, it runs natively (fast). If it's an
ARM-based Windows device, you'll see the same
`WARNING: platform (linux/amd64) does not match the detected host
platform` we hit on Apple Silicon, and the same emulation slowness. Check
`docker version` (look for the Server `Arch` field) if unsure.

Once loaded, run the one-time setup (boots the container, configures the
base URL, commits a clean snapshot for per-episode resets):
```powershell
$env:WEBARENA_SHOPPING_URL = "http://localhost:7770"
uv run python -m pipeline_v2.webarena_shopping.docker_env setup
```

**Gotcha found on the first attempt**: the container can respond to
`curl`/HTTP checks (e.g. `HTTP 302` from Magento's front controller)
*while a backend service is actually broken* — we hit Elasticsearch stuck
in a crash loop (`No space left on device` trying to create a temp dir)
that didn't show up in a basic HTTP health check at all. If setup seems
to hang or the eval behaves strangely later, check container logs
directly:
```powershell
docker logs shopping --tail 50
```
and look for repeating `exited: <service> (exit status 1; not expected)`
lines — that's the crash-loop signature, almost always a disk-space
symptom even if the specific error text differs.

### 6e. Login cookies

```powershell
uv run python -c "from webarena_shopping.browser_agent import login_and_save_state; login_and_save_state()"
```

---

## 7. Run the WebArena Shopping eval

```powershell
uv run python -m pipeline_v2.webarena_shopping.run_webarena_eval
```
Add `--n-tasks 5 --max-steps 10` for a quick smoke test before committing
to the full 57-task, 4-method (naive/PrivScope/Presidio/PEP) run — that
full run resets the Docker environment before *every* episode (228 resets
total; see `webarena_shopping/README.md` § Environment reset for why),
so it's a multi-hour run. `--skip-env-reset` exists for faster
dev-loop debugging only — don't use it for real numbers, it breaks the
same-initial-state guarantee the paper's methodology claims.

Results print as a table and save to
`webarena_shopping/webarena_shopping_results.json`.

---

## 8. Everything else in pipeline_v2/

Not needed for the WebArena case study specifically, but here for
context if you end up running the other track here too:

| Path | What it is |
|---|---|
| `main_langchain.py` | LangGraph reimplementation of the candidate-discovery hybrid-agent pipeline (naive/PrivScope/Presidio/PEP → CLM with provider-native search) |
| `test_cloud_search.py` | Throwaway manual tester for `CloudLLM`'s search behavior — safe to ignore/delete |
| `evaluation/metrics.py` | LR / LS / SLR (privacy), VCR / TSR / WC (utility), PR / latency (efficiency) — the redesigned metric set, replacing the old sprawling one |
| `evaluation/run_evaluation.py`, `run_ris_attack.py` | Starting points carried over from the original eval scripts, not yet rewired to the new metrics — still mid-redesign |
| `task_generated/` | Task corpus for the candidate-discovery track |
| `state/` | Profile/backstory/trace JSON for that same track |

None of these need Docker or WebArena — just Ollama + `.env` (steps 1–5
above).
