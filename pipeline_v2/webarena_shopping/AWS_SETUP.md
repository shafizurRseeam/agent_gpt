# Running the WebArena Shopping Case Study on AWS EC2

Why this instead of a local machine: see the project history in
`pipeline_v2/README.md` and this file's companion discussion — Docker
Desktop's virtualization layer on macOS and corporate endpoint security on
a managed Windows machine both blocked Playwright-driven browser
connections to the local Docker port, for two different reasons. A plain
Linux EC2 instance removes both: Docker runs natively (no VM boundary
between the browser process and the container), and a personal AWS
account has no IT-managed security agent in the way. This is also the
standard way Playwright + Docker is run in practice (CI systems, etc.),
not an edge case.

## 1. Launch the instance

In the EC2 console:
- **AMI**: Ubuntu Server 24.04 LTS (64-bit x86)
- **Instance type**: `t3a.xlarge` (4 vCPU, 16GB RAM) — matches what
  WebArena's own docs recommend for running their Shopping site
- **Storage**: 300 GB, gp3 — the Shopping image unpacks to ~141GB; this
  leaves real headroom (see `webarena_shopping/README.md` § disk space
  for what happened with too little)
- **Key pair**: create one, download the `.pem` file, keep it safe
- **Security group**: allow SSH (port 22) from **your IP only** — nothing
  else needs to be open; everything (Docker, Playwright, the eval script)
  runs on this same box, so port 7770 never needs to leave the instance
- **Region**: any — this setup doesn't use WebArena's own AMI, so there's
  no region lock

Launch it, wait for it to reach "running", note its public IP or DNS
name.

## 2. Connect

```bash
chmod 400 your-key.pem
ssh -i your-key.pem ubuntu@<instance-public-ip>
```

## 3. Install prerequisites

```bash
sudo apt-get update
sudo apt-get install -y git curl build-essential

# Docker
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
newgrp docker   # or log out and back in — applies the group change

# Ollama
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2

# uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

# Node.js (needed for Claude Code) + Claude Code itself
curl -fsSL https://deb.nodesource.com/setup_lts.x | sudo -E bash -
sudo apt-get install -y nodejs
sudo npm install -g @anthropic-ai/claude-code
```

Verify:
```bash
docker run --rm hello-world
ollama list
uv --version
claude --version
```

## 4. Clone the repo

```bash
git clone https://github.com/shafizurRseeam/agent_gpt.git
cd agent_gpt
git checkout pipeline-v2
```

## 5. Follow `pipeline_v2/README.md` from step 4 onward

Steps 1-3 there (uv, Ollama, model pull) are already done above. Continue
from **step 4 (`.env`)**. The Docker/WebArena section (step 6) is the
same automation already built and tested on Mac — `docker_env.py setup`,
`login_and_save_state()`, `run_webarena_eval.py` — just running on native
Linux this time instead of through Docker Desktop's virtualization layer.

One difference from the Mac/Windows walkthrough: **downloading the tar
directly on this instance is likely faster than it was locally** — AWS's
own bandwidth to the CMU mirror should beat a home connection, and AWS
doesn't charge for inbound transfer. No need to transfer the tar from
your Mac; just download fresh:
```bash
mkdir -p ~/webarena_images && cd ~/webarena_images
curl -o shopping_final_0712.tar http://metis.lti.cs.cmu.edu/webarena-images/shopping_final_0712.tar
docker load --input shopping_final_0712.tar
```

Then continue with `docker_env.py setup`, login, and the eval exactly as
documented.

## 6. Cost discipline

This instance costs money while running, regardless of whether you're
actively using it. When you're done for the day:
```bash
# from your Mac, not the instance
aws ec2 stop-instances --instance-ids <instance-id>
```
or use the EC2 console's Stop action. **Stop**, not just disconnect the
SSH session — the instance keeps billing until it's actually stopped.
`terminate` (also in the console) permanently deletes it, including the
Docker image, once you're fully done with the case study.
