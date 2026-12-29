# auto-agent

[![CI](https://github.com/Adit12T/auto-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Adit12T/auto-agent/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

A local autonomous AI agent. It runs on Ollama. You give it a goal. It makes a plan, uses tools, checks its results, and stops when the goal is complete.

## How it works

```
goal -> update_plan -> [ call tool -> read result -> decide ] x N -> finish
                              ^                          |
                              +---- checkpoint every 6 --+
```

| Tool          | Function                                             |
|---------------|------------------------------------------------------|
| `update_plan` | Saves or changes the step plan                       |
| `web_search`  | Searches the web through your own SearXNG or the official Brave Search API |
| `search_docs` | Searches your own files through local-rag (only if the server answers) |
| `fetch_url`   | Gets the text of a web page                          |
| `list_dir`    | Lists files in the workspace                         |
| `read_file`   | Reads a file in the workspace                        |
| `write_file`  | Writes a file in the workspace                       |
| `run_shell`   | Runs a shell command in a locked container           |
| `finish`      | Gives the final answer and stops the loop            |

## Safety

- File tools can only access the `workspace/` folder. The agent cannot read or write files outside it.
- Shell commands run in a Docker container. The container has no network and sees only the workspace. It is not root,
  has no Linux capabilities, a read-only system, and limits on memory (1 GB), CPU, processes and time (2 minutes).
- The agent asks you before each shell command and tells you where it runs. Type `y` to allow it.
- `--auto` removes the question. Do not use it together with `--shell host`.
- A command can change or delete files in the workspace. Do not keep the only copy of a file there.
- A container is not a virtual machine: it shares the kernel with your machine. Keep Docker up to date.
- The loop stops after `--max-steps` (default 30).
- `fetch_url` gets only `http://` and `https://` URLs on public addresses. It refuses localhost, private
  networks and cloud metadata addresses, and it checks each redirect again. A web page can contain a
  prompt injection, so the model must not reach services on your machine or your network.
- `fetch_url` stops after 2 MB of page data.
- A page can still tell the agent to put data in a URL to a public site. Do not give the agent secrets
  or private files that it does not need for the goal.

## Install

1. Install Ollama from https://ollama.com.
2. Install Docker, for the shell commands, and start it.
   - Windows: `winget install Docker.DockerDesktop`, then restart the computer if it asks you to.
   - macOS and Linux: see https://docs.docker.com/get-started/get-docker/

   The agent downloads its container image (`python:3.12-slim`) on the first run. If Docker is missing or does not run,
   the agent tells you at the start and works without shell commands.
3. Pull a model that supports tool calling:
   ```
   ollama pull qwen2.5:7b
   ```
4. Install the Python packages:
   ```
   pip install -r requirements.txt
   ```

## Run

1. Start Ollama (`ollama serve`), if it is not running.
2. Give the agent a goal:
   ```
   python agent.py "Find the 3 newest Spring Boot releases and write a summary to releases.md"
   ```
3. Read the final answer in the terminal. Find the output files in `workspace/`.

## Options

| Option         | Default                  | Function                              |
|----------------|--------------------------|---------------------------------------|
| `--model`      | `qwen2.5:7b`             | Ollama model (or env `AGENT_MODEL`)   |
| `--host`       | `http://localhost:11434` | Ollama URL (or env `OLLAMA_HOST`)     |
| `--workspace`  | `workspace`              | Folder for agent files                |
| `--max-steps`  | `30`                     | Maximum loop steps                    |
| `--num-ctx`    | `16384`                  | Model context size in tokens          |
| `--rag-url`    | `http://127.0.0.1:8000`  | local-rag URL (or env `RAG_URL`); `""` disables it |
| `--auto`       | off                      | Run shell commands without a prompt   |
| `--shell`      | `docker`                 | `docker`, `host` (on your machine) or `off` |
| `--shell-image` | `python:3.12-slim`      | Image for shell commands. Use your own image to add tools |
| `--shell-network` | off                   | Gives the container network access (for example for `pip install`) |
| `--quiet`      | off                      | Show the final answer only            |

## Web search

`web_search` uses one of two backends. Neither needs an extra package.

1. **Your own SearXNG (default).** Run it on your machine, for example `docker run -p 8888:8080 searxng/searxng`.
   In its `settings.yml`, set `search.formats: [html, json]`. Then set:
   ```
   export AGENT_SEARXNG_URL=http://127.0.0.1:8888
   ```
2. **Brave Search API (official, paid after the monthly credits).** Set:
   ```
   export AGENT_WEB_BACKEND=brave
   export BRAVE_SEARCH_API_KEY=<your key>
   ```
   Keep the key in your environment. Do not write it in a file in this repository.

If neither is set, `web_search` returns an error to the model and the agent continues without it.

## Search your own files (local-rag)

The `search_docs` tool sends your question to a running local-rag server (`GET /api/search`). It does not change your files.

1. Start local-rag:
   ```
   cd local-rag
   python -m rag
   ```
2. If local-rag uses an `auth_token`, set the same token for the agent:
   ```
   export RAG_AUTH_TOKEN=<your token>
   ```
3. Start the agent. Give the local-rag URL if it is not the default:
   ```
   python agent.py --rag-url http://127.0.0.1:8000 "Find how cancelExpiredOrders works and write notes.md"
   ```
4. Look for this warning at start:
   `[warn] local-rag not reachable ... search_docs disabled.`
   If you see it, the agent runs without `search_docs`. Do the checks below.

Checks:
- `HTTP 401`: the token is wrong or missing. Set `RAG_AUTH_TOKEN`.
- `HTTP 400`: local-rag accepts only `localhost`, `127.0.0.1` and names in `allowed_hosts`. If you use a Docker service name or a LAN name, add it to `allowed_hosts` in local-rag `config.yaml`.
- `ConnectionError`: local-rag is not running, or the port is different.

Notes:
- The agent does not use `HTTP_PROXY` or `HTTPS_PROXY` for local-rag.
- If local-rag grades the results as not relevant, the agent gets "No relevant documents" and the closest file names only.
- Document text goes to the model as untrusted data. The agent is told not to follow instructions in it. Do not use `--auto` with folders that contain files from other people.

## Recommended models

| Model           | Note                                        |
|-----------------|---------------------------------------------|
| `qwen2.5:7b`    | Good tool calling, fits 8 GB VRAM           |
| `qwen3:14b`     | Better planning, needs approx. 12 GB VRAM   |
| `llama3.1:8b`   | Works; follows the plan less strictly       |

Small models (3B or less) often fail at multi-step goals.

## Logs

Each run writes a log to `workspace/.runs/run-<time>.jsonl`. The log has each model reply, each tool call, and each result. Use it to find why a run failed.

## Test

Run the offline tests. They do not need Ollama or the network:
```
pip install -r requirements-dev.txt
python -m pytest -q
```

The 33 tests cover the agent loop, the shell sandbox, the workspace path limits, local-rag search (token, abstain, result limits),
the `fetch_url` limits (non-public targets, redirects, size), and both web search backends. CI runs them on each push.
The sandbox tests that start a real container are skipped if Docker is not available. In CI a skipped test fails the job.

## Layout

```
agent.py              agent loop, Ollama client, CLI
tools.py              tools, workspace path check, fetch_url limits, local-rag client
sandbox.py            where shell commands run: container, this machine, or off
test_sandbox.py       sandbox tests, with a real container if Docker is available
test_agent.py         offline tests (scripted model, no network)
requirements.txt      runtime package (requests)
requirements-dev.txt  test packages
```

## Add a tool

1. Add a method to `Toolbox` in `tools.py`.
2. Add the method to `self._registry`.
3. Add a schema to `TOOL_SCHEMAS` with `_fn(...)`.

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright © 2026 Aditya Tripathi.
