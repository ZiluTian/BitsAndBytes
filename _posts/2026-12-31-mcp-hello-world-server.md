---
title: "[MCP] Setup a hello-world MCP server"
date: 2026-12-31 15:00:00 +0800
permalink: /mcp-hello-world-server/
tags: [mcp, agents, tools, opencode]
description: "One ~25-line Python process, one config entry, three ways to call it: raw JSON-RPC over stdio, a scripted `opencode run`, and inside a live agent session — with the actual request and response bytes. Plus a follow-up generalizing the skeleton to CodeGraph, a real 11-tool semantic-graph server."
---

# [MCP] Setup a hello-world MCP server {: .no_toc}

**On this page**

* placeholder
{:toc}

The Model Context Protocol sounds like infrastructure, but at the transport level it is just **JSON-RPC 2.0 over stdin/stdout**. An MCP server is a program that the agent host spawns as a subprocess, handshakes with, asks "what tools do you have?", and then calls those tools like functions. This post builds the smallest server that is still real — one `echo` tool in ~25 lines of Python — connects it to [OpenCode](https://opencode.ai), and invokes it three different ways, with the actual responses pasted from live runs. Versions used throughout: OpenCode v2.7.0, Python 3.12.11, `mcp` SDK 2.4.1.

## The whole protocol is a few messages

Before any code, here is the entire client↔server conversation. Everything else is packaging:

```text
client → server   initialize              handshake: who am I, what do you speak
client → server   notifications/initialized   (a notification: no id, no response)
client → server   tools/list              what tools exist, with their input schemas
client → server   tools/call              invoke one tool by name with arguments
server → client   one result per request id
```

A stdio server reads **newline-delimited JSON-RPC** from stdin and writes responses to stdout. When stdin hits EOF, the server exits. Keep that shape in mind — section "Call it three ways" exploits it directly.

## Define the server

Two files. `myserver.py`:

```python
"""Minimal hello-world MCP server — stdio transport."""
from mcp.server.mcpserver import MCPServer

server = MCPServer(
    name="hello",
    description="Example server: one echo tool.",
    instructions="Use the echo tool to echo a message back.",
)


@server.tool(description="Return the echo message, optionally uppercased")
def echo(message: str, shout: bool = False) -> dict:
    out = f"echo: {message}"
    return {"result": out.upper() if shout else out}


def main():
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
```

Three things to notice:

- `MCPServer(name=..., description=..., instructions=...)` — the `instructions` string is free text the host can put in the agent's context to tell it how to use this server.
- `@server.tool` turns a plain Python function into an MCP tool. **The input schema is generated from the type hints** — you never hand-write JSON Schema. You will see the generated schema in the `tools/list` response below.
- `server.run(transport="stdio")` *is* the protocol loop: framing, handshake, dispatch. The SDK does all of it; `main()` is one line.

`pyproject.toml` makes it installable and gives you a real executable:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "hello-mcp"
version = "0.1.0"
description = "Minimal hello-world MCP server"
requires-python = ">=3.11"
dependencies = ["mcp>=1.2"]

[project.scripts]
hello-mcp = "myserver:main"

[tool.setuptools]
py-modules = ["myserver"]
```

Install into a disposable venv:

```sh
python3 -m venv .venv
.venv/bin/pip install -e .
# → .venv/bin/hello-mcp now exists as a console script
```

The `[project.scripts]` entry becomes an executable that calls `main()`. Running it bare just sits there reading stdin — which is exactly correct for a stdio server.

## Connect it with OpenCode

One command registers the server — the host will spawn it, run the handshake, and discover its tools:

```sh
opencode mcp add hello --global -- ~/hello-mcp/.venv/bin/hello-mcp
#            ^name     ^-- everything after `--` is the command the host spawns
opencode mcp list
```

```text
✓ hello connected
```

`--global` writes to `~/.config/opencode/opencode.json`; leave it off for project-local config. The entry that got written:

```jsonc
"mcp": {
  "servers": {
    "hello": {
      "type": "local",
      "command": ["/home/ruby.tian/hello-mcp/.venv/bin/hello-mcp"]
    }
  }
}
```

No restart needed: the running OpenCode service watches config files and reconnects on save — the server became usable in already-open sessions within seconds. Other fields you can add per server: `cwd`, `environment` (with `{env:NAME}` substitution — shell `$NAME` is *not* expanded), `disabled: true` to keep an entry without connecting it. Remote servers use the same flow with `--url <endpoint>` instead of a command, and OAuth by default.

## Call it three ways

### 1. Be the client yourself: raw JSON-RPC over stdio

No agent required. Because the transport is newline-delimited JSON on stdin, you can pipe messages in with `printf` and act as your own MCP client:

```sh
printf '%s\n' \
 '{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"cli-demo","version":"1.0"}}}' \
 '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
 '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' \
 '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"echo","arguments":{"message":"hello from the CLI","shout":true}}}' \
 | .venv/bin/hello-mcp
```

The actual responses. `id: 0` — the handshake; the server announces its capabilities and echoes back the `instructions` string:

```text
{
  "jsonrpc": "2.0",
  "id": 0,
  "result": {
    "capabilities": {
      "prompts": {
        "listChanged": false
      },
      "resources": {
        "listChanged": false,
        "subscribe": false
      },
      "tools": {
        "listChanged": false
      }
    },
    "instructions": "Use the echo tool to echo a message back.",
    "protocolVersion": "2025-06-18",
    "serverInfo": {
      "description": "Example server: one echo tool.",
      "name": "hello",
      "version": ""
    }
  }
}
```

`id: 1` — discovery. This `inputSchema` was never written by hand; it was generated from `def echo(message: str, shout: bool = False)`, including the default and the required flag:

```text
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "tools": [
      {
        "description": "Return the echo message, optionally uppercased",
        "inputSchema": {
          "properties": {
            "message": {
              "type": "string"
            },
            "shout": {
              "default": false,
              "type": "boolean"
            }
          },
          "required": [
            "message"
          ],
          "type": "object"
        },
        "name": "echo"
      }
    ]
  }
}
```

`id: 2` — the call. The function's returned dict arrives serialized as text content:

```text
{
  "jsonrpc": "2.0",
  "id": 2,
  "result": {
    "content": [
      {
        "text": "{\"result\":\"ECHO: HELLO FROM THE CLI\"}",
        "type": "text"
      }
    ],
    "isError": false
  }
}
```

The `notifications/initialized` message produced no response — notifications carry no `id`. And when the piped stdin reached EOF, the server exited on its own.

### 2. Scripted agent: `opencode run`

There is no `opencode mcp call` subcommand — `opencode mcp` only has `list / add / auth / logout`. Invocation always goes **through an agent session**; the scripted, non-interactive form is:

```sh
opencode run --archived --auto "Use the hello MCP server's echo tool with message='hello from opencode run' and shout=true. Reply with ONLY the exact text the tool returned."
```

Actual output — the agent first searches the server's namespace to find the tool, then invokes it:

```text
⚙ execute {"code":"const s = await search({query: \"echo\", namespace: \"hello\"});\nreturn s;"}
> build · RadixArk/Qwen4-35B-A3B-NVFP4
⚙ execute {"code":"return await tools.hello.echo({message: \"hello from opencode run\", shout: true});"}
> build · RadixArk/Qwen4-35B-A3B-NVFP4
ECHO: HELLO FROM OPENCODE RUN
```

`--archived` keeps throwaway sessions out of the session list, which makes this shape handy for scripts and CI.

### 3. Inside a live session

Same tool, invoked by the agent mid-conversation through the Code Mode runtime, where each MCP server appears as a namespace:

```text
tools["hello"]["echo"]({ message: "hello server echo tool called directly" })
→ {"result":"echo: hello server echo tool called directly"}
```

By default MCP tools are exposed under Code Mode (`execute`) rather than as first-class tools; a server can opt out with `"codemode": false` in its config entry to expose its tools directly.

## Follow-up: generalizing with CodeGraph

The hello-world proves the protocol; the same skeleton carries real servers. Here is one I query daily — **codegraph** (~300 lines of Python) — which exposes a polyglot semantic graph (C/C++/Python) as MCP tools: tree-sitter structural extraction plus an optional libclang semantic pass, cached per project. Nothing about the client side changes — same `opencode mcp add` registration, same three messages — only the server side grows.

### More tools, same mechanics

The real server's `tools/list` returns **11 tools**:

```text
analyze, status, lookup, dependencies, dependants, blast_radius,
find_references, search, file_impact, cycles, ops
```

Each is still just a decorated function, and schemas still follow type hints — including `Optional`, which becomes `anyOf`. The actual `dependencies` schema:

```text
{
  "properties": {
    "project": { "type": "string" },
    "symbol": { "type": "string" },
    "depth": { "default": 1, "type": "integer" },
    "kinds": {
      "anyOf": [ { "items": {}, "type": "array" }, { "type": "null" } ],
      "default": null
    }
  },
  "required": [ "project", "symbol" ],
  "type": "object"
}
```

Two conventions carry the rest of the weight:

- **`instructions` teaches the workflow.** The handshake response carries a string the host can put into the agent's context. Here it encodes the entire intended usage: *"call `analyze` once on a project (it stores the graph in `<project>/.codegraph`), then use lookup/search/dependencies/dependants/… Symbol ids look like `func:mod.sub.name` … Every answer carries an envelope with generation + limitations; edge confidence (none/bestEffort/proven) says how the fact was derived — proven means compiler-verified."*
- **Return values are structured truth.** Every tool returns `{result, envelope}`: the envelope carries `limitations`, and edges carry per-fact `confidence`. Confidence is data, not a footnote.

### A real trace: analyze → dependencies over raw stdio

A two-file project, to keep the responses small:

```python
# app.py
from utils import helper


def main():
    return helper() + 1
```

```python
# utils.py
def helper():
    return 42
```

Same `printf | server` trick as before, with one twist: keep stdin open between the calls (the EOF race below explains why):

```sh
{ printf '%s\n' \
 '{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"blog-demo","version":"1.0"}}}' \
 '{"jsonrpc":"2.0","method":"notifications/initialized"}'
  sleep 1
  printf '%s\n' \
 '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"analyze","arguments":{"project":"/home/ruby.tian/graph-demo"}}}'
  sleep 4
  printf '%s\n' \
 '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"dependencies","arguments":{"project":"/home/ruby.tian/graph-demo","symbol":"func:app.main","depth":2}}}'
  sleep 4
} | codegraph-mcp
```

The `analyze` response — unwrapped from the same `content[0].text` envelope as the hello example (the inner JSON *is* the tool's return dict):

```text
{
  "result": {
    "project": "/home/ruby.tian/graph-demo",
    "generation": 1,
    "symbols": 4,
    "edges": 5,
    "adapters": ["python-ast"]
  },
  "envelope": {
    "limitations": [
      "call resolution: python name-based (inferred); C/C++ structural name-based + libclang semantic where compile db present; parameters/namespaces partial",
      "no compile db: C/C++ edges are structural (bestEffort), cross-file calls may be stubs"
    ]
  }
}
```

The `dependencies` response — the call edge from `main` to `helper`, confidence included (same envelope limitations as above):

```text
{
  "result": [
    {
      "depth": 1,
      "source": "func:app.main",
      "kind": "calls",
      "target": "func:utils.helper",
      "target_kind": "function",
      "confidence": "bestEffort",
      "file": "utils.py",
      "line": 1
    }
  ]
}
```

`confidence: "bestEffort"` is the envelope doing its job: Python call edges are name-based inference. Passing `analyze` a `compile_db` (a `compile_commands.json`) upgrades C/C++ edges to `proven` — compiler-verified. The agent always knows which facts it can trust. For scale: `analyze` on this two-file project took **39 ms wall** (4 symbols, 5 edges); the query tools then hit the cached `.codegraph/graph.json`, reloaded only when the file's mtime changes.

### The EOF race (why the pipe needs `sleep`)

My first attempt piped all messages at once and closed stdin immediately. The server answered `initialize` and `tools/list` — and then **never answered the two `tools/call` requests**: exit code 0, empty stderr. The calls *had* run: a follow-up `status` call proved the graph existed (`generation: 1`) even though the `analyze` response never arrived. When stdin hits EOF, the server's event loop shuts down and cancels in-flight tool tasks before they can write their replies. hello-mcp got away with it by luck — a trivial handler finishes inside the read loop's iteration; codegraph's heavier handlers lost the race. The fix is the `sleep` in the pipe above: keep stdin open between messages. Real MCP clients never hit this, because they hold the subprocess pipe for the lifetime of the session — which is exactly what the `sleep` simulates.

Nothing in this generalization touches the protocol: more tools, heavier bodies, richer return values — all server-side. The client contract is still the few messages from the top of this post.

## Gotchas worth knowing

- **No `opencode mcp remove`.** Removal is a config edit — or set `"disabled": true` to keep the entry around without connecting.
- **Config is JSONC.** Trailing commas are fine; the file OpenCode reads is not strict JSON.
- **A higher-precedence project config replaces the whole server object** with the same name — repeat every required field in overrides, or use a different name.
- **Raw stdio calls need one JSON message per line** — and keep stdin open between `tools/call` messages if the tools do real work; a server exits when stdin hits EOF, cancelling in-flight calls (see the EOF race above).
