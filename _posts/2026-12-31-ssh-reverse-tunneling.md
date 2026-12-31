---
title: "[SSH Programming] Reverse tunneling"
date: 2026-12-31 00:00:00 +0000
permalink: /ssh-reverse-tunneling/
tags: [ssh, networking, tcp]
description: "Machine 1 cannot reach Machine 2 directly. How does ssh -R route a request through Machine 0 — why does Machine 2 only ever see Machine 0 — and how to block tunnels like this?"
---

# [SSH Programming] Reverse tunneling

`127.0.0.1` means *this machine*. `ssh -R` can make it mean *that machine*. The far end of an SSH connection keeps a listening port; requests that touch it ride back along the connection to the machine that opened it, which relays them onward — to a service the listening side could never reach on its own. Nothing inbound ever crosses the border; the one outbound session doubles as a conduit running backwards. The address says localhost. The service is somewhere else. That's a reverse tunnel.

![Machine 0 opens SSH to Machine 1. Machine 1 sends a request back through that connection to Machine 0, which forwards it to Machine 2.]({{ '/assets/ssh-reverse-tunneling.svg' | relative_url }})

Machine 0 opens the SSH connection to Machine 1 (blue). With `-R`, the listening port is on Machine 1. When an application connects to that port, its request travels **back toward Machine 0** (green) over the same SSH connection. That’s the “reverse” part. Machine 0 then opens a separate connection to Machine 2.

## Try it with three machines

Suppose you're on a network that doesn't trust you — a hotel, a conference, a client site, or a segmented lab or CI VLAN. The machine you're on (Machine 1) can reach the internet, but it can't reach one service you need on Machine 2: a deployment-status API, say. The network's policy allows exactly one way out — SSH to a known host (Machine 0) — and that host happens to have a route to Machine 2. This is a daily reality for CI runners, kiosk and edge devices, and anyone who has ever worked from guest Wi-Fi. If you've used ngrok, bore, or frp to expose a local development server, you've leaned on this same idea: a public door on a reachable machine that leads back to one stuck behind a firewall. The tunnel gives Machine 1's program something better than a route — a door on its own loopback interface that leads, through Machine 0, to Machine 2.

I'll use `machine1.example.com` and `machine2.example.com` as placeholders. Substitute the hostnames as seen from Machine 0 and use an SSH account authorized to forward traffic between these machines.

### Step 1 — start a service that tells the truth (Machine 2)

A test service that only answers `ok` can't show you where a request came from. This one does — it replies with the address it sees, and its console logs every request with the peer's address:

```bash
# On Machine 2
python3 - <<'EOF'
from http.server import BaseHTTPRequestHandler, HTTPServer

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = f"machine2 here; you reached me from {self.client_address[0]}\n".encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

HTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
EOF
```

Check it locally first:

```bash
curl http://localhost:8080/
```

It prints `machine2 here; you reached me from 127.0.0.1`, and the server console shows the same peer. Keep an eye on that console — it is about to become the most interesting part of the demo.

### Step 2 — open the tunnel (Machine 0)

Once the local check passes, start the tunnel in the same terminal.

```bash
ssh -N -o ExitOnForwardFailure=yes \
    -R 127.0.0.1:8400:machine2.example.com:8080 \
    alice@machine1.example.com
```

The terminal stays quiet after authentication: `-N` tells SSH not to run a remote command, and `-o ExitOnForwardFailure=yes` makes it exit with an error instead of staying connected if the listener on Machine 1 can't be opened. Leave it open. [Reading the command](#reading-the-command) below takes every token apart.

### Step 3 — send the request (Machine 1)

In a shell on Machine 1, run:

```bash
curl http://127.0.0.1:8400/
```

The response is the service's truth-telling one-liner, and the address in it is **Machine 0's** — not Machine 1's:

```text
machine2 here; you reached me from 203.0.113.10
```

(That is a documentation-range placeholder for your bastion's address; yours will differ.) Machine 1 only connected to its own loopback. It needed no route to Machine 2, never resolved `machine2.example.com`, and — check the server console on Machine 2 — **Machine 2 never saw Machine 1 at all**. To the service, every request through the tunnel comes from Machine 0, the machine that opened the SSH connection. That is the whole trick.

### Watch the sockets, then pull the plug

Two more observations while the tunnel is open:

- On Machine 0, `ss -tn` shows two connections: one to `machine1.example.com:22` (the SSH session) and one to `machine2.example.com:8080` (the forwarded request). Machine 0 is the only machine that can see both ends.
- On Machine 2, `ss -tn` shows the peer of the port-8080 connection is Machine 0's address — the same address the service just reported.

Now press Ctrl+C in the terminal on Machine 0 and run the curl on Machine 1 again:

```text
curl: (7) Failed to connect to 127.0.0.1 port 8400: Connection refused
```

The listener on Machine 1 was a guest in the SSH session. When the session ended, the door closed with it.

## Reading the command

Every token in the command has a job:

```bash
ssh -N -o ExitOnForwardFailure=yes \
    -R 127.0.0.1:8400:machine2.example.com:8080 \
    alice@machine1.example.com
```

| Token | What it does |
| --- | --- |
| `alice@machine1.example.com` | The only positional argument: log in to `machine1.example.com` as user `alice`. Everything else configures what that session does. |
| `-N` | "No command." Authenticate and set up forwarding, but don't run a remote shell or command — the connection exists purely to carry the tunnel. Without it, SSH opens an interactive shell too; harmless, but the tunnel then lives and dies with that shell. |
| `-o ExitOnForwardFailure=yes` | `-o` sets an SSH configuration option right on the command line, in `key=value` form — the same keys you can put in `~/.ssh/config` or the system `ssh_config`. Here: if the listener on Machine 1 can't be opened (port in use, forwarding disabled by policy), exit with an error instead of staying connected with a silently broken tunnel. |
| `\` | Shell line continuation. The three lines are one command; the backslashes just keep it readable. |

The forwarding itself is `-R`, which takes one argument with up to four colon-separated fields:

```text
-R [bind_address:]port:host:hostport
```

| Field | In our command | Meaning |
| --- | --- | --- |
| `bind_address` (optional) | `127.0.0.1` | The interface on Machine 1 where the listener binds — loopback only. Omitted, the server's `GatewayPorts` policy decides; the OpenSSH default is also loopback. |
| `port` | `8400` | The port the SSH server opens on Machine 1. This is the door Machine 1's program connects to. |
| `host` | `machine2.example.com` | The destination Machine 0 connects to when a request arrives. Note who resolves it: Machine 0, the SSH client. Machine 1 never sees this hostname. |
| `hostport` | `8080` | The port of the destination service on Machine 2. |

To choose between `-L` and `-R`, ask where the listening port should live. `-L` puts it on the machine running SSH (Machine 0); `-R` puts it on the machine being connected to (Machine 1). We need it on Machine 1, so we use `-R`.

## Follow one HTTP request

The three arrows in the diagram represent three events. The first two share one SSH connection. To see how that works, follow the sockets in the order they're opened.

1. **Machine 0 connects to Machine 1.** After authentication, the SSH client sends a `tcpip-forward` request asking the server to listen on `127.0.0.1:8400`. The server checks its policy and opens the listener. Machine 0 keeps the mapping to Machine 2. So far, no traffic has reached Machine 2.
2. **curl connects to the listener on Machine 1.** The SSH server accepts the connection and sends a `forwarded-tcpip` channel-open message back to Machine 0 over the existing SSH connection. This is how Machine 1 can initiate a request without opening a new TCP connection to Machine 0.
3. **Machine 0 connects to Machine 2.** The SSH client looks up the mapping for the listener and opens a TCP connection to `machine2.example.com:8080`. From Machine 2's perspective, the connection comes from Machine 0.

SSH relays the HTTP request through the channel. The response travels back from Machine 2 through Machine 0 to curl on Machine 1. Each new connection to port 8400 gets its own channel, so several requests can share one SSH session.

Only the link between Machines 0 and 1 is encrypted by SSH. The final hop to Machine 2 uses plain HTTP in this test. Use HTTPS for sensitive traffic and preserve the destination hostname for certificate verification.

## One connection, many doors

`-R` can be repeated, and each mapping gets its own listener on Machine 1 — all riding the same encrypted session:

```bash
ssh -N -o ExitOnForwardFailure=yes \
    -R 127.0.0.1:8400:machine2.example.com:8080 \
    -R 127.0.0.1:8500:machine2.example.com:9000 \
    alice@machine1.example.com
```

Machine 1 now has two doors: port 8400 for the service on 8080, port 8500 for the one on 9000. This is the same mechanism behind tools like ngrok, bore, and frp — and behind remote-development setups where an editor or notebook runs on a far machine but its "local" ports are tunneled back to you.

## What if the tunnel starts but the request fails?

`ExitOnForwardFailure=yes` catches setup errors such as port 8400 already being in use on Machine 1. It can't tell you whether Machine 2 is reachable, because step 3 only happens when a client connects.

If SSH starts successfully but curl fails, repeat the local curl on Machine 2. If that fails too, check Machine 0's DNS resolution and connectivity to port 8080 on Machine 2. If it succeeds, check the SSH client's diagnostics on Machine 0 and confirm that curl is running on Machine 1.

With OpenSSH's default server settings, the loopback listener stays off Machine 1's external interfaces. **Other users on Machine 1 can still connect to it.** Check the server's `GatewayPorts` policy and keep authentication enabled on the destination service.

## Closing the door: can this be prevented?

On a machine you administer, yes — `ssh -R` can be stopped with one line of config on the listening side. On tunneling in general, no — and the OpenSSH manual says so itself.

To stop the forwarding itself, on Machine 1's sshd:

```text
AllowTcpForwarding no        # blocks -L and -R alike; `local` allows only -L
DisableForwarding yes        # newer OpenSSH: blanket switch for all forwarding
PermitListen none            # refuse every remote-forward listen request
```

Or per key — `no-port-forwarding` or `restrict` in front of the entry in `authorized_keys` — or per user with a `Match User` block. Check what is actually in effect with `sshd -T -C user=alice,host=machine0,addr=<ip> | grep -i forward`.

When the server refuses, the client prints `Warning: remote port forwarding failed for listen port 8400` — and with the `-o ExitOnForwardFailure=yes` this post already uses, the session exits with an error instead of limping on without its tunnel. The hardening flag becomes the tripwire.

But `sshd_config(5)` caps what this buys you:

> Note that disabling TCP forwarding does not improve security unless users are also denied shell access, as they can always install their own forwarders.

`ssh -R` is just one way to build the tunnel in this post. Anyone with a shell can rebuild it with `socat`, `chisel`, or twenty lines of Python — the Step 1 demo service is itself a hand-rolled forwarder. And because the traffic rides inside an otherwise-allowed, encrypted protocol, deep packet inspection sees nothing. So the real defense removes the value and leaves artifacts:

- **Egress filtering.** Allow SSH only to known bastions. A tunnel needs a reachable relay.
- **Least privilege on the relay — the real control.** The tunnel is only as powerful as Machine 0's reach. If the bastion can touch two services, the tunnel can only ever expose those two.
- **No shell where none is needed** — the precondition the manual names.
- **Watch artifacts, not packets.** The server logs refused requests; `ssh -R` is visible in process arguments; and a *new loopback listener* appearing on Machine 1 — via `ss -ltn`, auditd, or eBPF — is the universal tell.

The achievable goal is not zero tunnels. As long as some egress is allowed and some account has a shell, someone will tunnel — through SSH today, HTTPS or DNS tomorrow. The goal is no tunnel that reaches anything valuable, and a trace for every tunnel that does.

## Further reading

- [OpenSSH ssh(1), the -R option](https://man.openbsd.org/ssh#R) covers remote forwarding syntax.
- [RFC 4254, section 7](https://www.rfc-editor.org/rfc/rfc4254.html#section-7) describes the forwarding request and channel messages.
- [ExitOnForwardFailure](https://man.openbsd.org/ssh_config#ExitOnForwardFailure), [GatewayPorts](https://man.openbsd.org/sshd_config#GatewayPorts), and [AllowTcpForwarding](https://man.openbsd.org/sshd_config#AllowTcpForwarding) document setup failures, listener scope, and how to disable forwarding.
