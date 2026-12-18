"""Why does Colab refuse every GPU? A diagnosis on the GitHub runner (gpu-run, action=diagnose).

    python scripts/infra/colab_diagnose.py --gpu T4 --summary summary.md

17-18 Dec 2026: every L4 and A100 request came back "HTTP 502 while allocating", with the CLI's hint about a newly
entitled account and the Colab terms. The balance check passed each time, and no other GPU machine was running.
What this establishes, in order:
  1. the versions: google-colab-cli, google-auth;
  2. the identity: which Google account the COLAB_ADC_JSON credential is (masked), its scopes, its quota project;
  3. the CLI's own options for `new`, and the code inside the installed CLI around the 502 hint and its accelerators;
  4. the balance and every machine assigned to the account;
  5. live requests, each stopped at once:
     a. a CPU runtime (no GPU): if this also fails, the account or its terms are the problem, not GPU capacity;
     b. the same with the credential's quota project removed: if only this works, the GCP project is the problem;
     c. one GPU (--gpu), with the CLI's full output.
A live request that is granted runs for well under a minute (a few hundredths of a unit), and is always stopped.
Never prints a token or the full e-mail address (Actions logs can be public).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.compute.runners.colab import ColabCLI, clean  # noqa: E402

OUT: list[str] = []


def say(line: str = "") -> None:
    print(line, flush=True)
    OUT.append(line)


def mask(email: str) -> str:
    user, _, domain = email.partition("@")
    return f"{user[:2]}***{user[-1:]}@{domain}" if domain else "(none)"


def version(pkg: str) -> str:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def identity(path: str) -> None:
    say("## 2. The credential")
    try:
        d = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        say(f"- cannot read the credential file: {e}")
        return
    say(f"- type: {d.get('type')}; fields: {', '.join(sorted(k for k in d if k not in ('refresh_token', 'client_secret')))}")
    say(f"- quota project: {d.get('quota_project_id') or '(none)'}")
    try:
        import google.auth
        from google.auth.transport.requests import Request

        creds, _ = google.auth.default()
        creds.refresh(Request())
        req = urllib.request.Request("https://oauth2.googleapis.com/tokeninfo",       # the token in the body, never a URL
                                     data=urllib.parse.urlencode({"access_token": creds.token}).encode())
        with urllib.request.urlopen(req, timeout=30) as r:
            info = json.loads(r.read().decode())
        say(f"- Google account: {mask(info.get('email', ''))} (verified: {info.get('email_verified', '?')})")
        say(f"- scopes: {', '.join(sorted(s.rsplit('/', 1)[-1] for s in info.get('scope', '').split()))}")
        say(f"- the sign-in refreshes: yes (token valid for {info.get('expires_in', '?')} s)")
    except Exception as e:                       # noqa: BLE001  (a diagnosis reports every failure, whatever its type)
        say(f"- the sign-in does NOT refresh: {type(e).__name__}: {clean(str(e))[:300]}")


def cli_source() -> None:
    say("## 3. The installed CLI")
    code, out = ColabCLI().run(["new", "--help"], timeout=60)
    say("`colab new --help`:")
    say("```")
    say(out.strip()[:2500])
    say("```")
    spec = importlib.util.find_spec("colab_cli")
    if spec is None or not spec.submodule_search_locations:
        say("- the colab_cli package is not importable")
        return
    root = Path(list(spec.submodule_search_locations)[0])
    say(f"- package: {root}")
    pats = [("the 502 hint", re.compile(r"newly entitled|Terms of")), ("accelerators", re.compile(r"class Accelerator\b")),
            ("allocation", re.compile(r"def (assign|new_assignment|_assign)\b"))]
    for title, pat in pats:
        for f in sorted(root.rglob("*.py")):
            lines = f.read_text(errors="replace").splitlines()
            for i, line in enumerate(lines):
                if pat.search(line):
                    lo, hi = max(0, i - 15), min(len(lines), i + 25)
                    say(f"{title}: {f.relative_to(root.parent)}:{i + 1}")
                    say("```python")
                    say("\n".join(lines[lo:hi]))
                    say("```")
                    break


def account() -> None:
    say("## 4. The account")
    cli = ColabCLI()
    balance, rate = cli.usage()
    say(f"- balance: {balance} units; burn rate now: {rate}/h")
    found = cli.assignments()
    say(f"- machines assigned: {json.dumps(found) if found is not None else 'could not list'}")


def attempt(label: str, args: list[str], env: dict | None = None) -> bool:
    """One `colab new`, its full output, and the machine stopped and unassigned whatever happened."""
    cli = ColabCLI(env=env)
    session = f"medha-diagnose-{int(time.time())}"
    before = {a["endpoint"] for a in (cli.assignments() or [])}
    t0 = time.time()
    code, out = cli.run(["new", "-s", session, *args], timeout=600)
    say(f"### {label}: exit {code} after {time.time() - t0:.0f} s")
    say("```")
    say(out.strip()[-3000:] or "(no output)")
    say("```")
    cli.run(["stop", "-s", session], timeout=300)
    left = [a for a in (cli.assignments() or []) if a["endpoint"] not in before]
    for a in left:
        say(f"- unassigned {a.get('accelerator')}: {'ok' if cli.unassign(a['endpoint']) else 'COULD NOT, stop it by hand'}")
    return code == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gpu", default="T4", help="the GPU for the live GPU request")
    ap.add_argument("--no-live", action="store_true", help="skip the live requests")
    ap.add_argument("--summary", default=None)
    a = ap.parse_args()
    cred = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", str(Path.home() / ".config/gcloud/application_default_credentials.json"))
    try:
        say("# Colab diagnosis")
        say("## 1. Versions")
        say(f"- google-colab-cli {version('google-colab-cli')}; google-auth {version('google-auth')}; python {sys.version.split()[0]}")
        identity(cred)
        cli_source()
        account()
        if not a.no_live:
            say("## 5. Live requests (each stopped at once)")
            cpu = attempt("a. CPU runtime, no GPU", [])
            stripped = None
            try:
                d = json.loads(Path(cred).read_text())
                if d.get("quota_project_id"):
                    d.pop("quota_project_id")
                    tmp = Path(tempfile.mkdtemp()) / "adc.json"
                    tmp.write_text(json.dumps(d))
                    tmp.chmod(0o600)
                    stripped = attempt("b. CPU runtime, credential without its quota project", [],
                                       {**os.environ, "GOOGLE_APPLICATION_CREDENTIALS": str(tmp)})
                    tmp.unlink()
            except (OSError, ValueError) as e:
                say(f"- b. skipped: {e}")
            gpu = attempt(f"c. one {a.gpu}", ["--gpu", a.gpu])
            say("## Reading")
            if not cpu and stripped:
                say("- Only the credential without its quota project gets a machine: the GCP quota project is the problem.")
            elif not cpu:
                say("- Even a CPU runtime is refused: the account (its terms, entitlement or standing) is the problem, not GPU "
                    "capacity. Open colab.research.google.com signed in as the account in section 2, run a cell, and accept "
                    "anything it asks.")
            elif not gpu:
                say(f"- A CPU runtime is granted but a {a.gpu} is not: GPU entitlement or capacity on this account.")
            else:
                say(f"- Both a CPU runtime and a {a.gpu} were granted: the failure depends on the GPU type or the moment.")
    finally:
        if a.summary:
            Path(a.summary).write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
