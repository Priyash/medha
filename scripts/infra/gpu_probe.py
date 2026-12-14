"""Check what GPU Colab and Kaggle give this account, using tokens kept as GitHub secrets.

Runs in .github/workflows/gpu-probe.yml. Reads credentials from environment variables (any of the names
in KAGGLE_NAMES / COLAB_NAMES), never prints them, and writes a markdown report.

Kaggle (free GPU quota, nothing billed):
  - lists your recent notebooks and the status of their latest run;
  - pushes one private script, `medha-gpu-probe`, with the GPU enabled (the same slug every time, so it
    never piles up), waits for it, and reads back what GPU it saw (torch + nvidia-smi).

Colab (read-only by default):
  - `colab sessions` (active runtimes) and `colab usage` (compute-unit burn rate and balance): a
    burn rate above the CPU rate (~0.08 units/h) means a GPU runtime is assigned right now;
  - with --colab-allocate it also runs the probe on a fresh T4 runtime and releases it. That spends a
    little of your Colab quota or compute units, so it is off unless asked for.

    python scripts/infra/gpu_probe.py --out probe.md [--no-kaggle-probe] [--colab-allocate] [--kaggle-username NAME]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

KAGGLE_NAMES = ("KAGGLE_API_TOKEN", "KAGGLE_TOKEN", "KAGGLE_ACCESS_TOKEN", "KAGGLE_JSON", "KAGGLE_KEY",
                "KAGGLE_API_KEY", "KAGGLE_APIKEY", "KAGGLE_SECRET", "KAGGLE_CREDENTIALS", "KAGGLE_AUTH", "KAGGLE_PAT",
                "KAGGLE_API", "KAGGLE", "KAGGLE_CONFIG", "KAGGLE_KEY_JSON", "KAGGLE_API_CREDENTIALS",
                "KAGGLE_ACCESS_KEY", "KAGGLETOKEN", "KGL_TOKEN")
KAGGLE_USER_NAMES = ("KAGGLE_USERNAME", "KAGGLE_USER", "KAGGLE_USER_NAME")
COLAB_NAMES = ("COLAB_ADC_JSON", "COLAB_CREDENTIALS", "COLAB_TOKEN_JSON", "COLAB_TOKEN", "COLAB_ACCESS_TOKEN",
               "COLAB_ADC", "COLAB", "COLAB_API_TOKEN", "COLAB_API_KEY", "COLAB_KEY", "COLAB_SECRET", "COLAB_JSON",
               "COLAB_AUTH", "COLAB_OAUTH", "COLAB_OAUTH_TOKEN", "COLAB_REFRESH_TOKEN", "COLAB_CLI_TOKEN",
               "GOOGLE_COLAB_TOKEN", "GOOGLE_COLAB", "GOOGLE_COLAB_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS_JSON",
               "GOOGLE_ADC_JSON", "GOOGLE_CREDENTIALS", "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_TOKEN",
               "GOOGLE_ACCESS_TOKEN", "GOOGLE_OAUTH_TOKEN", "GOOGLE_REFRESH_TOKEN", "GOOGLE_API_KEY",
               "GCP_CREDENTIALS", "GCP_SA_KEY", "GCP_TOKEN", "GCLOUD_TOKEN", "GCLOUD_AUTH", "ADC_JSON")
VAR_PREFIX = "VAR__"   # the workflow passes repository variables (vars.X) as VAR__X
PROBE_SLUG = "medha-gpu-probe"

PROBE_CODE = r'''
import json, subprocess
out = {"cuda": False}
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda"] = torch.cuda.is_available()
    if out["cuda"]:
        out["devices"] = [{"name": torch.cuda.get_device_name(i),
                           "mem_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1)}
                          for i in range(torch.cuda.device_count())]
except Exception as e:
    out["torch_error"] = repr(e)
try:
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                       capture_output=True, text=True, timeout=60)
    out["nvidia_smi"] = (r.stdout or r.stderr).strip()
except Exception as e:
    out["nvidia_smi_error"] = repr(e)
print("MEDHA_PROBE " + json.dumps(out))
for path in ("/kaggle/working/probe.json", "probe.json"):
    try:
        open(path, "w").write(json.dumps(out))
        break
    except OSError:
        pass
'''

_TOKENISH = re.compile(r"(ya29\.[\w\-\.]+|KGAT_[\w\-]+|1//[\w\-]{20,}|(?<![\w/])[A-Za-z0-9_\-]{40,}(?![\w/]))")


def redact(text: str, secrets: list[str]) -> str:
    """Remove every secret value, and anything shaped like an OAuth or API token, from text we print."""
    for s in sorted((s for s in secrets if s and len(s) >= 6), key=len, reverse=True):
        text = text.replace(s, "[redacted]")
    return _TOKENISH.sub("[redacted]", text)


def _json(value: str):
    try:
        v = json.loads(value)
        return v if isinstance(v, dict) else None
    except (ValueError, TypeError):
        return None


def discover(env: dict) -> dict:
    """Secrets by name. The workflow passes the secrets named in its inputs as CUSTOM_KAGGLE / CUSTOM_COLAB
    (with their names in KAGGLE_SECRET_NAME / COLAB_SECRET_NAME); they are filed under those names, marked so
    each is tried first for its service. A JSON object of secrets in SECRETS_JSON is also accepted."""
    known = KAGGLE_NAMES + KAGGLE_USER_NAMES + COLAB_NAMES
    found = {k: env[k] for k in known if isinstance(env.get(k), str) and env[k]}   # never other env vars
    for k in known:                                                                   # repository variables
        v = env.get(VAR_PREFIX + k)
        if isinstance(v, str) and v and k not in found:
            found[f"{k} (variable)"] = v
    raw = env.get("SECRETS_JSON")
    if raw:
        try:
            found = {k: v for k, v in json.loads(raw).items() if isinstance(v, str) and v}
            found.pop("github_token", None)
        except ValueError:
            pass
    for service in ("KAGGLE", "COLAB"):
        value = env.get(f"CUSTOM_{service}", "")
        found.pop(f"CUSTOM_{service}", None)
        if value:
            name = (env.get(f"{service}_SECRET_NAME") or f"CUSTOM_{service}").strip()
            found[f"{name} [{service.lower()} input]"] = value
    for k in ("KAGGLE_SECRET_NAME", "COLAB_SECRET_NAME", "SECRETS_JSON"):
        found.pop(k, None)
    return found


def _ranked(secrets: dict, words: tuple[str, ...], first: tuple[str, ...]) -> list[str]:
    """Names containing any of `words`, the fixed preferred names first, then the rest alphabetically."""
    names = [n for n in secrets if any(w in n.upper() for w in words) and secrets[n].strip()]
    return [n for n in first if n in names] + sorted(n for n in names if n not in first)


def resolve_kaggle(env: dict, home: Path) -> dict:
    """Configure the kaggle CLI from whichever Kaggle secret is set, recognised by its value.
    Returns {'found', 'method', 'username', 'env'}."""
    secrets = discover(env)
    chosen = [n for n in secrets if n.endswith("[kaggle input]")]
    names = chosen + [n for n in _ranked(secrets, ("KAGGLE", "KGL"), KAGGLE_NAMES + KAGGLE_USER_NAMES) if n not in chosen]
    user_names = [n for n in names if "USER" in n.upper() and n not in chosen]
    out = {"found": names, "method": None, "username": (secrets[user_names[0]].strip() if user_names else None),
           "env": {}}
    kdir = home / ".kaggle"
    for name in (n for n in names if n not in user_names):
        value = secrets[name].strip()
        doc = _json(value)
        if doc and doc.get("key"):                                 # contents of kaggle.json
            kdir.mkdir(parents=True, exist_ok=True)
            (kdir / "kaggle.json").write_text(json.dumps({"username": doc.get("username", ""), "key": doc["key"]}))
            os.chmod(kdir / "kaggle.json", 0o600)
            out.update(method=f"{name} (kaggle.json)", username=out["username"] or doc.get("username"))
            return out
        legacy = bool(re.fullmatch(r"[0-9a-f]{32}", value))           # kaggle.json keys are 32 hex chars
        if legacy and out["username"]:
            out["env"] = {"KAGGLE_USERNAME": out["username"], "KAGGLE_KEY": value}
            out["method"] = f"{name} + {user_names[0]} (legacy key)"
            return out
        out["env"] = {"KAGGLE_API_TOKEN": value}                      # API token (KGAT_..., new style)
        if out["username"]:                                            # `kernels status` needs the owner too
            out["env"]["KAGGLE_USERNAME"] = out["username"]
        out["method"] = f"{name} (API token)" + ("; looks like a legacy key, add your username as a secret "
                                                 "named KAGGLE_USERNAME if it is rejected" if legacy else "")
        return out
    return out


def resolve_colab(env: dict, home: Path) -> dict:
    """Place a Colab credential where the Colab CLI looks, recognised by its value.
    Returns {'found', 'method', 'auth', 'env', 'problem'}."""
    secrets = discover(env)
    chosen = [n for n in secrets if n.endswith("[colab input]")]
    names = chosen + [n for n in _ranked(secrets, ("COLAB",), COLAB_NAMES)
                      + [n for n in _ranked(secrets, ("GOOGLE", "GCP", "GCLOUD", "ADC"), COLAB_NAMES)
                         if "COLAB" not in n.upper()] if n not in chosen]
    out = {"found": names, "method": None, "auth": None, "env": {}, "problem": None}
    problems = []
    for name in names:
        value = secrets[name].strip()
        doc = _json(value)
        if doc and doc.get("type") == "authorized_user" and doc.get("refresh_token"):
            path = home / ".config/gcloud/application_default_credentials.json"   # gcloud ADC file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value)
            os.chmod(path, 0o600)
            out.update(method=f"{name} (application-default credentials)", auth="adc",
                       env={"GOOGLE_APPLICATION_CREDENTIALS": str(path)})
            return out
        if doc and doc.get("refresh_token"):                          # the Colab CLI's own OAuth token cache
            path = home / ".config/colab-cli/token.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value)
            os.chmod(path, 0o600)
            out.update(method=f"{name} (colab-cli OAuth token cache)", auth="oauth2")
            return out
        if doc and doc.get("type") == "service_account":
            problems.append(f"{name} is a service-account key; the Colab CLI documents only your own Google "
                            "account (application-default credentials or its OAuth login)")
        elif value.startswith("ya29."):
            problems.append(f"{name} is a bare OAuth access token: those expire after about an hour and the "
                            "Colab CLI cannot take one. Store the application-default credentials JSON instead")
        elif value.startswith("AIza"):
            problems.append(f"{name} is a Google API key, which cannot sign in to Colab")
        else:
            problems.append(f"{name} is set but is not a credential format the Colab CLI can use")
    if problems:
        out["problem"] = "; ".join(problems)
    return out


def cli_env(home: Path, extra: dict) -> dict:
    """The process environment minus every candidate secret, plus the one credential chosen."""
    drop = set(KAGGLE_NAMES + KAGGLE_USER_NAMES + COLAB_NAMES + ("SECRETS_JSON", "CUSTOM_KAGGLE", "CUSTOM_COLAB"))
    keep = {k: v for k, v in os.environ.items() if k not in drop and not k.startswith(VAR_PREFIX)}
    return {**keep, "HOME": str(home), **extra}


def _run(cmd: list[str], env: dict, secrets: list[str], timeout: int = 180, cwd: str | None = None) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, cwd=cwd, check=False)
        return r.returncode, redact((r.stdout + r.stderr).strip(), secrets)
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout}s"
    except FileNotFoundError as err:
        return 127, str(err)


def _status_word(text: str) -> str:
    t = text.lower()
    for word in ("complete", "error", "cancel", "running", "queued"):
        if word in t:
            return word
    return "unknown"


def kaggle_section(env: dict, home: Path, secrets: list[str], probe: bool, username_hint: str | None,
                   wait_s: int = 900) -> list[str]:
    cfg = resolve_kaggle(env, home)
    lines = ["## Kaggle", ""]
    if not cfg["method"]:
        lines += [("No Kaggle credential found under any common name. Re-run with the kaggle_secret input set to "
                   "your secret's exact name."), ""]
        return lines
    run_env = cli_env(home, cfg["env"])
    lines += [f"Credential: `{cfg['method']}`", ""]
    code, text = _run(["kaggle", "kernels", "list", "--mine", "--csv", "--page-size", "10", "--sort-by", "dateRun"],
                      run_env, secrets)
    if code != 0:
        return lines + ["Listing your notebooks failed, so the credential was not accepted:", "", "```", text[-1500:],
                        "```", ""]
    rows = [r for r in text.splitlines() if r.strip()]
    refs = [r.split(",")[0] for r in rows[1:] if "/" in r.split(",")[0]]
    username = username_hint or cfg["username"] or (refs[0].split("/")[0] if refs else None)
    lines += [f"Token accepted. Your most recent notebooks ({len(refs)} shown):", ""]
    for ref in refs[:5]:
        _, st = _run(["kaggle", "kernels", "status", ref], run_env, secrets, timeout=60)
        word = _status_word(st)
        tail = st.strip().splitlines()[-1][:160] if st.strip() else "no output"
        lines.append(f"- `{ref}`: latest run {word}" + ("" if word != "unknown" else f" (kaggle said: {tail})"))
    lines.append("")
    lines.append("Interactive sessions you have open in the browser are not visible through the API; only saved "
                 "runs are.")
    lines.append("")
    if not probe:
        return lines
    if not username:
        return lines + [("Skipped the GPU probe: could not tell your Kaggle username. Re-run with the "
                         "`kaggle_username` input."), ""]
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "probe.py").write_text(PROBE_CODE)
        meta = {"id": f"{username}/{PROBE_SLUG}", "title": PROBE_SLUG, "code_file": "probe.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": False,
                "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
                "kernel_sources": [], "model_sources": []}
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
        code, text = _run(["kaggle", "kernels", "push", "-p", str(d)], run_env, secrets)
        lines += [f"GPU probe: pushed private script `{username}/{PROBE_SLUG}` with a T4 requested.", ""]
        if code != 0:
            return lines + ["Kaggle refused to run it on a GPU:", "", "```", text[-1500:], "```", "",
                            ("Common causes: the account is not phone-verified (Kaggle requires that for GPUs), "
                             "or this week's GPU quota is used up."), ""]
        ref, state, t0 = f"{username}/{PROBE_SLUG}", "queued", time.time()
        while time.time() - t0 < wait_s:
            time.sleep(20)
            _, st = _run(["kaggle", "kernels", "status", ref], run_env, secrets, timeout=60)
            state = _status_word(st)
            if state in ("complete", "error", "cancel"):
                break
        waited = round(time.time() - t0)
        outdir = d / "out"
        outdir.mkdir()
        _, otext = _run(["kaggle", "kernels", "output", ref, "-p", str(outdir), "-o"], run_env, secrets)
        result = read_probe(outdir)
        lines.append(f"Run finished as **{state}** after about {waited // 60} min {waited % 60} s.")
        lines.append("")
        lines += _gpu_lines(result, otext if result is None else "")
    return lines


def parse_probe_text(text: str) -> dict | None:
    """The probe's JSON from its stdout line `MEDHA_PROBE {...}` (one line, so greedy to the line end)."""
    for line in text.splitlines():
        if line.startswith("MEDHA_PROBE "):
            try:
                return json.loads(line[len("MEDHA_PROBE "):])
            except ValueError:
                return None
    return None


def read_probe(outdir: Path) -> dict | None:
    """probe.json from the run's output files, else the stdout line inside Kaggle's JSON-lines log."""
    for f in outdir.rglob("probe.json"):
        try:
            return json.loads(f.read_text())
        except ValueError:
            pass
    for f in outdir.rglob("*.log"):
        raw = f.read_text(errors="replace")
        try:
            entries = json.loads(raw)
            raw = "".join(e.get("data", "") for e in entries if isinstance(e, dict))
        except ValueError:
            pass
        got = parse_probe_text(raw)
        if got is not None:
            return got
    return None


def _gpu_lines(result: dict | None, fallback: str) -> list[str]:
    if result is None:
        return ["Could not read the probe's output.", "", "```", fallback[-1500:], "```", ""]
    if result.get("cuda") and result.get("devices"):
        gpus = ", ".join(f"{g['name']} ({g['mem_gb']} GB)" for g in result["devices"])
        return [f"**Got a GPU:** {gpus}. nvidia-smi: `{result.get('nvidia_smi', '')}`", ""]
    return ["**No GPU visible to the run.** " + json.dumps({k: v for k, v in result.items() if k != "devices"}), ""]


def colab_section(env: dict, home: Path, secrets: list[str], allocate: bool) -> list[str]:
    cfg = resolve_colab(env, home)
    lines = ["## Colab", ""]
    if cfg["problem"]:
        return lines + [cfg["problem"] + ".", ""]
    if not cfg["method"]:
        return lines + [("No Colab credential found under any common name. Re-run with the colab_secret input set "
                         "to your secret's exact name."), ""]
    if not shutil.which("colab"):
        return lines + ["The Colab CLI is not installed (pip install google-colab-cli).", ""]
    run_env = cli_env(home, cfg["env"])
    base = ["colab", "--auth", cfg["auth"]]
    lines += [f"Credential: `{cfg['method']}`", ""]
    for title, args in (("Active sessions (`colab sessions`)", ["sessions"]),
                        ("Compute units (`colab usage`)", ["usage"])):
        code, text = _run(base + args, run_env, secrets, timeout=120)
        lines += [f"{title}{'' if code == 0 else f' failed (exit {code})'}:", "", "```", text[-2000:] or "(empty)",
                  "```", ""]
    lines.append("A usage rate around 0.08 units/h is a CPU runtime; about 1.2 (T4), 1.7 (L4) or 5+ (A100) means "
                 "a GPU is assigned.")
    lines.append("")
    if allocate:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "probe.py"
            script.write_text(PROBE_CODE)
            code, text = _run(base + ["run", "--gpu", "T4", str(script)], run_env, secrets, timeout=900, cwd=tmp)
            lines += [f"Fresh T4 runtime (`colab run --gpu T4`, exit {code}):", ""]
            lines += _gpu_lines(parse_probe_text(text), text)
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="probe.md")
    ap.add_argument("--no-kaggle-probe", action="store_true")
    ap.add_argument("--colab-allocate", action="store_true")
    ap.add_argument("--kaggle-username", default=None)
    args = ap.parse_args()
    env = dict(os.environ)
    found = discover(env)
    secrets = [v for v in found.values() if v] + [env[n] for n in ("CUSTOM_KAGGLE", "CUSTOM_COLAB") if env.get(n)]
    home = Path(tempfile.mkdtemp(prefix="probe-home-"))
    try:
        lines = ["# GPU access check", ""]
        lines += [(f"Kaggle/Colab credentials found (names only): {', '.join(sorted(found)) or 'none'}. "
                   f"Checked {len(KAGGLE_NAMES + KAGGLE_USER_NAMES + COLAB_NAMES)} common secret and variable names."),
                  ""]
        lines += kaggle_section(env, home, secrets, not args.no_kaggle_probe, args.kaggle_username or None)
        lines += colab_section(env, home, secrets, args.colab_allocate)
    finally:
        shutil.rmtree(home, ignore_errors=True)   # credentials written for the CLIs go with it
    text = redact("\n".join(lines), secrets)
    Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
