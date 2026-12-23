"""Offline CI checks. Run with Python 3.12 and PyYAML from any directory."""
import json
import os
from pathlib import Path
import py_compile
import re
import subprocess
import tempfile
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent


def reject_constant(token):
    raise ValueError(f"non-JSON numeric constant {token}")


def results():
    files = sorted((ROOT / "results").glob("*.json"))
    if not files:
        raise ValueError("no result captures")
    for path in files:
        try:
            json.loads(path.read_bytes(), parse_constant=reject_constant)
        except ValueError as error:
            raise ValueError(f"{path.name}: {error}") from error
    return f"{len(files)} result files (strict JSON)"


def python_files():
    count = 0
    with tempfile.TemporaryDirectory() as tmp:
        for directory, children, files in os.walk(ROOT):
            children[:] = [d for d in children if d not in {".git", "__pycache__"}]
            for name in files:
                if name.endswith(".py"):
                    py_compile.compile(str(Path(directory) / name),
                                       cfile=f"{tmp}/{count}.pyc", doraise=True)
                    count += 1
    return f"{count} Python files (py_compile)"


def configs():
    import yaml
    paths = ["configs/llama-swap.yaml"]
    optional = "configs/hybrid-routing/litellm_config.yaml"
    if (ROOT / optional).exists():
        paths.append(optional)
    for path in paths:
        yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
    return "yaml.safe_load " + ", ".join(paths)


def readme():
    md = (ROOT / "README.md").read_text(encoding="utf-8")
    # Inline Markdown (including linked badges), reference definitions and HTML.
    dest = r'(<[^>\n]+>|(?:[^\s()]|\([^()\n]*\))+)'
    links = re.findall(r'\]\(\s*' + dest, md)
    links += re.findall(r'(?m)^ {0,3}\[[^\]\n]+\]:\s*' + dest, md)
    links += re.findall(r'''(?i)<[^>]*?\b(?:href|src)\s*=\s*["']([^"']+)["']''', md)
    paths = []
    for link in links:
        url = urlsplit(link.strip("<>"))
        if url.scheme or url.netloc or not url.path:
            continue
        paths.append(unquote(url.path).lstrip("/"))
    missing = sorted({p for p in paths if not (ROOT / p).exists()})
    if missing:
        raise ValueError(f"missing README targets {missing}")
    return f"{len(paths)} relative README links ({len(set(paths))} distinct targets)"


IP = re.compile(r'(?<!\d)10\.0\.0\.(?:203|154)(?!\d)')
PRIVATE = re.compile(r'-----BEGIN (?:[A-Z0-9-]+ )*PRIVATE KEY-----')
TOKEN = re.compile(r'\b(?:sk-[\w-]{20,}|AIza[\w-]{35}|gh[pousr]_[\w]{30,}|'
                   r'(?i:Bearer)\s+[A-Za-z0-9._~+/-]{16,})')
ASSIGN = re.compile(
    r'''(?ix)(?<![\w-])(?:[\w-]+[_-])?(?:wi[_-]?fi[_-]?(?:pass(?:word|phrase|wd)?|psk|key)|
    password|psk|api[_-]?(?:key|token|secret)|access[_-]?token|master[_-]?key)
    ["']?\s*[:=]\s*(?:"([^"\n]*)"|'([^'\n]*)'|([^\s,;"'\]\#]+))''')
CLI_SECRET = re.compile(r"""(?i)--(?:api-key|wifi-password|wifi-psk)\s+['"]?([^\s'"]+)""")
# Public examples from the local LiteLLM routing templates.
PLACEHOLDERS = {"local", "sk-ant-...", "sk-local-hybrid-dev"}


def secret(line, suffix):
    if TOKEN.search(line):
        return True
    for match in CLI_SECRET.finditer(line):
        if match[1] not in PLACEHOLDERS and not match[1].startswith(("$", "<")):
            return True
    for match in ASSIGN.finditer(line):
        value = next(v for v in match.groups() if v is not None)
        if not value or value in PLACEHOLDERS or value.startswith(
                ("$", "{env:", "{yaml_quote(", "os.environ/", "<")):
            continue
        if suffix == ".py" and match[3]:
            # Skip annotations and assignments from identifiers or calls.
            if value in {"str", "bytes", "None"}:
                continue
            if "=" in match[0] and re.match(r"[A-Za-z_]\w*(?:$|[.(])", value):
                continue
        return True
    return False


def hygiene(extra=()):
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).split(b"\0")
    paths = {Path(os.fsdecode(p)) for p in files if p}
    paths.update(map(Path, extra))
    problems = []
    scanned = 0
    for path in sorted(paths):
        if path.name.lower() == "wifi.env":
            problems.append(f"{path}: forbidden file")
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico"}:
            continue
        scanned += 1
        for n, line in enumerate((ROOT / path).read_bytes().decode("utf-8", "replace").splitlines(), 1):
            if IP.search(line) or PRIVATE.search(line) or secret(line, path.suffix):
                problems.append(f"{path}:{n}: private address, key or secret")
    if problems:
        raise ValueError("\n".join(problems))
    return f"{len(paths)} files ({scanned} scanned as text), 0 hygiene findings"


if __name__ == "__main__":
    failed = False
    for check in (results, python_files, configs, readme, hygiene):
        try:
            print("PASS", check())
        except Exception as error:
            print("FAIL", check.__name__, error)
            failed = True
    raise SystemExit(int(failed))
