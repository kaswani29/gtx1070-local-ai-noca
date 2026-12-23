"""Offline CI checks. Run with Python 3.12 and PyYAML from any directory."""
import ipaddress
import json
import os
from pathlib import Path
import py_compile
import re
import subprocess
import tempfile
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent


def tracked_files():
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).split(b"\0")
    return sorted(Path(os.fsdecode(p)) for p in raw if p)


def reject_constant(token):
    raise ValueError(f"non-JSON numeric constant {token}")


def results():
    files = [ROOT / p for p in tracked_files()
             if p.parts and p.parts[0] == "results" and p.suffix == ".json"]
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
        for rel in tracked_files():
            if rel.suffix == ".py":
                py_compile.compile(str(ROOT / rel),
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
        loaded = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
        if not isinstance(loaded, dict) or not loaded:
            raise ValueError(f"{path}: expected non-empty YAML mapping")
    return "yaml.safe_load " + ", ".join(paths)


def readme():
    md = (ROOT / "README.md").read_text(encoding="utf-8")
    # Inline Markdown (including linked badges), reference definitions and HTML.
    dest = r'(<[^>\n]+>|(?:[^\s()]|\([^()\n]*\))+)'
    links = re.findall(r'\]\(\s*' + dest, md)
    links += re.findall(r'(?m)^ {0,3}\[[^\]\n]+\]:\s*' + dest, md)
    links += re.findall(r'''(?i)<[^>]*?\b(?:href|src)\s*=\s*["']([^"']+)["']''', md)
    root_resolved = ROOT.resolve()
    paths = []
    for link in links:
        url = urlsplit(link.strip("<>"))
        if url.scheme or url.netloc or not url.path:
            continue
        rel = unquote(url.path).lstrip("/")
        resolved = (ROOT / rel).resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ValueError(f"README link escapes repository: {rel}")
        paths.append(rel)
    missing = sorted({p for p in paths if not (ROOT / p).exists()})
    if missing:
        raise ValueError(f"missing README targets {missing}")
    return f"{len(paths)} relative README links ({len(set(paths))} distinct targets)"


IPV4 = re.compile(r'(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])')
PRIVATE_NETS = (
    ipaddress.IPv4Network((0x0A000000, 8)),   # RFC 1918 class A
    ipaddress.IPv4Network((0xAC100000, 12)),  # RFC 1918 class B
    ipaddress.IPv4Network((0xC0A80000, 16)),  # RFC 1918 class C
    ipaddress.IPv4Network((0xA9FE0000, 16)),  # RFC 3927 link-local
)
PERSONAL = re.compile(r'(?:/Users/[A-Za-z0-9_.-]+|\b[A-Za-z0-9_-]+-Mac-mini\.local\b)')
PRIVATE = re.compile(r'-----BEGIN (?:[A-Z0-9-]+ )*PRIVATE KEY-----')
TOKEN = re.compile(r'\b(?:sk-[\w-]{20,}|AIza[\w-]{35}|gh[pousr]_[\w]{30,}|'
                   r'github_pat_[\w]{20,}|hf_[A-Za-z0-9]{20,}|'
                   r'(?i:Bearer)\s+[A-Za-z0-9._~+/-]{16,})')
ASSIGN = re.compile(
    r'''(?ix)(?<![\w-])(?:[\w-]+[_-])?(?:wi[_-]?fi[_-]?(?:pass(?:word|phrase|wd)?|psk|key)|
    password(?:_hash)?|psk|api[_-]?(?:key|token|secret)|access[_-]?token|master[_-]?key)
    ["']?\s*(?::|(?<![=!<>])=(?!=))\s*(?:"([^"\n]*)"|'([^'\n]*)'|([^\s,;"'\]\#]+))''')
CLI_SECRET = re.compile(r"""(?i)--(?:api-key|wifi-password|wifi-psk)\s+['"]?([^\s'"]+)""")
ENV_REF = re.compile(r'^\$(?:\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)$')
SVG_ACTIVE = re.compile(r'(?i)<\s*script\b|\bon[a-z]+\s*=|javascript:')
# Public examples from the local LiteLLM routing templates and autoinstall placeholder.
PLACEHOLDERS = {
    "local", "sk-ant-...", "sk-local-hybrid-dev", "REPLACE_WITH_SHA512_PASSWORD_HASH",
}


def has_private_ipv4(line):
    for match in IPV4.finditer(line):
        try:
            addr = ipaddress.IPv4Address(match.group(0))
        except ValueError:
            continue
        if any(addr in net for net in PRIVATE_NETS):
            return True
    return False


def secret(line, suffix):
    if TOKEN.search(line):
        return True
    for match in CLI_SECRET.finditer(line):
        val = match[1]
        if val not in PLACEHOLDERS and not ENV_REF.match(val) and not val.startswith("<"):
            return True
    for match in ASSIGN.finditer(line):
        value = next(v for v in match.groups() if v is not None)
        if (not value or value in PLACEHOLDERS or ENV_REF.match(value)
                or value.startswith(("{env:", "{yaml_quote(", "os.environ/", "<"))):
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
    paths = set(tracked_files())
    paths.update(map(Path, extra))
    problems = []
    scanned = 0
    for path in sorted(paths):
        if path.name.lower() == "wifi.env":
            problems.append(f"{path}: forbidden file")
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico"}:
            continue
        scanned += 1
        is_svg = path.suffix.lower() == ".svg"
        for n, line in enumerate((ROOT / path).read_bytes().decode("utf-8", "replace").splitlines(), 1):
            if (has_private_ipv4(line) or PERSONAL.search(line)
                    or PRIVATE.search(line) or secret(line, path.suffix)):
                problems.append(f"{path}:{n}: private address, path, key or secret")
            elif is_svg and SVG_ACTIVE.search(line):
                problems.append(f"{path}:{n}: active script or event handler in SVG")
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
