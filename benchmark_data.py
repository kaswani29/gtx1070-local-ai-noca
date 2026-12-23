"""Verify the self-contained explorer, or refresh its data with --write."""
import argparse
import json
import os
from pathlib import Path
import re
import tempfile

from validate_repo import reject_constant

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "docs/index.html"
BLOCK = re.compile(r'(<script id="benchmark-data" type="application/json">)(.*?)(</script>)', re.S)
SOURCES = (
    "baseline_qwen4_glimmer", "baseline_inkling_gemma4", "baseline_nemochonk",
    "optimized_all5", "long_context", "bonus_tuning", "track4_1_2_gpu_eval",
    "novel_prompt_winner",
)
# Keep original paths, run IDs, arguments, and numeric fields. Avoid embedding
# generated answers, server logs, private endpoints or unrelated kernel tests.
OMIT = {
    "preview", "error", "host", "base_url", "binary", "binary_version",
    "log_checks", "log_checks_post", "lv4_in_graph_verification",
    "log_highlights", "environment", "tests",
}


def project(obj):
    if isinstance(obj, list):
        return [project(v) for v in obj]
    if isinstance(obj, dict):
        return {k: project(v) for k, v in obj.items() if k not in OMIT}
    return obj


def schema(source):
    """Group the original fields by object path, merging model and run IDs."""
    fields = {}

    def visit(value, path):
        if isinstance(value, list):
            for item in value:
                visit(item, path + "[]")
        elif isinstance(value, dict):
            keyed = path in {"$.results", "$.configs", "$.runs", "$.arms",
                             "$.long_context", "$.long_context.*"}
            names = fields.setdefault(path, {})
            for key, item in value.items():
                name = "*" if keyed else key
                names[name] = None
                visit(item, path + "." + name)

    visit(source, "$")
    return {path: list(names) for path, names in fields.items()}


def payload():
    data = {}
    schemas = {}
    for name in SOURCES:
        path = ROOT / "results" / (name + ".json")
        source = json.loads(path.read_bytes(), parse_constant=reject_constant)
        data[path.name] = project(source)
        schemas[path.name] = schema(source)
    data["schemas"] = schemas
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    m4 = re.search(r"MoEShift SSD streaming\).*?runs at \*\*([\d.]+) tok/s", readme)
    idle = re.search(r"Idle power .*? is \*\*([\d.]+) W", readme)
    typical = re.search(r"cruises at \*\*(\d+)–(\d+) W", readme)
    if not (m4 and idle and typical):
        raise ValueError("Check the M4 reference and GPU power figures in README.md")
    data["README.md"] = dict(m4=float(m4[1]), idle=float(idle[1]),
                             typical=list(map(int, typical.groups())))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="update only the JSON block")
    args = parser.parse_args()
    data = payload()
    page = PAGE.read_text(encoding="utf-8")
    if len(BLOCK.findall(page)) != 1:
        raise ValueError("expected one benchmark-data script")
    if args.write:
        encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
        candidate = BLOCK.sub(lambda m: m[1] + "\n" + encoded + "\n" + m[3], page)
    else:
        candidate = page
    embedded = json.loads(BLOCK.search(candidate)[2], parse_constant=reject_constant)
    if embedded != data:
        raise ValueError("stale benchmark data, run python3 benchmark_data.py --write")
    print(f"PASS embedded data matches {len(SOURCES)} JSON captures and README.md")
    if re.search(r'<(?:script|link|img|iframe|source)\b[^>]*\b(?:src|href)\s*=|'
                 r'@import\b|url\(\s*["\x27]?(?:https?:)?//|\bfetch\s*\(', candidate, re.I):
        raise ValueError("unexpected resource dependency")
    print("PASS 0 external resources, 0 fetch calls")
    if args.write:
        fd, tmp = tempfile.mkstemp(dir=PAGE.parent, prefix=".index.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(candidate)
            os.replace(tmp, PAGE)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)


if __name__ == "__main__":
    main()
