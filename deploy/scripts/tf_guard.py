#!/usr/bin/env python3
"""Static guards for the Terraform deployment (issue #10). Needs only `python-hcl2`; no cloud access, no terraform binary.

  config  DIR              the configuration cannot put a credential in state: a partial remote gcs backend, no random_* secrets, no secret versions or
                           password/secret_data attributes, the audit-retention preconditions and the post-apply WORM check are present
  backend FILE             a backend config for production names a bucket, a prefix and a full CMEK key path (kms_encryption_key)
  vars    FILE [...]       a tfvars / JSON var file for staging or prod locks the audit retention and keeps it >= the minimum
  scan    FILE [...]       a state file, `terraform show -json` plan, or CI log contains no plaintext secret (DSN with a password, private key, token, password attribute)

Exit 0 = clean, 1 = findings (printed without the secret values), 2 = usage/parse error. Findings never echo the secret itself, only where it is."""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

DEFAULT_MIN_RETENTION_DAYS = 2555
FORBIDDEN_RESOURCES = {"google_secret_manager_secret_version", "random_password", "random_string", "random_id", "random_bytes", "tls_private_key", "google_sql_user", "google_service_account_key"}
SECRET_ATTRS = re.compile(r"(^|_)(password|passwd|secret_data|private_key|api_key|client_secret|token|credentials?)$", re.IGNORECASE)
KMS_KEY = re.compile(r"^projects/[^/\s]+/locations/[^/\s]+/keyRings/[^/\s]+/cryptoKeys/[^/\s]+$")
PATTERNS = [
    ("database URL with a password", re.compile(r"[a-z][a-z0-9+.-]*://[^\s:/@\"']+:(?!\*+|\$|\{|<|%s|password@|x@)[^\s@\"'/]{3,}@")),
    ("private key", re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----")),
    ("Google service-account key", re.compile(r"\"private_key_id\"\s*:\s*\"[0-9a-f]{20,}\"")),
    ("Google API key", re.compile(r"AIza[0-9A-Za-z_\-]{35}")),
    ("OAuth / access token", re.compile(r"\b(?:ya29\.[0-9A-Za-z_\-]{20,}|gh[pousr]_[0-9A-Za-z]{30,}|github_pat_[0-9A-Za-z_]{40,})")),
    ("JWT", re.compile(r"\beyJ[0-9A-Za-z_\-]{10,}\.eyJ[0-9A-Za-z_\-]{10,}\.[0-9A-Za-z_\-]{10,}")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
]
SENSITIVE_JSON_KEY = re.compile(r"(password|passwd|secret_data|private_key|client_secret|api_key|auth_token|access_token|service_token)", re.IGNORECASE)
# values that are references or placeholders, not secrets
BENIGN = re.compile(r"^(\s*|null|none|true|false|\(sensitive value\)|\*+|<[^>]*>|\$\{[^}]*\}|projects/.*/secrets/[^/]+(/versions/[^/]+)?|[A-Z_]+_FILE)$", re.IGNORECASE)


def _entropy(s: str) -> float:
    return -sum((s.count(c) / len(s)) * math.log2(s.count(c) / len(s)) for c in set(s)) if s else 0.0


def _hcl(path: Path) -> dict:
    import hcl2
    with path.open() as f:
        return hcl2.load(f)


def _tf_files(d: Path) -> list[Path]:
    fs = sorted(d.glob("*.tf"))
    if not fs:
        raise SystemExit(f"no .tf files in {d}")
    return fs


def _strip(s):
    return s.strip('"') if isinstance(s, str) else s


# ── config ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def check_config(directory: Path) -> list[str]:
    out: list[str] = []
    docs = [_hcl(f) for f in _tf_files(directory)]
    backends = [b for d in docs for t in d.get("terraform", []) for b in t.get("backend", [])]
    if not backends:
        out.append("terraform { backend } is missing: state would be written to the local disk")
    for b in backends:
        for name, body in b.items():
            if name == "__is_block__":
                continue
            if _strip(name) != "gcs":
                out.append(f"backend {_strip(name)!r}: only the gcs backend (versioned, CMEK, native locking) is supported")
            elif isinstance(body, dict) and {k for k in body if k != "__is_block__"} & {"bucket", "prefix", "kms_encryption_key", "encryption_key", "credentials"}:
                out.append("the gcs backend must be PARTIAL (bucket, prefix, kms_encryption_key come from -backend-config=backend.hcl): hard-coding them, or a credentials/encryption_key, puts them in git")
    for d in docs:
        for block in d.get("resource", []):
            for rtype, instances in block.items():
                rtype = _strip(rtype)
                if rtype in FORBIDDEN_RESOURCES:
                    out.append(f"resource {rtype} is forbidden: its secret value would be stored in Terraform state (provision it out of band, see docs/OPERATIONS.md)")
                for name, body in (instances.items() if isinstance(instances, dict) else []):
                    for attr in body if isinstance(body, dict) else []:
                        if attr != "__is_block__" and SECRET_ATTRS.search(attr) and rtype not in {"google_secret_manager_secret_iam_member"} and not attr.endswith(("_secret_id", "_secret_name")):
                            out.append(f"resource {rtype}.{_strip(name)} sets {attr}: a secret-valued attribute is stored in state")
        for p in d.get("provider", []):
            if any(_strip(k) in {"random", "tls"} for k in p if k != "__is_block__"):
                out.append("random/tls providers are not needed: generated secrets are stored in state")
        for t in d.get("terraform", []):
            for rp in t.get("required_providers", []):
                for k in rp:
                    if _strip(k) in {"random", "tls"}:
                        out.append(f"required provider {_strip(k)!r} is not allowed: generated values are stored in state")
    text = "\n".join(f.read_text() for f in _tf_files(directory))
    audit = re.search(r'resource\s+"google_storage_bucket"\s+"audit"\s*\{.*?\n\}\n', text, re.DOTALL)
    if not audit:
        out.append('resource "google_storage_bucket" "audit" not found')
    else:
        body = audit.group(0)
        for needle, why in [("is_locked", "retention_policy.is_locked"), ("public_access_prevention", "public_access_prevention"), ("var.min_audit_retention_days", "a minimum-retention precondition"),
                            ("var.lock_audit_retention", "a lock-required precondition")]:
            if needle not in body:
                out.append(f"the audit bucket does not set/check {why}")
        if not re.search(r'environment\s*==\s*"dev"\s*\|\|\s*var\.lock_audit_retention', body):
            out.append("the audit bucket lacks the precondition that rejects lock_audit_retention=false outside dev")
        if re.search(r"lifecycle_rule", body):
            out.append("the audit bucket must not have lifecycle rules (they could delete ledger objects)")
    if 'check "audit_bucket_is_worm"' not in text:
        out.append('check "audit_bucket_is_worm" (post-apply verification of the real bucket) is missing')
    if not re.search(r"worm-locked", text) or not re.search(r"unlocked-not-worm", text):
        out.append("an unlocked bucket must be labelled unlocked-not-worm, never worm")
    return out


# ── backend ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
def parse_backend_file(path: Path) -> dict[str, str]:
    cfg: dict[str, str] = {}
    for line in path.read_text().splitlines():
        m = re.match(r'^\s*([A-Za-z_][\w]*)\s*=\s*"([^"]*)"\s*(#.*)?$', line)
        if m:
            cfg[m.group(1)] = m.group(2)
        elif line.strip() and not line.lstrip().startswith(("#", "//")):
            return {"__unparsed__": line.strip()}
    return cfg


def check_backend(path: Path) -> list[str]:
    cfg = parse_backend_file(path)
    out: list[str] = []
    if "__unparsed__" in cfg:
        return [f"{path.name}: unsupported line (only key = \"value\"): {cfg['__unparsed__'][:40]}"]
    for k in ("bucket", "prefix", "kms_encryption_key"):
        if not cfg.get(k):
            out.append(f"{path.name}: {k} is required (private bucket, per-environment prefix, customer-managed encryption key)")
    if cfg.get("kms_encryption_key") and not KMS_KEY.match(cfg["kms_encryption_key"]):
        out.append(f"{path.name}: kms_encryption_key must be projects/P/locations/L/keyRings/R/cryptoKeys/K")
    if cfg.get("kms_encryption_key", "").count("/cryptoKeyVersions/"):
        out.append(f"{path.name}: use the key, not a key version, so key rotation does not break access to old state")
    for k in cfg:
        if k in {"credentials", "access_token", "encryption_key"}:
            out.append(f"{path.name}: {k} must not be set (use workload identity / ADC; a raw key or token is a secret in a file)")
    if cfg.get("bucket", "").startswith(("gs://", "http")):
        out.append(f"{path.name}: bucket is a name, not a URL")
    return out


# ── vars ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def parse_vars(path: Path) -> dict:
    if path.suffix == ".json":
        return json.loads(path.read_text())
    import hcl2
    with path.open() as f:
        d = hcl2.load(f)
    return {k: (_strip(v) if isinstance(v, str) else v) for k, v in d.items() if not k.startswith("__")}


def check_vars(path: Path, min_days: int = DEFAULT_MIN_RETENTION_DAYS) -> list[str]:
    v = parse_vars(path)
    env = str(v.get("environment", "dev"))
    if env == "dev":
        return []
    out: list[str] = []
    if v.get("lock_audit_retention") is not True:
        out.append(f"{path.name}: environment={env} requires lock_audit_retention = true (an unlocked retention policy can be removed, so the ledger is not WORM)")
    days = v.get("audit_retention_days", DEFAULT_MIN_RETENTION_DAYS)
    floor = int(v.get("min_audit_retention_days", min_days))
    if not isinstance(days, int) or days < floor:
        out.append(f"{path.name}: audit_retention_days={days} is below the required {floor}")
    if "min_audit_retention_days" in v and int(v["min_audit_retention_days"]) < min_days:
        out.append(f"{path.name}: min_audit_retention_days may not be lowered below {min_days} outside dev")
    return out


# ── scan ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _walk(node, path=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk(v, f"{path}[{i}]")
    else:
        yield path, node


def scan_text(text: str, name: str) -> list[str]:
    out: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for label, rx in PATTERNS:
            if rx.search(line):
                out.append(f"{name}:{lineno}: {label}")
    return out


def scan_json(doc, name: str) -> list[str]:
    out: list[str] = []
    for path, val in _walk(doc):
        leaf = path.rsplit(".", 1)[-1]
        if isinstance(val, str) and SENSITIVE_JSON_KEY.search(leaf) and not BENIGN.match(val) and not path.startswith(("configuration.", "variables.")):
            out.append(f"{name}: {path}: a secret-valued attribute holds a value")
        elif isinstance(val, str) and len(val) >= 24 and re.fullmatch(r"[A-Za-z0-9+/_\-=]{24,}", val) and _entropy(val) > 4.3 and SENSITIVE_JSON_KEY.search(path):
            out.append(f"{name}: {path}: high-entropy value under a secret-like name")
    return out


def scan_file(path: Path) -> list[str]:
    raw = path.read_text(errors="replace")
    out = scan_text(raw, path.name)
    try:
        doc = json.loads(raw)
    except ValueError:
        return out
    seen = set(out)
    return out + [f for f in scan_json(doc, path.name) if f not in seen]


# ── cli ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if len(a) < 2 or a[0] not in {"config", "backend", "vars", "scan"}:
        print(__doc__, file=sys.stderr)
        return 2
    cmd, targets = a[0], [Path(x) for x in a[1:]]
    findings: list[str] = []
    try:
        for t in targets:
            findings += {"config": check_config, "backend": check_backend, "vars": check_vars, "scan": scan_file}[cmd](t)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for f in findings:
        print(f"FAIL {f}")
    print(f"tf_guard {cmd}: {'FAILED' if findings else 'ok'} ({len(findings)} finding(s))")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
