"""Progressive multi-signal entity resolution with strict false-merge guards.

Resolution hierarchy (cheapest -> most expensive):
1. Exact normalized name match
2. Explicit alias registry lookup
3. Entity-type compatibility check (rejects cross-type merges)
4. Hard negative guards (version mismatch, CVE/INC ID mismatch, distinct suffix tokens)
5. Character/token string similarity
6. Optional embedding cosine similarity
7. Ambiguous band -> quarantine queue (never auto-merged silently)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

# Canonical catalog + known aliases for the Meridian Cloud Ecosystem.
# New aliases discovered during ingestion or human review can be registered dynamically.
CANONICAL_ENTITY_CATALOG: list[dict[str, Any]] = [
    # Companies
    {"type": "Company", "name": "Meridian Cloud Corp", "aliases": ["Meridian Cloud", "MCC", "Meridian"]},
    {"type": "Company", "name": "Meridian Payments EU", "aliases": ["Meridian Payments"]},
    {"type": "Company", "name": "Stratos Security GmbH", "aliases": ["Stratos Security", "StratosSec"]},
    {"type": "Company", "name": "Helios Data Systems", "aliases": ["Helios Data", "HDS"]},
    # Products
    {"type": "Product", "name": "AtlasPay", "aliases": ["Atlas Pay", "AtlasPay Platform"]},
    {"type": "Product", "name": "SignalGrid", "aliases": ["Signal Grid", "SG Telemetry"]},
    {"type": "Product", "name": "VaultEdge KMS", "aliases": ["VaultEdge", "Vault Edge"]},
    # Services
    {"type": "Service", "name": "CoreAuth Service", "aliases": ["CoreAuth", "CoreAuth v2", "Core Auth Service", "core-auth-svc", "CAS"]},
    {"type": "Service", "name": "CoreAuth v1", "aliases": ["CoreAuth v1 legacy", "legacy CoreAuth"]},
    {"type": "Service", "name": "TokenBroker", "aliases": ["Token Broker", "token-broker-svc"]},
    {"type": "Service", "name": "LedgerCore", "aliases": ["Ledger Core", "ledger-core-svc"]},
    {"type": "Service", "name": "SettlementRouter", "aliases": ["Settlement Router", "settlement-router-svc"]},
    {"type": "Service", "name": "IdentityGateway", "aliases": ["Identity Gateway", "identity-gateway-svc"]},
    {"type": "Service", "name": "KeyCustody Service", "aliases": ["KeyCustody", "Key Custody Service", "key-custody-svc"]},
    {"type": "Service", "name": "StreamIngest", "aliases": ["Stream Ingest", "stream-ingest-svc"]},
    {"type": "Service", "name": "Pulse API", "aliases": ["pulse-api", "pulse-api-svc"]},
    {"type": "Service", "name": "Pulse Billing", "aliases": ["pulse-billing", "pulse-billing-svc"]},
    {"type": "Service", "name": "AlertEngine", "aliases": ["Alert Engine", "alert-engine-svc"]},
    # Components
    {"type": "Component", "name": "jwt-verify-lib", "aliases": ["JWT Verify Library", "jwt-verify"]},
    {"type": "Component", "name": "jwt-sign-lib", "aliases": ["JWT Sign Library", "jwt-sign"]},
    {"type": "Component", "name": "tls-terminator", "aliases": ["TLS Terminator", "edge-tls-proxy"]},
    {"type": "Component", "name": "audit-emitter", "aliases": ["Audit Emitter"]},
    {"type": "Component", "name": "VaultEdge Agent", "aliases": ["VaultEdge Sidecar", "vaultedge-agent"]},
    # Technologies
    {"type": "Technology", "name": "PostgreSQL", "aliases": ["Postgres", "PostgreSQL 16"]},
    {"type": "Technology", "name": "Kafka", "aliases": ["Apache Kafka"]},
    {"type": "Technology", "name": "Redis", "aliases": []},
    {"type": "Technology", "name": "OpenTelemetry", "aliases": ["OTel", "OpenTelemetry Collector"]},
    {"type": "Technology", "name": "mTLS", "aliases": ["mutual TLS", "TLS 1.3"]},
    # Vulnerabilities
    {"type": "Vulnerability", "name": "CVE-2026-1042", "aliases": []},
    {"type": "Vulnerability", "name": "CVE-2026-1187", "aliases": []},
    {"type": "Vulnerability", "name": "CVE-2025-8831", "aliases": []},
    # Incidents
    {"type": "Incident", "name": "INC-2026-019", "aliases": []},
    {"type": "Incident", "name": "INC-2026-034", "aliases": []},
    {"type": "Incident", "name": "INC-2025-112", "aliases": []},
    # Standards
    {"type": "Standard", "name": "PCI-DSS 4.0", "aliases": ["PCI DSS 4.0", "PCI-DSS v4.0"]},
    {"type": "Standard", "name": "SOC 2 Type II", "aliases": ["SOC2 Type II", "SOC 2 Type 2"]},
    {"type": "Standard", "name": "ISO 27001", "aliases": ["ISO/IEC 27001"]},
    {"type": "Standard", "name": "FIPS 140-3", "aliases": ["FIPS 140-3 Level 3"]},
    {"type": "Standard", "name": "OAuth 2.1", "aliases": ["OAuth2.1"]},
    # Versions
    {"type": "Version", "name": "v3.2.0", "aliases": []},
    {"type": "Version", "name": "v2.8.0", "aliases": []},
    {"type": "Version", "name": "v2.8.1", "aliases": []},
    {"type": "Version", "name": "v2.8.2", "aliases": []},
    {"type": "Version", "name": "v4.1.0", "aliases": []},
    {"type": "Version", "name": "v4.1.2", "aliases": []},
    {"type": "Version", "name": "v2.4.1", "aliases": []},
    {"type": "Version", "name": "v1.9.4", "aliases": []},
    {"type": "Version", "name": "v1.7.2", "aliases": []},
    {"type": "Version", "name": "v1.7.3", "aliases": []},
    {"type": "Version", "name": "v3.0.4", "aliases": []},
    {"type": "Version", "name": "v2.6.0", "aliases": []},
    {"type": "Version", "name": "v2.1.3", "aliases": []},
    {"type": "Version", "name": "v2.3.0", "aliases": []},
    {"type": "Version", "name": "v1.9.0", "aliases": []},
    {"type": "Version", "name": "v2.5.4", "aliases": []},
    {"type": "Version", "name": "v1.4.2", "aliases": []},
    {"type": "Version", "name": "v1.4.5", "aliases": []},
    {"type": "Version", "name": "v1.2.0", "aliases": []},
    {"type": "Version", "name": "v2.2.0", "aliases": []},
    {"type": "Version", "name": "v2.2.3", "aliases": []},
    {"type": "Version", "name": "v1.5.1", "aliases": []},
    {"type": "Version", "name": "v1.6.0", "aliases": []},
    {"type": "Version", "name": "v1.8.0", "aliases": []},
]

ENTITY_PREFIX_MAP: dict[str, str] = {
    "Company": "company",
    "Product": "product",
    "Service": "service",
    "Component": "component",
    "Technology": "tech",
    "Version": "version",
    "Incident": "incident",
    "Vulnerability": "vuln",
    "Standard": "standard",
    "Document": "doc",
}

VERSION_TOKEN_RE = re.compile(r"\bv?\d+(?:\.\d+)*\b", re.IGNORECASE)
ID_CODE_RE = re.compile(r"\b(?:CVE|INC)-\d{4}-\d{3,5}\b", re.IGNORECASE)
OPPOSING_TOKEN_PAIRS = [
    ({"verify"}, {"sign"}),
    ({"api"}, {"billing"}),
    ({"cloud", "corp"}, {"payments", "eu"}),
    ({"kms"}, {"agent"}),
]


def normalize_name(text: str) -> str:
    """Normalize surface form for exact comparison (case, punctuation, hyphens, spaces)."""
    cleaned = text.strip().lower()
    cleaned = re.sub(r"[-_/]", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9.\s]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned or "unknown"


def make_canonical_id(entity_type: str, canonical_name: str) -> str:
    prefix = ENTITY_PREFIX_MAP.get(entity_type, entity_type.lower())
    return f"{prefix}:{slugify(canonical_name)}"


def string_similarity(a: str, b: str) -> float:
    na, nb = normalize_name(a), normalize_name(b)
    if not na or not nb:
        return 0.0
    seq = SequenceMatcher(None, na, nb).ratio()
    ta, tb = set(na.split()), set(nb.split())
    jaccard = len(ta & tb) / len(ta | tb) if (ta | tb) else 0.0
    return 0.65 * seq + 0.35 * jaccard


def has_hard_negative_conflict(name_a: str, name_b: str) -> str | None:
    """Guard against dangerous false merges on versions, IDs, or semantically distinct suffixes."""
    codes_a = {c.upper() for c in ID_CODE_RE.findall(name_a)}
    codes_b = {c.upper() for c in ID_CODE_RE.findall(name_b)}
    if codes_a and codes_b and codes_a != codes_b:
        return "id_code_mismatch"

    # Explicit version check (handles v1 vs v2, v1.4.2 vs v1.4.5, PCI-DSS 4.0 vs v4.0 allowed!)
    na, nb = normalize_name(name_a), normalize_name(name_b)
    va = {v.lstrip("v") for v in VERSION_TOKEN_RE.findall(na)}
    vb = {v.lstrip("v") for v in VERSION_TOKEN_RE.findall(nb)}
    # Treat "ii" == "2" for SOC 2 Type II
    if va != vb and (va or vb):
        # Allow "coreauth service" == "coreauth v2" only via explicit alias table, not fuzzy!
        return "version_mismatch"

    ta, tb = set(na.split()), set(nb.split())
    for left, right in OPPOSING_TOKEN_PAIRS:
        if (left.issubset(ta) and right.issubset(tb)) or (right.issubset(ta) and left.issubset(tb)):
            return "opposing_role_tokens"

    return None


@dataclass
class QuarantineRecord:
    raw_name: str
    entity_type: str
    candidate_id: str
    candidate_name: str
    score: float
    reason: str


@dataclass
class EntityResolver:
    """Stateful entity resolver maintaining alias lookup and ambiguity quarantine."""

    merge_threshold: float = 0.88
    review_threshold: float = 0.72
    disable_resolution: bool = False  # Set True ONLY for Failure Exercise #1
    _canonical_map: dict[tuple[str, str], str] = field(default_factory=dict)
    _alias_map: dict[tuple[str, str], str] = field(default_factory=dict)
    _id_to_name: dict[str, str] = field(default_factory=dict)
    _id_to_type: dict[str, str] = field(default_factory=dict)
    _id_to_aliases: dict[str, set[str]] = field(default_factory=dict)
    quarantine: list[QuarantineRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.disable_resolution:
            self.load_catalog(CANONICAL_ENTITY_CATALOG)

    def load_catalog(self, catalog: list[dict[str, Any]]) -> None:
        for entry in catalog:
            etype = entry["type"]
            cname = entry["name"]
            cid = make_canonical_id(etype, cname)
            self._id_to_name[cid] = cname
            self._id_to_type[cid] = etype
            self._id_to_aliases.setdefault(cid, set())
            self._canonical_map[(etype, normalize_name(cname))] = cid
            for alias in entry.get("aliases", []):
                self._alias_map[(etype, normalize_name(alias))] = cid
                self._id_to_aliases[cid].add(alias)

    def resolve(
        self, raw_name: str, entity_type: str
    ) -> tuple[str, str, float, str]:
        """Return (entity_id, canonical_name, confidence, method)."""
        norm = normalize_name(raw_name)
        if not norm:
            cid = make_canonical_id(entity_type, "unknown")
            return cid, raw_name, 0.0, "empty"

        if self.disable_resolution:
            # Deliberate Failure Exercise #1: every surface form becomes its own fragmented node.
            cid = make_canonical_id(entity_type, raw_name)
            return cid, raw_name.strip(), 0.5, "disabled_raw"

        # 1. Exact canonical normalized match
        key = (entity_type, norm)
        if key in self._canonical_map:
            cid = self._canonical_map[key]
            return cid, self._id_to_name[cid], 1.0, "exact_normalized"

        # 2. Explicit alias table match
        if key in self._alias_map:
            cid = self._alias_map[key]
            return cid, self._id_to_name[cid], 0.97, "alias_lookup"

        # 3 & 4 & 5. Same-type similarity scan with hard negative guards
        best_cid = ""
        best_score = 0.0
        for cid, cname in self._id_to_name.items():
            if self._id_to_type[cid] != entity_type:
                continue
            if has_hard_negative_conflict(raw_name, cname):
                continue
            score = string_similarity(raw_name, cname)
            if score > best_score:
                best_score = score
                best_cid = cid

        if best_cid and best_score >= self.merge_threshold:
            self._alias_map[key] = best_cid
            self._id_to_aliases[best_cid].add(raw_name.strip())
            return best_cid, self._id_to_name[best_cid], round(best_score, 3), "string_similarity"

        if best_cid and best_score >= self.review_threshold:
            self.quarantine.append(
                QuarantineRecord(
                    raw_name=raw_name,
                    entity_type=entity_type,
                    candidate_id=best_cid,
                    candidate_name=self._id_to_name[best_cid],
                    score=round(best_score, 3),
                    reason="ambiguous_similarity_band",
                )
            )

        # New distinct entity
        new_id = make_canonical_id(entity_type, raw_name)
        self._id_to_name[new_id] = raw_name.strip()
        self._id_to_type[new_id] = entity_type
        self._id_to_aliases.setdefault(new_id, set())
        self._canonical_map[key] = new_id
        return new_id, raw_name.strip(), 0.9, "new_canonical"

    def predict_same_entity(
        self, name_a: str, type_a: str, name_b: str, type_b: str
    ) -> tuple[bool, float, str]:
        """Predict whether two mentions denote the same entity."""
        if type_a != type_b:
            return False, 0.0, "type_mismatch"
        if self.disable_resolution:
            same = name_a.strip() == name_b.strip()
            return same, 1.0 if same else 0.0, "exact_only_disabled"

        na, nb = normalize_name(name_a), normalize_name(name_b)
        if na == nb:
            return True, 1.0, "exact_normalized"

        # Check explicit catalog/alias identity first
        id_a = self._canonical_map.get((type_a, na)) or self._alias_map.get((type_a, na))
        id_b = self._canonical_map.get((type_b, nb)) or self._alias_map.get((type_b, nb))
        if id_a and id_b:
            if id_a == id_b:
                return True, 0.97, "alias_registry"
            return False, 0.05, "distinct_canonical_ids"

        conflict = has_hard_negative_conflict(name_a, name_b)
        if conflict:
            return False, 0.0, conflict

        sim = string_similarity(name_a, name_b)
        if sim >= self.merge_threshold:
            return True, round(sim, 3), "string_similarity"
        return False, round(sim, 3), "below_threshold"

    def get_aliases(self, entity_id: str) -> list[str]:
        return sorted(self._id_to_aliases.get(entity_id, set()))


def evaluate_entity_resolution(
    pairs: list[dict[str, Any]], resolver: EntityResolver
) -> dict[str, Any]:
    """Compute precision, recall, F1, false merges, and false splits on labeled ER pairs."""
    tp = fp = fn = tn = 0
    errors: list[dict[str, Any]] = []
    for p in pairs:
        pred, score, method = resolver.predict_same_entity(
            p["name_a"], p["type_a"], p["name_b"], p["type_b"]
        )
        gold = bool(p["same_entity"])
        if pred and gold:
            tp += 1
        elif pred and not gold:
            fp += 1
            errors.append({"kind": "false_merge", "pair": p, "score": score, "method": method})
        elif not pred and gold:
            fn += 1
            errors.append({"kind": "false_split", "pair": p, "score": score, "method": method})
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "total_pairs": len(pairs),
        "tp": tp,
        "fp_false_merges": fp,
        "fn_false_splits": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "errors": errors,
    }
