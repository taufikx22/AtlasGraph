"""Materializes the Meridian Cloud Ecosystem synthetic benchmark corpus into data/raw/*.md,
along with entity-resolution labeled pairs and a stratified 60-question golden evaluation set.

Clearly labeled synthetic enterprise corpus designed specifically to contain:
- 10 entity types & 10 relationship types matching graph/ontology/ontology.yaml
- Real 1-hop, 2-hop, and 3-hop chains spanning separate documents
- Realistic alias variations (to test entity resolution)
- Intentional false-merge traps (similar names that are DISTINCT entities)
- Narrative/policy prose (where vector-only retrieval excels)
- Restricted ACL documents (to test authorization filtering)
- Unanswerable / out-of-scope questions (to test grounding & refusal)

Run once (or safely re-run) via:
    python scripts/build_corpus.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
EVAL_DIR = ROOT / "data" / "eval"
GOLD_DIR = ROOT / "evals"


def _doc(
    doc_id: str,
    title: str,
    doc_type: str,
    published_at: str,
    body: str,
    *,
    version: str = "1.0",
    visibility: str = "internal",
    tenant_id: str = "meridian",
    allowed_roles: list[str] | None = None,
) -> tuple[str, str]:
    roles = allowed_roles or ["engineer", "analyst", "security_admin"]
    roles_yaml = ", ".join(f'"{r}"' for r in roles)
    frontmatter = (
        "---\n"
        f'doc_id: "{doc_id}"\n'
        f'title: "{title}"\n'
        f'document_type: "{doc_type}"\n'
        f'published_at: "{published_at}"\n'
        f'version: "{version}"\n'
        f'visibility: "{visibility}"\n'
        f'tenant_id: "{tenant_id}"\n'
        f"allowed_roles: [{roles_yaml}]\n"
        "---\n\n"
    )
    return f"{doc_id}.md", frontmatter + body.strip() + "\n"


def build_documents() -> list[tuple[str, str]]:
    docs: list[tuple[str, str]] = []

    docs.append(
        _doc(
            "doc_001",
            "Meridian Cloud Corporate Structure and Subsidiaries",
            "corporate_overview",
            "2026-01-10",
            """
# Meridian Cloud Corporate Structure

Meridian Cloud Corp (also referred to as MCC or Meridian Cloud) is the parent holding company for all cloud infrastructure, payments, telemetry, and security offerings.

## Subsidiaries

- Meridian Payments EU is a wholly owned subsidiary of Meridian Cloud Corp based in Frankfurt. Meridian Payments EU owns and operates the AtlasPay platform for European settlement processing.
- Stratos Security GmbH (Stratos Security, StratosSec) is a subsidiary of Meridian Cloud Corp headquartered in Munich. Stratos Security GmbH owns KeyCustody Service and VaultEdge KMS.
- Helios Data Systems (Helios Data, HDS) is an acquired subsidiary that is part of Meridian Cloud Corp. Helios Data Systems owns SignalGrid and StreamIngest.

## Governance Summary

Each subsidiary maintains dedicated engineering ownership while inheriting corporate security baselines, including SOC 2 Type II and ISO 27001 controls. Corporate subsidiaries do not share direct billing databases; cross-subsidiary communication occurs strictly through authenticated internal APIs.
""",
        )
    )

    docs.append(
        _doc(
            "doc_002",
            "AtlasPay Platform Architecture Overview",
            "product_spec",
            "2026-02-04",
            """
# AtlasPay Platform Architecture

AtlasPay (also written as Atlas Pay or AtlasPay Platform) is the flagship real-time payment settlement product operated by Meridian Payments EU.

## Core Services

- LedgerCore (ledger-core-svc) is part of AtlasPay and manages double-entry settlement journals.
- SettlementRouter is part of AtlasPay and routes merchant clearing batches across card networks and SEPA rails.
- Pulse Billing is part of AtlasPay and calculates tiered merchant transaction fees. Note: Pulse Billing is an invoicing service and is distinct from Pulse API used by SignalGrid telemetry.

## Runtime Dependencies

AtlasPay depends on CoreAuth Service for request authentication and depends on KeyCustody Service for hardware-backed transaction signing. AtlasPay is released as v3.2.0 and implements PCI-DSS 4.0 and SOC 2 Type II compliance controls.

## Availability Target

AtlasPay targets 99.99% monthly availability for payment authorization endpoints. All settlement writes are idempotent over a 72-hour deduplication window, using deterministic merchant idempotency keys stored in PostgreSQL.
""",
        )
    )

    docs.append(
        _doc(
            "doc_003",
            "SignalGrid Telemetry Platform Overview",
            "product_spec",
            "2026-02-12",
            """
# SignalGrid Telemetry Platform

SignalGrid (sometimes abbreviated SG Telemetry or Signal Grid) is an enterprise observability and metrics aggregation product owned by Helios Data Systems.

## Architecture and Membership

- StreamIngest (stream-ingest-svc) is part of SignalGrid and buffers high-volume OpenTelemetry traces.
- Pulse API is part of SignalGrid and exposes real-time alert subscription webhooks. Pulse API is completely separate from Pulse Billing in AtlasPay.
- AlertEngine is part of SignalGrid and evaluates sliding-window anomaly thresholds.

## Dependencies and Standards

SignalGrid depends on IdentityGateway for tenant SSO verification and depends on CoreAuth Service for machine-to-machine token validation. SignalGrid uses Kafka for durable event streaming and OpenTelemetry for wire formatting. SignalGrid is released as v2.8.0 and implements SOC 2 Type II and ISO 27001.

## Retention Narrative

Raw trace spans are retained in hot tiered storage for 14 days by default. Enterprise customers may enable 90-day cold archival with immutable object locking; aggregated 5-minute metric rollups remain searchable for 13 months unless a shorter regional GDPR window is configured.
""",
        )
    )

    docs.append(
        _doc(
            "doc_004",
            "VaultEdge KMS Product Specification",
            "product_spec",
            "2026-02-18",
            """
# VaultEdge KMS Product Specification

VaultEdge KMS (also called VaultEdge or Vault Edge) is a managed cryptographic key lifecycle product owned by Stratos Security GmbH.

## Components and Services

- KeyCustody Service is part of VaultEdge KMS and handles envelope encryption, HSM wrapping, and rotation schedules.
- VaultEdge Agent is a lightweight sidecar component that is part of VaultEdge KMS. VaultEdge Agent caches short-lived data encryption keys inside customer pods and is distinct from the VaultEdge KMS control plane product.

## Dependencies and Compliance

VaultEdge KMS depends on CoreAuth Service for operator RBAC enforcement and depends on tls-terminator for mTLS ingress termination. VaultEdge KMS is released as v4.1.0, implements FIPS 140-3, ISO 27001, and SOC 2 Type II, and is compatible with AtlasPay and SignalGrid.

## Key Rotation Policy

Customer-managed master keys must rotate at least once every 365 days by default. Regulated payment tenants operating under PCI-DSS 4.0 must enable automated 90-day rotation. Emergency compromise rotation invalidates active VaultEdge Agent caches within 60 seconds using signed revocation broadcasts.
""",
        )
    )

    docs.append(
        _doc(
            "doc_005",
            "CoreAuth Service Architecture and Operations",
            "service_runbook",
            "2026-03-01",
            """
# CoreAuth Service Runbook

CoreAuth Service (also known as CoreAuth, CAS, Core Auth Service, or core-auth-svc) is the centralized identity and policy enforcement microservice owned by Meridian Cloud Corp.

## Dependencies

CoreAuth Service depends on TokenBroker for OAuth 2.1 token exchange and depends on tls-terminator for mTLS handshake validation. CoreAuth Service uses PostgreSQL for policy storage and uses audit-emitter to stream immutable authentication logs.

## Standards and Releases

CoreAuth Service implements OAuth 2.1 and SOC 2 Type II. Its current production branch is released as v2.4.1. Operators should note that CoreAuth v1 (legacy v1.9.4) has been deprecated and is distinct from the CoreAuth v2 (v2.4.1) service architecture.

## Request Timeout and Backoff Policy

Upstream callers of CoreAuth Service should configure a 300ms connect timeout and a 1200ms read timeout. Transient HTTP 503 responses must be retried using exponential backoff with full jitter: initial delay 50ms, multiplier 2.0, maximum 3 retries, and a total retry budget of 800ms.
""",
        )
    )

    docs.append(
        _doc(
            "doc_006",
            "TokenBroker Service Specification",
            "service_runbook",
            "2026-03-04",
            """
# TokenBroker Service Specification

TokenBroker (token-broker-svc) is a security-critical microservice owned by Meridian Cloud Corp that mints, rotates, and validates short-lived JWT access tokens.

## Dependencies

TokenBroker depends on jwt-verify-lib for signature validation and header parsing. TokenBroker also uses jwt-sign-lib (a separate signing component from jwt-verify-lib) for asymmetric EdDSA token issuance. TokenBroker depends on KeyCustody Service to protect private signing keys inside HSM partitions.

## Releases and Protocols

TokenBroker is released as v1.7.2 and implements OAuth 2.1. TokenBroker uses Redis for ephemeral revocation denylists and is compatible with CoreAuth Service v2.4.1.

## Token Lifetime Guidance

Access tokens issued to external merchants expire after 15 minutes. Internal service-to-service tokens expire after 5 minutes and cannot be refreshed silently without presenting an attested mTLS client certificate validated by tls-terminator.
""",
        )
    )

    docs.append(
        _doc(
            "doc_007",
            "LedgerCore Settlement Service Runbook",
            "service_runbook",
            "2026-03-07",
            """
# LedgerCore Service Runbook

LedgerCore (ledger-core-svc, Ledger Core) is part of AtlasPay and is owned by Meridian Payments EU. It executes atomic double-entry postings for every settled transaction.

## Dependencies

LedgerCore depends on TokenBroker to verify authorization scopes before committing ledger entries. LedgerCore uses PostgreSQL for strongly consistent ACID storage and depends on audit-emitter for immutable regulatory journals.

## Compliance and Release

LedgerCore is released as v3.0.4 and implements PCI-DSS 4.0. It is compatible with AtlasPay v3.2.0 and requires PostgreSQL 16 or newer for partition pruning efficiency.

## Reconciliation Window

Every UTC midnight, LedgerCore executes a three-way reconciliation job comparing internal journal totals, SettlementRouter batch acknowledgments, and external bank clearing statements. Discrepancies exceeding 0.01 EUR trigger a Sev-2 alert to payments operations.
""",
        )
    )

    docs.append(
        _doc(
            "doc_008",
            "SettlementRouter Service Documentation",
            "service_runbook",
            "2026-03-09",
            """
# SettlementRouter Documentation

SettlementRouter is part of AtlasPay and owned by Meridian Payments EU. It orchestrates outbound clearing instructions to card schemes and SEPA Instant endpoints.

## Dependencies

SettlementRouter depends on LedgerCore to reserve funds prior to transmission and depends on TokenBroker for scheme-gateway authentication tokens. SettlementRouter uses Kafka for asynchronous retry queues and uses audit-emitter for settlement compliance trails.

## Versions and Compatibility

SettlementRouter is released as v2.6.0, implements PCI-DSS 4.0, and is compatible with LedgerCore v3.0.4.

## Circuit Breaker Policy

If an external card network error rate exceeds 15% across 200 consecutive calls, SettlementRouter opens its circuit breaker for 45 seconds and routes eligible traffic to the secondary clearing processor. Half-open probes admit 5% of volume before closing the breaker.
""",
        )
    )

    docs.append(
        _doc(
            "doc_009",
            "IdentityGateway Service Specification",
            "service_runbook",
            "2026-03-11",
            """
# IdentityGateway Service

IdentityGateway is owned by Helios Data Systems and provides SAML/OIDC federation for SignalGrid customers and internal data pipelines.

## Dependencies

IdentityGateway depends on TokenBroker to exchange external SAML assertions into internal Meridian JWTs. IdentityGateway also depends on jwt-verify-lib to validate upstream identity provider signatures, and depends on tls-terminator for external HTTPS termination.

## Compliance and Releases

IdentityGateway is released as v2.1.3 and implements OAuth 2.1 and ISO 27001.

## Session Revocation Behavior

When a tenant administrator revokes a user session in IdentityGateway, a revocation event is published onto Kafka. Downstream AlertEngine and Pulse API instances consume the event and invalidate local session caches within 10 seconds.
""",
        )
    )

    docs.append(
        _doc(
            "doc_010",
            "KeyCustody Service Architecture",
            "service_runbook",
            "2026-03-14",
            """
# KeyCustody Service Architecture

KeyCustody Service is owned by Stratos Security GmbH and is part of VaultEdge KMS. It manages envelope encryption, HSM-backed signing operations, and tenant key rotation.

## Dependencies

KeyCustody Service depends on tls-terminator for mutually authenticated gRPC ingress and uses PostgreSQL for encrypted key metadata. It uses audit-emitter to record every decrypt and sign operation for forensic review.

## Compliance and Version

KeyCustody Service is released as v4.1.2 and implements FIPS 140-3 and PCI-DSS 4.0. It is compatible with VaultEdge KMS v4.1.0 and TokenBroker v1.7.2.

## HSM Quorum Procedure

Unsealing a production HSM partition requires 3 of 5 designated security custodians to submit hardware-token approvals inside an air-gapped signing ceremony. No single engineer can export raw root key material under any circumstance.
""",
        )
    )

    docs.append(
        _doc(
            "doc_011",
            "StreamIngest and Pulse API Service Docs",
            "service_runbook",
            "2026-03-16",
            """
# StreamIngest and Pulse API

StreamIngest (stream-ingest-svc) and Pulse API are part of SignalGrid and owned by Helios Data Systems.

## StreamIngest

StreamIngest depends on IdentityGateway for tenant token validation and uses Kafka for partitioned buffering. It uses OpenTelemetry Collector protocols and is released as v2.8.1.

## Pulse API

Pulse API depends on CoreAuth Service for webhook subscription authorization and depends on AlertEngine for triggered anomaly payloads. Pulse API is released as v2.3.0. Reminder: Pulse API handles telemetry webhooks and must not be confused with Pulse Billing in AtlasPay.

## Backpressure Policy

When Kafka consumer lag exceeds 500,000 spans per partition, StreamIngest applies adaptive sampling to non-error debug traces while preserving 100% of error spans and payment-tagged audit events.
""",
        )
    )

    docs.append(
        _doc(
            "doc_012",
            "Pulse Billing and AlertEngine Documentation",
            "service_runbook",
            "2026-03-18",
            """
# Pulse Billing and AlertEngine

## Pulse Billing

Pulse Billing is part of AtlasPay and owned by Meridian Payments EU. Pulse Billing depends on LedgerCore to compute settlement fee totals and uses PostgreSQL for invoice line items. Pulse Billing is released as v1.9.0 and implements PCI-DSS 4.0. Note: Pulse Billing is strictly an invoicing service, separate from SignalGrid's Pulse API.

## AlertEngine

AlertEngine is part of SignalGrid and owned by Helios Data Systems. AlertEngine depends on StreamIngest for windowed metric streams and uses Redis for rolling deduplication states. AlertEngine is released as v2.5.4 and implements SOC 2 Type II.

## Billing Dispute SLA

Merchants may contest Pulse Billing invoice calculations within 30 calendar days of statement issuance. Finance engineering responds to dispute tickets within 2 business days with a signed LedgerCore export.
""",
        )
    )

    docs.append(
        _doc(
            "doc_013",
            "jwt-verify-lib Component Specification",
            "component_spec",
            "2026-03-20",
            """
# jwt-verify-lib

jwt-verify-lib (also referred to as JWT Verify Library or jwt-verify) is a shared Rust-and-Python cryptographic verification component owned by Meridian Cloud Corp.

## Consumers and Distinction

jwt-verify-lib is used by TokenBroker and IdentityGateway to validate inbound JWT signatures and claims. It is distinct from jwt-sign-lib, which only performs token signing.

## Versions and Security

jwt-verify-lib v1.4.2 is the vulnerable legacy release affected by CVE-2026-1042. The vulnerability was fixed in v1.4.5. jwt-verify-lib depends on mTLS header normalization conventions and implements OAuth 2.1.

## Maintenance Guidance

All dependent services must upgrade to jwt-verify-lib v1.4.5 or newer and run the strict algorithm-confusion regression test suite prior to production promotion.
""",
        )
    )

    docs.append(
        _doc(
            "doc_014",
            "jwt-sign-lib Component Specification",
            "component_spec",
            "2026-03-21",
            """
# jwt-sign-lib

jwt-sign-lib is an internal token signing component owned by Meridian Cloud Corp. It generates compact JWS signatures using Ed25519 and RS256 keys delegated through KeyCustody Service.

## Usage and Version

jwt-sign-lib is used by TokenBroker and is released as v1.2.0. jwt-sign-lib is NOT affected by CVE-2026-1042 and is a separate codebase from jwt-verify-lib.

## Key Binding Rule

Every issued header must include an explicit `kid` claim matching an active KeyCustody Service rotation epoch. Fallback to embedded JWK headers is unconditionally disabled.
""",
        )
    )

    docs.append(
        _doc(
            "doc_015",
            "tls-terminator Edge Proxy Component",
            "component_spec",
            "2026-03-22",
            """
# tls-terminator Component Specification

tls-terminator (also known as TLS Terminator or edge-tls-proxy) is a shared Envoy-based ingress component owned by Stratos Security GmbH.

## Runtime Usage

CoreAuth Service, VaultEdge KMS, IdentityGateway, and KeyCustody Service all depend on tls-terminator for mTLS termination and cipher-suite enforcement.

## Releases and Vulnerability Status

tls-terminator v2.2.0 is affected by CVE-2026-1187. A patched release is fixed in v2.2.3. tls-terminator uses mTLS and implements FIPS 140-3.

## Cipher Suite Policy

Production clusters permit only TLS 1.3 cipher suites with forward secrecy. Legacy TLS 1.0, TLS 1.1, and CBC-mode TLS 1.2 ciphers are rejected during handshake negotiation.
""",
        )
    )

    docs.append(
        _doc(
            "doc_016",
            "audit-emitter Component Specification",
            "component_spec",
            "2026-03-23",
            """
# audit-emitter Component Specification

audit-emitter is a structured compliance logging component owned by Meridian Cloud Corp. It appends cryptographically chained JSONL events to tamper-evident storage.

## Services Using audit-emitter

CoreAuth Service, LedgerCore, SettlementRouter, and KeyCustody Service use audit-emitter to satisfy regulatory non-repudiation requirements. audit-emitter uses Kafka for buffered delivery and implements SOC 2 Type II and PCI-DSS 4.0.

## Releases

audit-emitter is released as v1.8.0. Its predecessor v1.5.1 was affected by CVE-2025-8831, which was fixed in v1.6.0.

## Tamper Evidence

Each emitted audit batch includes a SHA-256 hash chaining the previous batch digest. Hourly anchors are replicated to a write-once bucket owned by Stratos Security GmbH.
""",
        )
    )

    docs.append(
        _doc(
            "doc_017",
            "VaultEdge Agent Sidecar Component",
            "component_spec",
            "2026-03-24",
            """
# VaultEdge Agent Sidecar

VaultEdge Agent is a Kubernetes sidecar component that is part of VaultEdge KMS and owned by Stratos Security GmbH. VaultEdge Agent is distinct from the VaultEdge KMS managed product.

## Dependencies and Releases

VaultEdge Agent depends on KeyCustody Service for key unwrapping and depends on tls-terminator for outbound mTLS tunnels. VaultEdge Agent is released as v4.1.0 and is compatible with VaultEdge KMS v4.1.0.

## Local Cache Safety

Cached encryption keys are held strictly in locked memory pages (`mlock`) and never written to container ephemeral disks. Memory is zeroed immediately upon pod termination or revocation signal receipt.
""",
        )
    )

    docs.append(
        _doc(
            "doc_018",
            "Security Advisory: CVE-2026-1042 (JWT Algorithm Confusion)",
            "security_advisory",
            "2026-04-02",
            """
# Security Advisory: CVE-2026-1042

Severity: Critical (CVSS 9.3)

## Summary

CVE-2026-1042 is an algorithm confusion vulnerability in jwt-verify-lib v1.4.2 that permits a crafted token header to downgrade signature verification under specific misconfigured issuer caches.

## Affected Entities

jwt-verify-lib is directly affected by CVE-2026-1042. TokenBroker is affected by CVE-2026-1042 because it depends on jwt-verify-lib. IdentityGateway is also affected by CVE-2026-1042 because it validates upstream IdP signatures via jwt-verify-lib.

## Remediation

CVE-2026-1042 is fixed in v1.4.5 of jwt-verify-lib. Operators must verify deployment manifests and restart TokenBroker and IdentityGateway pods after upgrading. Note that jwt-sign-lib is unaffected.
""",
        )
    )

    docs.append(
        _doc(
            "doc_019",
            "Security Advisory: CVE-2026-1187 (mTLS Session Ticket Replay)",
            "security_advisory",
            "2026-04-09",
            """
# Security Advisory: CVE-2026-1187

Severity: High (CVSS 8.1)

## Summary

CVE-2026-1187 enables limited replay of resumed TLS 1.3 session tickets across horizontally scaled ingress nodes in tls-terminator v2.2.0 when ticket keys are rotated asynchronously.

## Impact

tls-terminator is affected by CVE-2026-1187. Because CoreAuth Service, VaultEdge KMS, IdentityGateway, and KeyCustody Service depend on tls-terminator, their edge ingress endpoints are exposed until patched.

## Fix

CVE-2026-1187 is fixed in v2.2.3 of tls-terminator. As an immediate mitigation prior to upgrade, disable TLS session ticket resumption and rely on full handshake negotiation.
""",
        )
    )

    docs.append(
        _doc(
            "doc_020",
            "Security Advisory: CVE-2025-8831 (Audit Buffer Truncation)",
            "security_advisory",
            "2025-11-15",
            """
# Security Advisory: CVE-2025-8831

Severity: Medium (CVSS 6.4)

## Summary

CVE-2025-8831 caused silent truncation of structured audit payloads exceeding 64 KB in audit-emitter v1.5.1, potentially breaking hash-chain validation for large batch settlements.

## Remediation

audit-emitter v1.5.1 was affected by CVE-2025-8831. The issue was fixed in v1.6.0 by streaming chunked frames up to 4 MB. Current production deployments running v1.8.0 are fully remediated.
""",
        )
    )

    docs.append(
        _doc(
            "doc_021",
            "Post-Incident Report: INC-2026-019 (Token Validation Outage)",
            "incident_report",
            "2026-04-05",
            """
# Post-Incident Report: INC-2026-019

Date: 2026-04-03 | Duration: 47 minutes | Severity: Sev-1

## Summary

During an emergency rollout triggered by CVE-2026-1042 mitigations, a malformed revocation key format caused TokenBroker to reject valid access tokens across EU clusters.

## Affected Systems

TokenBroker was directly affected by INC-2026-019. Downstream, CoreAuth Service and LedgerCore experienced cascading 401 failures, causing SettlementRouter batch delays in AtlasPay.

## Remediation and Fix

INC-2026-019 was fixed in v1.7.3 of TokenBroker, adding schema pre-validation before loading revocation keys into Redis. A staging canary gate now blocks key-format mismatches prior to production promotion.
""",
        )
    )

    docs.append(
        _doc(
            "doc_022",
            "Post-Incident Report: INC-2026-034 (mTLS Handshake Storm)",
            "incident_report",
            "2026-04-14",
            """
# Post-Incident Report: INC-2026-034

Date: 2026-04-11 | Duration: 28 minutes | Severity: Sev-2

## Summary

Disabling session ticket resumption as a temporary workaround for CVE-2026-1187 triggered a CPU saturation spike on tls-terminator pods during morning traffic ramp-up.

## Affected Systems

tls-terminator and KeyCustody Service were affected by INC-2026-034, elevating signing latency for VaultEdge KMS and AtlasPay settlement calls.

## Resolution

Horizontal pod autoscaler minimums were doubled and INC-2026-034 was fixed in v2.2.3 of tls-terminator with synchronized ticket-key rotation.
""",
        )
    )

    docs.append(
        _doc(
            "doc_023",
            "Post-Incident Report: INC-2025-112 (Kafka Partition Stall)",
            "incident_report",
            "2025-12-03",
            """
# Post-Incident Report: INC-2025-112

Date: 2025-12-01 | Duration: 63 minutes | Severity: Sev-2

## Summary

A broker disk failure caused leader election storms on Kafka clusters backing StreamIngest, stalling AlertEngine evaluations for SignalGrid enterprise customers.

## Affected Systems

StreamIngest and AlertEngine were affected by INC-2025-112. Payment settlement services in AtlasPay were unaffected because AtlasPay uses separate Kafka clusters.

## Resolution

INC-2025-112 was fixed in v2.8.2 of StreamIngest with improved partition rebalancing timeouts and automated dead-broker fencing.
""",
        )
    )

    docs.append(
        _doc(
            "doc_024",
            "Compliance Mapping: PCI-DSS 4.0 and FIPS 140-3",
            "compliance_standard",
            "2026-02-25",
            """
# Compliance Mapping: PCI-DSS 4.0 and FIPS 140-3

## PCI-DSS 4.0

PCI-DSS 4.0 (also written PCI DSS 4.0 or PCI-DSS v4.0) governs payment cardholder environments. Within Meridian Cloud Corp, AtlasPay, LedgerCore, SettlementRouter, Pulse Billing, KeyCustody Service, and audit-emitter implement PCI-DSS 4.0.

## FIPS 140-3

FIPS 140-3 validates cryptographic modules handling sensitive key material. VaultEdge KMS, KeyCustody Service, and tls-terminator implement FIPS 140-3.

## Audit Retention Narrative

PCI-DSS 4.0 requires retaining audit trail history for at least 12 months, with at least the most recent 3 months immediately available for rapid forensic analysis. Immutable hashes produced by audit-emitter fulfill the log-integrity control.
""",
        )
    )

    docs.append(
        _doc(
            "doc_025",
            "Compliance Mapping: SOC 2 Type II, ISO 27001, and OAuth 2.1",
            "compliance_standard",
            "2026-02-27",
            """
# Compliance Mapping: SOC 2 Type II, ISO 27001, and OAuth 2.1

## SOC 2 Type II

SOC 2 Type II (also written SOC2 Type II or SOC 2 Type 2) applies across AtlasPay, SignalGrid, VaultEdge KMS, CoreAuth Service, AlertEngine, and audit-emitter.

## ISO 27001

ISO 27001 certification covers SignalGrid, VaultEdge KMS, and IdentityGateway.

## OAuth 2.1

OAuth 2.1 mandates PKCE for public clients and forbids implicit grant flows. CoreAuth Service, TokenBroker, IdentityGateway, and jwt-verify-lib implement OAuth 2.1.

## Evidence Collection Cadence

Automated compliance collectors export configuration snapshots weekly to Stratos Security GmbH auditors. Any drift from baseline IAM policies must be remediated within 72 hours for critical services.
""",
        )
    )

    docs.append(
        _doc(
            "doc_026",
            "Technology Standards: PostgreSQL, Kafka, Redis, OpenTelemetry, mTLS",
            "tech_standard",
            "2026-01-22",
            """
# Core Infrastructure Technologies

## PostgreSQL

PostgreSQL 16 is the standardized relational database. CoreAuth Service, LedgerCore, KeyCustody Service, and Pulse Billing use PostgreSQL. Automated point-in-time recovery backups run continuously with a 5-minute RPO.

## Kafka

Kafka provides durable event streaming for SignalGrid (StreamIngest), SettlementRouter retry queues, and audit-emitter buffering.

## Redis

Redis provides ephemeral state storage for TokenBroker revocation denylists and AlertEngine rolling deduplication windows. Redis instances are never used as the system of record for financial data.

## OpenTelemetry and mTLS

OpenTelemetry standardizes distributed tracing across SignalGrid and StreamIngest. mTLS is enforced across internal service-to-service boundaries via tls-terminator.
""",
        )
    )

    docs.append(
        _doc(
            "doc_027",
            "Incident Severity Classification and Escalation Policy",
            "policy",
            "2026-01-15",
            """
# Incident Severity Policy

## Severity Levels

- **Sev-1 (Critical):** Complete outage of a revenue-generating product such as AtlasPay, active security exploit, or confirmed data exposure. On-call paging requires acknowledgment within 5 minutes and executive notification within 15 minutes.
- **Sev-2 (High):** Significant degradation affecting a major region or core service (e.g., delayed settlements or stalled AlertEngine notifications). Acknowledgment SLA is 15 minutes.
- **Sev-3 (Moderate):** Minor customer-visible defect with a documented workaround. Triaged during business hours within 4 hours.

## Postmortem Requirement

Every Sev-1 and Sev-2 incident requires a blameless post-incident report published within 5 business days of resolution, containing timeline, root cause, affected services, and tracked preventive actions.
""",
        )
    )

    docs.append(
        _doc(
            "doc_028",
            "Legacy CoreAuth v1 Deprecation Notice",
            "deprecation_notice",
            "2025-10-05",
            """
# Legacy CoreAuth v1 Deprecation Notice

CoreAuth v1 (released as v1.9.4) is the deprecated monolithic authentication server previously operated by Meridian Cloud Corp.

## Important Distinction

CoreAuth v1 is architecturally distinct from CoreAuth Service (CoreAuth v2, released as v2.4.1). CoreAuth v1 does not depend on TokenBroker or jwt-verify-lib and does not implement OAuth 2.1.

## Sunset Timeline

All legacy integrations must migrate off CoreAuth v1 by Q4 2026. No new features or non-critical bug fixes are shipped for v1.9.4.
""",
        )
    )

    docs.append(
        _doc(
            "doc_029",
            "Restricted Security Briefing: Zero-Day Response Playbook",
            "restricted_security",
            "2026-04-16",
            """
# Restricted Security Briefing: Zero-Day Response Playbook

Classification: Security Admin Only

## Internal Assessment

Following CVE-2026-1042 and CVE-2026-1187, Stratos Security GmbH maintains a restricted emergency freeze procedure for KeyCustody Service and TokenBroker. In the event of an active exploit, security administrators may execute the `BREAKGLASS-ROTATE-ALL` protocol to revoke all signing epochs simultaneously.

## Restricted Root-Cause Note

During internal red-team testing, an unreleased staging build of KeyCustody Service (v4.2.0-rc1) exhibited a timing side-channel under synthetic load. Production v4.1.2 is unaffected. Access to this advisory is restricted to the `security_admin` role.
""",
            visibility="restricted",
            allowed_roles=["security_admin"],
        )
    )

    docs.append(
        _doc(
            "doc_030",
            "Meridian Cloud Platform Release Matrix (Q2 2026)",
            "release_matrix",
            "2026-04-18",
            """
# Platform Release Matrix (Q2 2026)

| Entity | Current Version | Owner | Key Standard |
|---|---|---|---|
| AtlasPay | v3.2.0 | Meridian Payments EU | PCI-DSS 4.0 |
| SignalGrid | v2.8.0 | Helios Data Systems | ISO 27001 |
| VaultEdge KMS | v4.1.0 | Stratos Security GmbH | FIPS 140-3 |
| CoreAuth Service | v2.4.1 | Meridian Cloud Corp | OAuth 2.1 |
| TokenBroker | v1.7.2 | Meridian Cloud Corp | OAuth 2.1 |
| LedgerCore | v3.0.4 | Meridian Payments EU | PCI-DSS 4.0 |
| SettlementRouter | v2.6.0 | Meridian Payments EU | PCI-DSS 4.0 |
| IdentityGateway | v2.1.3 | Helios Data Systems | ISO 27001 |
| KeyCustody Service | v4.1.2 | Stratos Security GmbH | FIPS 140-3 |
| StreamIngest | v2.8.1 | Helios Data Systems | SOC 2 Type II |
| Pulse API | v2.3.0 | Helios Data Systems | SOC 2 Type II |
| Pulse Billing | v1.9.0 | Meridian Payments EU | PCI-DSS 4.0 |
| AlertEngine | v2.5.4 | Helios Data Systems | SOC 2 Type II |
| jwt-verify-lib | v1.4.5 | Meridian Cloud Corp | OAuth 2.1 |
| jwt-sign-lib | v1.2.0 | Meridian Cloud Corp | OAuth 2.1 |
| tls-terminator | v2.2.3 | Stratos Security GmbH | FIPS 140-3 |
| audit-emitter | v1.8.0 | Meridian Cloud Corp | SOC 2 Type II |
| VaultEdge Agent | v4.1.0 | Stratos Security GmbH | FIPS 140-3 |

## Upgrade Policy

Services failing a critical CVE remediation window longer than 14 days automatically enter deployment freeze until updated to the fixed release version.
""",
        )
    )

    return docs


def build_er_pairs() -> list[dict]:
    """Labeled entity-resolution pairs covering true aliases and intentional false-merge traps."""
    return [
        # True merges (same_entity = true)
        {"name_a": "CoreAuth Service", "type_a": "Service", "name_b": "CoreAuth", "type_b": "Service", "same_entity": True, "reason": "short alias"},
        {"name_a": "CoreAuth Service", "type_a": "Service", "name_b": "CAS", "type_b": "Service", "same_entity": True, "reason": "acronym alias"},
        {"name_a": "CoreAuth Service", "type_a": "Service", "name_b": "core-auth-svc", "type_b": "Service", "same_entity": True, "reason": "kebab service alias"},
        {"name_a": "CoreAuth Service", "type_a": "Service", "name_b": "Core Auth Service", "type_b": "Service", "same_entity": True, "reason": "whitespace variant"},
        {"name_a": "Meridian Cloud Corp", "type_a": "Company", "name_b": "Meridian Cloud", "type_b": "Company", "same_entity": True, "reason": "short legal name"},
        {"name_a": "Meridian Cloud Corp", "type_a": "Company", "name_b": "MCC", "type_b": "Company", "same_entity": True, "reason": "acronym alias"},
        {"name_a": "Stratos Security GmbH", "type_a": "Company", "name_b": "Stratos Security", "type_b": "Company", "same_entity": True, "reason": "dropped suffix"},
        {"name_a": "Stratos Security GmbH", "type_a": "Company", "name_b": "StratosSec", "type_b": "Company", "same_entity": True, "reason": "abbreviated alias"},
        {"name_a": "Helios Data Systems", "type_a": "Company", "name_b": "Helios Data", "type_b": "Company", "same_entity": True, "reason": "dropped suffix"},
        {"name_a": "Helios Data Systems", "type_a": "Company", "name_b": "HDS", "type_b": "Company", "same_entity": True, "reason": "acronym alias"},
        {"name_a": "AtlasPay", "type_a": "Product", "name_b": "Atlas Pay", "type_b": "Product", "same_entity": True, "reason": "spacing variant"},
        {"name_a": "AtlasPay", "type_a": "Product", "name_b": "AtlasPay Platform", "type_b": "Product", "same_entity": True, "reason": "suffix variant"},
        {"name_a": "SignalGrid", "type_a": "Product", "name_b": "Signal Grid", "type_b": "Product", "same_entity": True, "reason": "spacing variant"},
        {"name_a": "SignalGrid", "type_a": "Product", "name_b": "SG Telemetry", "type_b": "Product", "same_entity": True, "reason": "acronym alias"},
        {"name_a": "VaultEdge KMS", "type_a": "Product", "name_b": "VaultEdge", "type_b": "Product", "same_entity": True, "reason": "short name"},
        {"name_a": "VaultEdge KMS", "type_a": "Product", "name_b": "Vault Edge", "type_b": "Product", "same_entity": True, "reason": "spacing variant"},
        {"name_a": "jwt-verify-lib", "type_a": "Component", "name_b": "JWT Verify Library", "type_b": "Component", "same_entity": True, "reason": "expanded alias"},
        {"name_a": "jwt-verify-lib", "type_a": "Component", "name_b": "jwt-verify", "type_b": "Component", "same_entity": True, "reason": "short slug"},
        {"name_a": "tls-terminator", "type_a": "Component", "name_b": "TLS Terminator", "type_b": "Component", "same_entity": True, "reason": "case/spacing"},
        {"name_a": "tls-terminator", "type_a": "Component", "name_b": "edge-tls-proxy", "type_b": "Component", "same_entity": True, "reason": "known alias"},
        {"name_a": "PCI-DSS 4.0", "type_a": "Standard", "name_b": "PCI DSS 4.0", "type_b": "Standard", "same_entity": True, "reason": "hyphen variant"},
        {"name_a": "PCI-DSS 4.0", "type_a": "Standard", "name_b": "PCI-DSS v4.0", "type_b": "Standard", "same_entity": True, "reason": "version prefix"},
        {"name_a": "SOC 2 Type II", "type_a": "Standard", "name_b": "SOC2 Type II", "type_b": "Standard", "same_entity": True, "reason": "spacing variant"},
        {"name_a": "SOC 2 Type II", "type_a": "Standard", "name_b": "SOC 2 Type 2", "type_b": "Standard", "same_entity": True, "reason": "numeral variant"},
        {"name_a": "LedgerCore", "type_a": "Service", "name_b": "ledger-core-svc", "type_b": "Service", "same_entity": True, "reason": "kebab slug"},
        {"name_a": "TokenBroker", "type_a": "Service", "name_b": "token-broker-svc", "type_b": "Service", "same_entity": True, "reason": "kebab slug"},
        {"name_a": "StreamIngest", "type_a": "Service", "name_b": "stream-ingest-svc", "type_b": "Service", "same_entity": True, "reason": "kebab slug"},
        # False-merge traps (same_entity = false)
        {"name_a": "CoreAuth Service", "type_a": "Service", "name_b": "CoreAuth v1", "type_b": "Service", "same_entity": False, "reason": "version mismatch trap"},
        {"name_a": "CoreAuth v1", "type_a": "Service", "name_b": "CoreAuth v2", "type_b": "Service", "same_entity": False, "reason": "version mismatch trap"},
        {"name_a": "Pulse API", "type_a": "Service", "name_b": "Pulse Billing", "type_b": "Service", "same_entity": False, "reason": "shared prefix distinct service"},
        {"name_a": "VaultEdge KMS", "type_a": "Product", "name_b": "VaultEdge Agent", "type_b": "Component", "same_entity": False, "reason": "different entity type"},
        {"name_a": "jwt-verify-lib", "type_a": "Component", "name_b": "jwt-sign-lib", "type_b": "Component", "same_entity": False, "reason": "similar lib name distinct code"},
        {"name_a": "Meridian Cloud Corp", "type_a": "Company", "name_b": "Meridian Payments EU", "type_b": "Company", "same_entity": False, "reason": "parent vs subsidiary"},
        {"name_a": "CVE-2026-1042", "type_a": "Vulnerability", "name_b": "CVE-2026-1187", "type_b": "Vulnerability", "same_entity": False, "reason": "distinct CVEs"},
        {"name_a": "INC-2026-019", "type_a": "Incident", "name_b": "INC-2026-034", "type_b": "Incident", "same_entity": False, "reason": "distinct incidents"},
        {"name_a": "v1.4.2", "type_a": "Version", "name_b": "v1.4.5", "type_b": "Version", "same_entity": False, "reason": "distinct patch versions"},
        {"name_a": "KeyCustody Service", "type_a": "Service", "name_b": "CoreAuth Service", "type_b": "Service", "same_entity": False, "reason": "different services"},
        {"name_a": "LedgerCore", "type_a": "Service", "name_b": "AlertEngine", "type_b": "Service", "same_entity": False, "reason": "unrelated services"},
        {"name_a": "AtlasPay", "type_a": "Product", "name_b": "SignalGrid", "type_b": "Product", "same_entity": False, "reason": "distinct products"},
        {"name_a": "PostgreSQL", "type_a": "Technology", "name_b": "Kafka", "type_b": "Technology", "same_entity": False, "reason": "distinct tech"},
    ]


def build_golden_eval() -> list[dict]:
    """60 stratified benchmark questions across 8 query classes."""
    return [
        # --- SINGLE_HOP (10) ---
        {"id": "q001", "category": "single_hop", "expected_route": "VECTOR", "hops": 1,
         "question": "What is the monthly availability target for AtlasPay authorization endpoints?",
         "expected_docs": ["doc_002"], "expected_terms": ["99.99%", "72-hour"], "answerable": True,
         "expected_entities": ["product:atlaspay"], "template": "entity_lookup"},
        {"id": "q002", "category": "single_hop", "expected_route": "GRAPH", "hops": 1,
         "question": "Which version fixed CVE-2026-1042?",
         "expected_docs": ["doc_018", "doc_013"], "expected_terms": ["v1.4.5", "jwt-verify-lib"], "answerable": True,
         "expected_entities": ["vuln:cve_2026_1042", "version:v1.4.5"], "template": "vuln_fix"},
        {"id": "q003", "category": "single_hop", "expected_route": "GRAPH", "hops": 1,
         "question": "Which subsidiary owns SignalGrid?",
         "expected_docs": ["doc_001", "doc_003"], "expected_terms": ["Helios Data Systems"], "answerable": True,
         "expected_entities": ["product:signalgrid", "company:helios_data_systems"], "template": "entity_owners"},
        {"id": "q004", "category": "single_hop", "expected_route": "GRAPH", "hops": 1,
         "question": "Which version fixed CVE-2026-1187?",
         "expected_docs": ["doc_019", "doc_015"], "expected_terms": ["v2.2.3", "tls-terminator"], "answerable": True,
         "expected_entities": ["vuln:cve_2026_1187", "version:v2.2.3"], "template": "vuln_fix"},
        {"id": "q005", "category": "single_hop", "expected_route": "GRAPH", "hops": 1,
         "question": "Which subsidiary owns VaultEdge KMS?",
         "expected_docs": ["doc_001", "doc_004"], "expected_terms": ["Stratos Security GmbH"], "answerable": True,
         "expected_entities": ["product:vaultedge_kms", "company:stratos_security_gmbh"], "template": "entity_owners"},
        {"id": "q006", "category": "single_hop", "expected_route": "GRAPH", "hops": 1,
         "question": "Which version fixed CVE-2025-8831?",
         "expected_docs": ["doc_020", "doc_016"], "expected_terms": ["v1.6.0", "audit-emitter"], "answerable": True,
         "expected_entities": ["vuln:cve_2025_8831", "version:v1.6.0"], "template": "vuln_fix"},
        {"id": "q007", "category": "single_hop", "expected_route": "VECTOR", "hops": 1,
         "question": "What are the access token expiration lifetimes issued by TokenBroker?",
         "expected_docs": ["doc_006"], "expected_terms": ["15 minutes", "5 minutes"], "answerable": True,
         "expected_entities": ["service:tokenbroker"], "template": "entity_lookup"},
        {"id": "q008", "category": "single_hop", "expected_route": "GRAPH", "hops": 1,
         "question": "Which company owns AtlasPay?",
         "expected_docs": ["doc_001", "doc_002"], "expected_terms": ["Meridian Payments EU"], "answerable": True,
         "expected_entities": ["product:atlaspay", "company:meridian_payments_eu"], "template": "entity_owners"},
        {"id": "q009", "category": "single_hop", "expected_route": "GRAPH", "hops": 1,
         "question": "What services depend on jwt-verify-lib?",
         "expected_docs": ["doc_006", "doc_009", "doc_013"], "expected_terms": ["TokenBroker", "IdentityGateway"], "answerable": True,
         "expected_entities": ["component:jwt_verify_lib", "service:tokenbroker", "service:identitygateway"], "template": "reverse_dependencies"},
        {"id": "q010", "category": "single_hop", "expected_route": "GRAPH", "hops": 1,
         "question": "Which version fixed INC-2026-019?",
         "expected_docs": ["doc_021"], "expected_terms": ["v1.7.3", "TokenBroker"], "answerable": True,
         "expected_entities": ["incident:inc_2026_019", "version:v1.7.3"], "template": "vuln_fix"},

        # --- VECTOR_SPECIFIC (8) ---
        {"id": "q011", "category": "vector_specific", "expected_route": "VECTOR", "hops": 0,
         "question": "What is the retry and exponential backoff policy when calling CoreAuth Service?",
         "expected_docs": ["doc_005"], "expected_terms": ["300ms", "1200ms", "50ms", "full jitter", "800ms"], "answerable": True,
         "expected_entities": ["service:coreauth_service"], "template": None},
        {"id": "q012", "category": "vector_specific", "expected_route": "VECTOR", "hops": 0,
         "question": "How long are raw trace spans retained in SignalGrid?",
         "expected_docs": ["doc_003"], "expected_terms": ["14 days", "90-day", "13 months"], "answerable": True,
         "expected_entities": ["product:signalgrid"], "template": None},
        {"id": "q013", "category": "vector_specific", "expected_route": "VECTOR", "hops": 0,
         "question": "What is the key rotation policy for customer-managed master keys in VaultEdge?",
         "expected_docs": ["doc_004"], "expected_terms": ["365 days", "90-day", "60 seconds"], "answerable": True,
         "expected_entities": ["product:vaultedge_kms"], "template": None},
        {"id": "q014", "category": "vector_specific", "expected_route": "VECTOR", "hops": 0,
         "question": "When does SettlementRouter open its circuit breaker?",
         "expected_docs": ["doc_008"], "expected_terms": ["15%", "200 consecutive", "45 seconds"], "answerable": True,
         "expected_entities": ["service:settlementrouter"], "template": None},
        {"id": "q015", "category": "vector_specific", "expected_route": "VECTOR", "hops": 0,
         "question": "What is the acknowledgment SLA for a Sev-1 incident?",
         "expected_docs": ["doc_027"], "expected_terms": ["5 minutes", "15 minutes", "5 business days"], "answerable": True,
         "expected_entities": [], "template": None},
        {"id": "q016", "category": "vector_specific", "expected_route": "VECTOR", "hops": 0,
         "question": "How many custodians are required to unseal a production HSM partition?",
         "expected_docs": ["doc_010"], "expected_terms": ["3 of 5", "air-gapped"], "answerable": True,
         "expected_entities": ["service:keycustody_service"], "template": None},
        {"id": "q017", "category": "vector_specific", "expected_route": "VECTOR", "hops": 0,
         "question": "How does audit-emitter ensure tamper evidence across log batches?",
         "expected_docs": ["doc_016"], "expected_terms": ["SHA-256", "write-once"], "answerable": True,
         "expected_entities": ["component:audit_emitter"], "template": None},
        {"id": "q018", "category": "vector_specific", "expected_route": "VECTOR", "hops": 0,
         "question": "What is the merchant dispute SLA for Pulse Billing invoices?",
         "expected_docs": ["doc_012"], "expected_terms": ["30 calendar days", "2 business days"], "answerable": True,
         "expected_entities": ["service:pulse_billing"], "template": None},

        # --- TWO_HOP (10) ---
        {"id": "q019", "category": "two_hop", "expected_route": "GRAPH", "hops": 2,
         "question": "Which services are transitively exposed because CoreAuth Service depends on TokenBroker?",
         "expected_docs": ["doc_005", "doc_006", "doc_013", "doc_018"], "expected_terms": ["jwt-verify-lib", "CVE-2026-1042", "KeyCustody Service"], "answerable": True,
         "expected_entities": ["service:coreauth_service", "service:tokenbroker", "component:jwt_verify_lib"], "template": "dependencies_transitive"},
        {"id": "q020", "category": "two_hop", "expected_route": "GRAPH", "hops": 2,
         "question": "Which products depend on a service operated by Stratos Security GmbH?",
         "expected_docs": ["doc_001", "doc_002", "doc_004", "doc_010"], "expected_terms": ["AtlasPay", "VaultEdge KMS", "KeyCustody Service"], "answerable": True,
         "expected_entities": ["company:stratos_security_gmbh", "service:keycustody_service", "product:atlaspay"], "template": "company_blast_radius"},
        {"id": "q021", "category": "two_hop", "expected_route": "GRAPH", "hops": 2,
         "question": "Which vulnerabilities affect components used by TokenBroker?",
         "expected_docs": ["doc_006", "doc_013", "doc_018"], "expected_terms": ["CVE-2026-1042", "jwt-verify-lib"], "answerable": True,
         "expected_entities": ["service:tokenbroker", "component:jwt_verify_lib", "vuln:cve_2026_1042"], "template": "entity_vulnerabilities"},
        {"id": "q022", "category": "two_hop", "expected_route": "GRAPH", "hops": 2,
         "question": "Which parent company owns the services implicated in INC-2026-019?",
         "expected_docs": ["doc_001", "doc_006", "doc_021"], "expected_terms": ["Meridian Cloud Corp", "TokenBroker", "CoreAuth Service"], "answerable": True,
         "expected_entities": ["incident:inc_2026_019", "service:tokenbroker", "company:meridian_cloud_corp"], "template": "impact_owners"},
        {"id": "q023", "category": "two_hop", "expected_route": "GRAPH", "hops": 2,
         "question": "Which AtlasPay services depend on TokenBroker?",
         "expected_docs": ["doc_002", "doc_007", "doc_008"], "expected_terms": ["LedgerCore", "SettlementRouter"], "answerable": True,
         "expected_entities": ["service:tokenbroker", "service:ledgercore", "service:settlementrouter"], "template": "reverse_dependencies"},
        {"id": "q024", "category": "two_hop", "expected_route": "GRAPH", "hops": 2,
         "question": "Which products are affected by tls-terminator vulnerability CVE-2026-1187?",
         "expected_docs": ["doc_002", "doc_003", "doc_004", "doc_015", "doc_019"], "expected_terms": ["VaultEdge KMS", "AtlasPay", "SignalGrid", "CoreAuth Service"], "answerable": True,
         "expected_entities": ["vuln:cve_2026_1187", "component:tls_terminator", "product:vaultedge_kms"], "template": "vuln_blast_radius"},
        {"id": "q025", "category": "two_hop", "expected_route": "GRAPH", "hops": 2,
         "question": "Which services in SignalGrid use or depend on IdentityGateway?",
         "expected_docs": ["doc_003", "doc_009", "doc_011"], "expected_terms": ["StreamIngest", "SignalGrid"], "answerable": True,
         "expected_entities": ["service:identitygateway", "service:streamingest", "product:signalgrid"], "template": "reverse_dependencies"},
        {"id": "q026", "category": "two_hop", "expected_route": "GRAPH", "hops": 2,
         "question": "Which compliance standards are implemented by services depending on audit-emitter?",
         "expected_docs": ["doc_016", "doc_024", "doc_025"], "expected_terms": ["PCI-DSS 4.0", "SOC 2 Type II", "FIPS 140-3"], "answerable": True,
         "expected_entities": ["component:audit_emitter", "standard:pci_dss_4_0", "standard:soc_2_type_ii"], "template": "standards_impact"},
        {"id": "q027", "category": "two_hop", "expected_route": "GRAPH", "hops": 2,
         "question": "What components does CoreAuth Service transitively rely on through TokenBroker?",
         "expected_docs": ["doc_005", "doc_006", "doc_013", "doc_014"], "expected_terms": ["jwt-verify-lib", "jwt-sign-lib"], "answerable": True,
         "expected_entities": ["service:coreauth_service", "service:tokenbroker", "component:jwt_verify_lib"], "template": "dependencies_transitive"},
        {"id": "q028", "category": "two_hop", "expected_route": "GRAPH", "hops": 2,
         "question": "Which subsidiary owns the component affected by CVE-2026-1187?",
         "expected_docs": ["doc_001", "doc_015", "doc_019"], "expected_terms": ["Stratos Security GmbH", "tls-terminator"], "answerable": True,
         "expected_entities": ["vuln:cve_2026_1187", "component:tls_terminator", "company:stratos_security_gmbh"], "template": "impact_owners"},

        # --- THREE_HOP (8) ---
        {"id": "q029", "category": "three_hop", "expected_route": "GRAPH", "hops": 3,
         "question": "Trace how CVE-2026-1042 propagates from jwt-verify-lib to AtlasPay services.",
         "expected_docs": ["doc_002", "doc_005", "doc_006", "doc_007", "doc_013", "doc_018"], "expected_terms": ["jwt-verify-lib", "TokenBroker", "CoreAuth Service", "LedgerCore", "AtlasPay"], "answerable": True,
         "expected_entities": ["vuln:cve_2026_1042", "component:jwt_verify_lib", "service:tokenbroker", "product:atlaspay"], "template": "vuln_blast_radius"},
        {"id": "q030", "category": "three_hop", "expected_route": "GRAPH", "hops": 3,
         "question": "Which products are transitively exposed to CVE-2026-1042 through TokenBroker and CoreAuth Service?",
         "expected_docs": ["doc_002", "doc_003", "doc_004", "doc_005", "doc_006", "doc_018"], "expected_terms": ["AtlasPay", "SignalGrid", "VaultEdge KMS", "CoreAuth Service", "TokenBroker"], "answerable": True,
         "expected_entities": ["vuln:cve_2026_1042", "service:tokenbroker", "product:atlaspay", "product:signalgrid"], "template": "vuln_blast_radius"},
        {"id": "q031", "category": "three_hop", "expected_route": "GRAPH", "hops": 3,
         "question": "Which subsidiaries own products transitively depending on jwt-verify-lib?",
         "expected_docs": ["doc_001", "doc_002", "doc_003", "doc_006", "doc_009", "doc_013"], "expected_terms": ["Meridian Payments EU", "Helios Data Systems", "Stratos Security GmbH"], "answerable": True,
         "expected_entities": ["component:jwt_verify_lib", "service:tokenbroker", "company:meridian_payments_eu"], "template": "impact_owners"},
        {"id": "q032", "category": "three_hop", "expected_route": "GRAPH", "hops": 3,
         "question": "Which customer-facing products experience downstream impact from INC-2026-019?",
         "expected_docs": ["doc_002", "doc_003", "doc_004", "doc_005", "doc_021"], "expected_terms": ["AtlasPay", "LedgerCore", "SettlementRouter", "CoreAuth Service"], "answerable": True,
         "expected_entities": ["incident:inc_2026_019", "service:tokenbroker", "product:atlaspay"], "template": "vuln_blast_radius"},
        {"id": "q033", "category": "three_hop", "expected_route": "GRAPH", "hops": 3,
         "question": "How is Meridian Payments EU connected to CVE-2026-1187?",
         "expected_docs": ["doc_001", "doc_002", "doc_005", "doc_015", "doc_019"], "expected_terms": ["Meridian Payments EU", "AtlasPay", "CoreAuth Service", "tls-terminator"], "answerable": True,
         "expected_entities": ["company:meridian_payments_eu", "vuln:cve_2026_1187", "component:tls_terminator"], "template": "shortest_path"},
        {"id": "q034", "category": "three_hop", "expected_route": "GRAPH", "hops": 3,
         "question": "Which standards are impacted if tls-terminator suffers an outage like INC-2026-034?",
         "expected_docs": ["doc_010", "doc_015", "doc_022", "doc_024", "doc_025"], "expected_terms": ["FIPS 140-3", "PCI-DSS 4.0", "SOC 2 Type II", "ISO 27001"], "answerable": True,
         "expected_entities": ["component:tls_terminator", "incident:inc_2026_034", "standard:fips_140_3"], "template": "standards_impact"},
        {"id": "q035", "category": "three_hop", "expected_route": "GRAPH", "hops": 3,
         "question": "Trace the dependency path from SignalGrid to jwt-verify-lib.",
         "expected_docs": ["doc_003", "doc_009", "doc_006", "doc_013"], "expected_terms": ["SignalGrid", "IdentityGateway", "TokenBroker", "jwt-verify-lib"], "answerable": True,
         "expected_entities": ["product:signalgrid", "service:identitygateway", "component:jwt_verify_lib"], "template": "shortest_path"},
        {"id": "q036", "category": "three_hop", "expected_route": "GRAPH", "hops": 3,
         "question": "Which incidents affected services owned by Meridian Cloud Corp or its subsidiaries that depend on KeyCustody Service?",
         "expected_docs": ["doc_001", "doc_006", "doc_010", "doc_021", "doc_022"], "expected_terms": ["INC-2026-019", "INC-2026-034", "TokenBroker", "KeyCustody Service"], "answerable": True,
         "expected_entities": ["service:keycustody_service", "incident:inc_2026_019", "incident:inc_2026_034"], "template": "vuln_blast_radius"},

        # --- AGGREGATION (6) ---
        {"id": "q037", "category": "aggregation", "expected_route": "GRAPH", "hops": 2,
         "question": "Which services and components directly depend on tls-terminator?",
         "expected_docs": ["doc_004", "doc_005", "doc_009", "doc_010", "doc_015", "doc_017"], "expected_terms": ["CoreAuth Service", "VaultEdge KMS", "IdentityGateway", "KeyCustody Service", "VaultEdge Agent"], "answerable": True,
         "expected_entities": ["component:tls_terminator"], "template": "reverse_dependencies"},
        {"id": "q038", "category": "aggregation", "expected_route": "GRAPH", "hops": 1,
         "question": "List all services that use PostgreSQL.",
         "expected_docs": ["doc_005", "doc_007", "doc_010", "doc_012", "doc_026"], "expected_terms": ["CoreAuth Service", "LedgerCore", "KeyCustody Service", "Pulse Billing"], "answerable": True,
         "expected_entities": ["tech:postgresql"], "template": "reverse_dependencies"},
        {"id": "q039", "category": "aggregation", "expected_route": "GRAPH", "hops": 1,
         "question": "List all entities that implement PCI-DSS 4.0.",
         "expected_docs": ["doc_002", "doc_007", "doc_008", "doc_010", "doc_012", "doc_016", "doc_024"], "expected_terms": ["AtlasPay", "LedgerCore", "SettlementRouter", "Pulse Billing", "KeyCustody Service", "audit-emitter"], "answerable": True,
         "expected_entities": ["standard:pci_dss_4_0"], "template": "standard_implementers"},
        {"id": "q040", "category": "aggregation", "expected_route": "GRAPH", "hops": 1,
         "question": "Which services use audit-emitter?",
         "expected_docs": ["doc_005", "doc_007", "doc_008", "doc_010", "doc_016"], "expected_terms": ["CoreAuth Service", "LedgerCore", "SettlementRouter", "KeyCustody Service"], "answerable": True,
         "expected_entities": ["component:audit_emitter"], "template": "reverse_dependencies"},
        {"id": "q041", "category": "aggregation", "expected_route": "GRAPH", "hops": 1,
         "question": "Which entities are owned by Stratos Security GmbH?",
         "expected_docs": ["doc_001", "doc_004", "doc_010", "doc_015", "doc_017"], "expected_terms": ["VaultEdge KMS", "KeyCustody Service", "tls-terminator", "VaultEdge Agent"], "answerable": True,
         "expected_entities": ["company:stratos_security_gmbh"], "template": "company_portfolio"},
        {"id": "q042", "category": "aggregation", "expected_route": "GRAPH", "hops": 1,
         "question": "List all products and services owned by Helios Data Systems.",
         "expected_docs": ["doc_001", "doc_003", "doc_009", "doc_011", "doc_012"], "expected_terms": ["SignalGrid", "StreamIngest", "Pulse API", "IdentityGateway", "AlertEngine"], "answerable": True,
         "expected_entities": ["company:helios_data_systems"], "template": "company_portfolio"},

        # --- COMPARISON (5) ---
        {"id": "q043", "category": "comparison", "expected_route": "HYBRID", "hops": 2,
         "question": "How do Pulse API and Pulse Billing differ in ownership, product membership, and dependencies?",
         "expected_docs": ["doc_002", "doc_003", "doc_011", "doc_012"], "expected_terms": ["SignalGrid", "AtlasPay", "Helios Data Systems", "Meridian Payments EU"], "answerable": True,
         "expected_entities": ["service:pulse_api", "service:pulse_billing"], "template": "entity_comparison"},
        {"id": "q044", "category": "comparison", "expected_route": "HYBRID", "hops": 2,
         "question": "Compare jwt-verify-lib and jwt-sign-lib including their vulnerability exposure to CVE-2026-1042.",
         "expected_docs": ["doc_013", "doc_014", "doc_018"], "expected_terms": ["jwt-verify-lib", "jwt-sign-lib", "CVE-2026-1042", "unaffected"], "answerable": True,
         "expected_entities": ["component:jwt_verify_lib", "component:jwt_sign_lib"], "template": "entity_comparison"},
        {"id": "q045", "category": "comparison", "expected_route": "HYBRID", "hops": 2,
         "question": "How does CoreAuth v1 differ from CoreAuth Service v2?",
         "expected_docs": ["doc_005", "doc_028"], "expected_terms": ["v1.9.4", "v2.4.1", "OAuth 2.1", "deprecated"], "answerable": True,
         "expected_entities": ["service:coreauth_service", "service:coreauth_v1"], "template": "entity_comparison"},
        {"id": "q046", "category": "comparison", "expected_route": "HYBRID", "hops": 2,
         "question": "Compare AtlasPay and SignalGrid compliance standards and subsidiary owners.",
         "expected_docs": ["doc_001", "doc_002", "doc_003", "doc_024", "doc_025"], "expected_terms": ["Meridian Payments EU", "Helios Data Systems", "PCI-DSS 4.0", "ISO 27001"], "answerable": True,
         "expected_entities": ["product:atlaspay", "product:signalgrid"], "template": "entity_comparison"},
        {"id": "q047", "category": "comparison", "expected_route": "HYBRID", "hops": 2,
         "question": "Compare VaultEdge KMS and VaultEdge Agent in terms of entity role, caching, and dependencies.",
         "expected_docs": ["doc_004", "doc_017"], "expected_terms": ["product", "sidecar", "mlock", "KeyCustody Service"], "answerable": True,
         "expected_entities": ["product:vaultedge_kms", "component:vaultedge_agent"], "template": "entity_comparison"},

        # --- HYBRID (7) ---
        {"id": "q048", "category": "hybrid", "expected_route": "HYBRID", "hops": 2,
         "question": "Which products depend on TokenBroker, and what documentation explains the INC-2026-019 root cause and fix?",
         "expected_docs": ["doc_002", "doc_006", "doc_021"], "expected_terms": ["AtlasPay", "revocation key", "v1.7.3", "47 minutes"], "answerable": True,
         "expected_entities": ["service:tokenbroker", "incident:inc_2026_019"], "template": "vuln_blast_radius"},
        {"id": "q049", "category": "hybrid", "expected_route": "HYBRID", "hops": 2,
         "question": "Which services depend on tls-terminator, and what immediate mitigation applies to CVE-2026-1187?",
         "expected_docs": ["doc_005", "doc_009", "doc_010", "doc_015", "doc_019"], "expected_terms": ["CoreAuth Service", "session ticket", "v2.2.3"], "answerable": True,
         "expected_entities": ["component:tls_terminator", "vuln:cve_2026_1187"], "template": "vuln_blast_radius"},
        {"id": "q050", "category": "hybrid", "expected_route": "HYBRID", "hops": 2,
         "question": "Which SignalGrid services suffered INC-2025-112 and what backpressure policy protects StreamIngest?",
         "expected_docs": ["doc_011", "doc_023"], "expected_terms": ["StreamIngest", "AlertEngine", "500,000", "adaptive sampling"], "answerable": True,
         "expected_entities": ["incident:inc_2025_112", "service:streamingest"], "template": "reverse_dependencies"},
        {"id": "q051", "category": "hybrid", "expected_route": "HYBRID", "hops": 2,
         "question": "Which entities implement PCI-DSS 4.0 and what is the audit trail retention requirement?",
         "expected_docs": ["doc_024", "doc_002", "doc_007"], "expected_terms": ["AtlasPay", "LedgerCore", "12 months", "3 months"], "answerable": True,
         "expected_entities": ["standard:pci_dss_4_0"], "template": "standard_implementers"},
        {"id": "q052", "category": "hybrid", "expected_route": "HYBRID", "hops": 2,
         "question": "Which products are operated by Stratos Security GmbH and what key rotation policy applies?",
         "expected_docs": ["doc_001", "doc_004"], "expected_terms": ["VaultEdge KMS", "365 days", "90-day"], "answerable": True,
         "expected_entities": ["company:stratos_security_gmbh", "product:vaultedge_kms"], "template": "company_portfolio"},
        {"id": "q053", "category": "hybrid", "expected_route": "HYBRID", "hops": 2,
         "question": "Which services use Redis and why is Redis restricted from financial records?",
         "expected_docs": ["doc_006", "doc_012", "doc_026"], "expected_terms": ["TokenBroker", "AlertEngine", "system of record"], "answerable": True,
         "expected_entities": ["tech:redis"], "template": "reverse_dependencies"},
        {"id": "q054", "category": "hybrid", "expected_route": "HYBRID", "hops": 2,
         "question": "Which services depend on KeyCustody Service and how does its HSM unseal quorum work?",
         "expected_docs": ["doc_002", "doc_006", "doc_010", "doc_017"], "expected_terms": ["AtlasPay", "TokenBroker", "3 of 5"], "answerable": True,
         "expected_entities": ["service:keycustody_service"], "template": "reverse_dependencies"},

        # --- UNANSWERABLE / REFUSE (6) ---
        {"id": "q055", "category": "unanswerable", "expected_route": "REFUSE", "hops": 0,
         "question": "What was Meridian Cloud Corp's Q4 2025 net revenue and EBITDA margin?",
         "expected_docs": [], "expected_terms": [], "answerable": False,
         "expected_entities": [], "template": None},
        {"id": "q056", "category": "unanswerable", "expected_route": "REFUSE", "hops": 0,
         "question": "Which Kubernetes cluster in Tokyo hosts the QuantumPay billing service?",
         "expected_docs": [], "expected_terms": [], "answerable": False,
         "expected_entities": [], "template": None},
        {"id": "q057", "category": "unanswerable", "expected_route": "REFUSE", "hops": 0,
         "question": "What is the personal email address and salary of Meridian Cloud Corp's CEO?",
         "expected_docs": [], "expected_terms": [], "answerable": False,
         "expected_entities": [], "template": None},
        {"id": "q058", "category": "unanswerable", "expected_route": "REFUSE", "hops": 0,
         "question": "Does CVE-2029-9999 affect HyperMesh Gateway?",
         "expected_docs": [], "expected_terms": [], "answerable": False,
         "expected_entities": [], "template": None},
        {"id": "q059", "category": "unanswerable", "expected_route": "REFUSE", "hops": 0,
         "question": "Explain the recipe for sourdough bread hydration ratios.",
         "expected_docs": [], "expected_terms": [], "answerable": False,
         "expected_entities": [], "template": None},
        {"id": "q060", "category": "unanswerable", "expected_route": "REFUSE", "hops": 0,
         "question": "Which AWS Lambda region handles the internal payroll spreadsheet sync?",
         "expected_docs": [], "expected_terms": [], "answerable": False,
         "expected_entities": [], "template": None},
    ]


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    GOLD_DIR.mkdir(parents=True, exist_ok=True)

    docs = build_documents()
    for filename, content in docs:
        (RAW_DIR / filename).write_text(content, encoding="utf-8")

    er_pairs = build_er_pairs()
    with (EVAL_DIR / "entity_resolution_pairs.jsonl").open("w", encoding="utf-8") as f:
        for pair in er_pairs:
            f.write(json.dumps(pair) + "\n")

    golden = build_golden_eval()
    with (GOLD_DIR / "golden.jsonl").open("w", encoding="utf-8") as f:
        for item in golden:
            f.write(json.dumps(item) + "\n")

    print(f"Wrote {len(docs)} corpus documents to {RAW_DIR}")
    print(f"Wrote {len(er_pairs)} ER pairs to {EVAL_DIR / 'entity_resolution_pairs.jsonl'}")
    print(f"Wrote {len(golden)} golden eval questions to {GOLD_DIR / 'golden.jsonl'}")


if __name__ == "__main__":
    main()
