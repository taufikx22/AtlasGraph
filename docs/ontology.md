# AtlasGraph Ontology Specification (v1.0)

> **Milestone 0 Deliverable** — Bounded schema defined *before* extraction or implementation.

AtlasGraph uses a deliberately constrained ontology of **10 entity types** (5 core + 5 supporting) and **10 relationship types**. Unconstrained extraction produces fragmented, unqueryable graphs; bounding the schema enables:

1. **Deterministic entity resolution** with type-scoped matching rules.
2. **Parameterized Cypher query templates** (no unrestricted LLM-generated Cypher).
3. **Human-auditable provenance** connecting every graph edge back to a `chunk_id`.

## Entity Types

### Core Entities (5)

| Type | Description | Canonical ID Prefix | Examples |
|---|---|---|---|
| `Company` | Parent corporation, subsidiary, or vendor | `company:` | `Meridian Cloud Corp`, `Stratos Security GmbH` |
| `Product` | Customer-facing platform or product | `product:` | `AtlasPay`, `SignalGrid`, `VaultEdge` |
| `Service` | Deployed runtime microservice | `service:` | `CoreAuth Service`, `TokenBroker`, `LedgerCore` |
| `Component` | Reusable library, middleware, or sidecar | `component:` | `jwt-verify-lib`, `tls-terminator`, `audit-emitter` |
| `Vulnerability` | Security advisory / CVE identifier | `vuln:` | `CVE-2026-1042`, `CVE-2026-1187` |

### Supporting Entities (5)

| Type | Description | Canonical ID Prefix | Examples |
|---|---|---|---|
| `Technology` | Infrastructure, DB, protocol, or runtime | `tech:` | `PostgreSQL`, `Kafka`, `mTLS`, `OpenTelemetry` |
| `Version` | Specific release version | `version:` | `v2.4.1`, `v3.1.0` |
| `Incident` | Production outage or security event | `incident:` | `INC-2026-019`, `INC-2026-034` |
| `Standard` | Compliance or technical specification | `standard:` | `PCI-DSS 4.0`, `SOC 2 Type II`, `ISO 27001` |
| `Document` | Authoritative source document (provenance) | `doc:` | `doc_001`, `doc_014` |

## Relationship Types (10)

| Relationship | Direction | Semantics |
|---|---|---|
| `OWNS` | `Company → Company \| Product \| Service \| Component` | Corporate ownership or operational responsibility |
| `DEPENDS_ON` | `Product \| Service \| Component → Service \| Component \| Technology` | Runtime dependency (failure propagation edge) |
| `USES` | `Product \| Service \| Component → Component \| Technology` | Tooling/library/non-critical usage |
| `PART_OF` | `Service \| Component \| Company → Product \| Service \| Company` | Structural containment or subsidiary relationship |
| `AFFECTED_BY` | `Product \| Service \| Component \| Version → Vulnerability \| Incident` | Impact edge for CVE/incident blast radius |
| `FIXED_IN` | `Vulnerability \| Incident → Version` | Remediation release version |
| `IMPLEMENTS` | `Product \| Service \| Component → Standard` | Compliance / specification conformance |
| `COMPATIBLE_WITH` | `Product \| Service \| Component \| Version → Product \| Service \| Technology \| Version` | Declared compatibility |
| `RELEASED_AS` | `Product \| Service \| Component → Version` | Current/historical version release |
| `MENTIONED_IN` | `Entity → Document` | Source provenance anchor |

## Entity Diagram

```mermaid
flowchart LR
    Company["Company"] -->|OWNS| Product["Product"]
    Company -->|OWNS| Service["Service"]
    Company -->|PART_OF| Company
    Service -->|PART_OF| Product
    Component["Component"] -->|PART_OF| Service
    Product -->|DEPENDS_ON| Service
    Service -->|DEPENDS_ON| Service
    Service -->|DEPENDS_ON| Component
    Service -->|USES| Technology["Technology"]
    Product -->|IMPLEMENTS| Standard["Standard"]
    Service -->|IMPLEMENTS| Standard
    Component -->|AFFECTED_BY| Vulnerability["Vulnerability"]
    Service -->|AFFECTED_BY| Incident["Incident"]
    Vulnerability -->|FIXED_IN| Version["Version"]
    Service -->|RELEASED_AS| Version
    Component -->|RELEASED_AS| Version
```

## Corpus Rationale (Why a Graph Is Necessary)

The benchmark corpus (**Meridian Cloud Ecosystem**, clearly labeled synthetic enterprise technical corpus) consists of **30 interconnected engineering documents**:

- Corporate & subsidiary ownership profiles
- Product architecture specifications
- Service runbooks & dependency manifests
- Shared library/component specifications
- Security advisories (CVEs) & patch notes
- Post-incident reports (postmortems)
- Compliance & standards mappings
- Operational policies & SLAs (narrative prose where vector RAG excels)
- Restricted security advisories (document-level ACL test cases)

Questions like *"Which customer-facing products depend (directly or transitively) on components affected by CVE-2026-1042?"* or *"Which subsidiaries own services implicated in incidents affecting AtlasPay?"* require traversing 2–3 hops across separate documents where the question text never names the intermediate service or component.
