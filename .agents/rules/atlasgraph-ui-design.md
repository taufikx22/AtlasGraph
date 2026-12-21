---
trigger: model_decision
description: AtlasGraph UI design system, layout blueprint, visual tokens, SVG logo, and component specifications for the Hybrid Knowledge Graph + Vector RAG Workbench. Use whenever building, refactoring, or styling the AtlasGraph frontend, HTML templates, CSS, or SVG graph explorer.
---

# AtlasGraph UI Design System & Implementation Spec

This rule defines the authoritative UI architecture, visual language, and component contracts for the **AtlasGraph** diagnostic workbench (`app/main.py` or frontend templates/static assets).

Reference assets in this repository:
- Brand mark SVG: @docs/design/atlasgraph-logo.svg
- Favicon SVG: @docs/design/favicon.svg
- CSS tokens & layout skeleton: @docs/design/ui-tokens.css

---

## 1. Visual Direction & Design Principles

Adopt an **Editorial Light Bento + Left Control Sidebar** design system inspired by Vercel and Stripe Dashboard:

1. **Full-bleed workbench, zero wasted gutters:** Never wrap the main application in a narrow centered `max-width` box. Use a full-viewport workspace with a fixed `244px` left control rail and a fluid main stage.
2. **Hairline discipline over heavy shadows:** Use `1px solid #E2E8F0` borders on pure white (`#FFFFFF`) cards resting on a soft slate canvas (`#F8FAFC`). Avoid heavy drop shadows, glossy gradients, or generic Bootstrap/chat-wrapper styling.
3. **Graph-first visual hierarchy:** The **Graph Path Explorer** is the visual hero proving why GraphRAG outperforms Vector-only RAG on multi-hop queries. Give it the widest center column (`1.75fr`) with a subtle dot-grid canvas (`#FCFDFE` with `20px` `#CBD5E1` dots).
4. **Evidence & engineering transparency upfront:** Expose shared `chunk_id` provenance, parameterized Cypher templates (proving no unrestricted LLM-generated Cypher), ACL pre-filter status, and per-stage latency waterfall bars directly in the primary viewport.
5. **No dead blank initial state:** On initial page load, either auto-run or pre-populate a default 3-hop demonstration query (`Which products are transitively exposed to CVE-2026-1042 through TokenBroker and CoreAuth Service?`) or show rich empty-state guidance explaining what each panel proves.

---

## 2. Color Palette & Typography Tokens

### Surfaces & Borders
| Token | Hex | Usage |
|---|---|---|
| `--bg-canvas` | `#F8FAFC` | Main workspace background |
| `--bg-surface` | `#FFFFFF` | Header, cards, inputs, graph node cards |
| `--bg-sidebar` | `#FBFBFD` | Left control rail background |
| `--bg-subtle` | `#F1F5F9` | Pill backgrounds, hover fills, secondary badges |
| `--border-subtle` | `#E2E8F0` | Primary 1px card and divider borders |
| `--border-active` | `#6366F1` | Selected retrieval mode and focused inputs |

### Text & Primary Actions
| Token | Hex | Usage |
|---|---|---|
| `--text-primary` | `#0F172A` | Headings, answers, entity titles |
| `--text-secondary` | `#475569` | Panel headers, inactive nav tabs, metadata |
| `--text-muted` | `#64748B` | Subtitles, chunk snippets, timestamps |
| `--btn-primary-bg` | `#0F172A` | Primary `Run Query` CTA button (white text) |
| `--brand-indigo` | `#4F46E5` | Active tab underline, citation pills, active mode |

### Entity Type & Status Semantic Colors
| Concept | Text / Accent | Soft Background |
|---|---|---|
| Verified / Passed / Live Corpus | `#059669` | `#ECFDF5` |
| `Product` node | `#4F46E5` | `#EEF2FF` |
| `Service` node | `#2563EB` | `#EFF6FF` |
| `Component` node | `#0D9488` | `#F0FDFA` |
| `Vulnerability` / `Incident` / `REFUSE` | `#DC2626` | `#FEF2F2` |
| `ACL` / Warning / Vector Missed Hop | `#D97706` | `#FFFBEB` |

### Typography
- **UI Sans:** `Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`
- **Technical Monospace:** `"JetBrains Mono", "Fira Code", ui-monospace, monospace` — mandatory for `chunk_id` badges, entity IDs, Cypher templates, latency numbers (`1.58ms`), and RRF/relevance scores.
- **Panel Titles:** `11.5px`, `font-weight: 700`, `uppercase`, `letter-spacing: 0.05em`, `#475569`.

---

## 3. Application Shell & Layout Blueprint

### A. Top Header (`56px` height)
- **Left:** Inline SVG logo (`28x28` from `@docs/design/atlasgraph-logo.svg`) + **AtlasGraph** title + subtle subtitle `Hybrid Knowledge Graph + Vector RAG Workbench`.
- **Right:** Green live corpus badge (`● 30 docs · 109 chunks · 63 entities · 268 rels`), `OpenAPI` link (`/docs`), and `Metrics` link (`/metrics`).

### B. Navigation Tab Strip (`44px` height)
- Three tabs aligned left with a `2px` bottom indigo active indicator:
  1. `Query Explorer` (default)
  2. `Side-by-Side Compare` (Vector-only vs. Hybrid GraphRAG diff)
  3. `Benchmark Results` (Recall@8, Evidence Coverage, Latency & Deliberate Failure Exercises)

### C. Left Control Sidebar (`244px` fixed width)
Move all query configuration and presets out of the main search box into three clean vertical groups:
1. **RETRIEVAL MODE:** Full-width stacked selector buttons (`Auto Router`, `Vector Only`, `Graph Only`, `Hybrid RRF`, `Hybrid + Rerank`). Active item uses `#EEF2FF` fill, `#6366F1` border, and trailing checkmark.
2. **EXECUTION CONTROLS:** Compact labeled select dropdowns for `Role ACL` (`engineer`, `security_admin`, etc.), `Top-K` (`8`), and `LLM` (`Deterministic`, `Anthropic`, `OpenAI`).
3. **QUERY PRESETS:** Compact scannable rows pairing a small semantic badge (`3-HOP`, `PATH`, `POLICY`, `COMPARE`, `ACL`, `REFUSE`) with a short 2-word title (e.g., `CVE Transit`, `Entity Paths`, `Retry Policy`, `Deps Compare`, `Access Control`, `Out of Scope`). Clicking populates and runs the full question.

### D. Single-Row Search Bar
- Sits cleanly above the 3-column bento grid inside the main area.
- Contains **only** the query text input and the high-contrast `#0F172A` `Run Query` button. Never re-stack mode pills or preset chips below the search input.

### E. 3-Column Bento Workspace (`Query Explorer`)
Grid columns: `minmax(290px, 1.05fr) minmax(420px, 1.75fr) minmax(270px, 0.95fr)` with `14px` gap.

1. **Left Column (Stacked 2 Cards):**
   - **GROUNDED ANSWER:** Header with green `Grounded Synthesis` / `Citations Verified` pill + copy button. Structured summary + concise bullet points with clickable inline monospace citation chips (e.g. `[chunk_003]`). Clicking or hovering a citation highlights the matching card in **Source Evidence Chunks** and the provenance edge in **Graph Path Explorer**.
   - **SOURCE EVIDENCE CHUNKS:** Header with chunk count pill (`3 chunks`) + sort selector. Compact stacked cards showing `document_id`, shared monospace `chunk_id`, emerald relevance/RRF score, and 2-line excerpt.

2. **Center Hero Column (Full-Height Card):**
   - **GRAPH PATH EXPLORER:** Header with `N nodes · M edges` count pill. Floating top-right toolbar (`-`, `100%`, `+`, `Fit`, `Reset`).
   - **Node Rendering:** Render graph entities as crisp white rounded cards (`1px solid #CBD5E1`, subtle icon, bold canonical name, colored entity-type pill like `Product` / `Service` / `Vulnerability`, and monospace canonical ID below) rather than plain tiny circles with overlapping labels.
   - **Edge Rendering:** Smooth orthogonal or gently curved directional SVG arrows with clean monospace pill labels (`DEPENDS_ON`, `AFFECTED_BY`, `OWNS`) centered on the edge.

3. **Right Inspector Column (`RETRIEVAL TRACE`):**
   Stacked compact diagnostic sub-cards inside the right column:
   - **Router Decision:** Route badge (`GRAPH`, `VECTOR`, `HYBRID`, `REFUSE`) + confidence score (`0.93`) + classifier label.
   - **Parameterized Cypher Template:** Monospace read-only code block showing the approved template name and bound parameters (reinforcing that unrestricted LLM Cypher is never executed).
   - **Latency Waterfall:** Total latency header (`1.58ms`) + aligned horizontal timing bars for `Router Decision`, `Graph Traversal`, `Vector Sub-query`, `RRF / Rerank`, and `Synthesis & Grounding`.
   - **Security & Audit:** `ACL Filter Status` badge (`Passed` / `Filtered` for active role), `Citation Validator` badge (`100% Verified` or `Refused`), and token/cost summary.

---

## 4. Secondary Views Consistency Rules

- **Side-by-Side Compare Tab:** Keep the exact same header, left sidebar, and single-row search bar. Replace the 3-column bento with a 2-column comparison layout (`Hybrid GraphRAG (Auto)` vs. `Vector-Only Baseline`) showing delta badges (e.g., `3-hop path found` vs. `Missed intermediate hop`) above shared provenance evidence and graph diff.
- **Benchmark Results Tab:** Render clean tabular comparisons using the same `#FFFFFF` 1px-bordered cards, monospace tabular numerals (`font-variant-numeric: tabular-nums`), bold winning cells in emerald/indigo, and summary KPI tiles at the top.

---

## 5. Engineering Guardrails

- **Preserve API contracts:** Do not alter existing FastAPI routes (`/query`, `/graph`, `/health`, `/ready`, `/metrics`) or Pydantic response schemas when updating the UI.
- **Keep zero heavy frontend build steps unless requested:** Prefer clean semantic HTML, CSS custom properties (`ui-tokens.css`), and vanilla JS + inline SVG so `uvicorn app.main:app --reload` continues to serve the UI directly with zero Node build friction.
- **Accessibility & Contrast:** Maintain WCAG AA contrast on all text and pills; use `font-variant-numeric: tabular-nums` on all metrics, scores, and timings.
- **Interactive polish:** Clicking any `[chunk_id]` citation must scroll to and visually ring-highlight the corresponding evidence card; switching `Role ACL` from `engineer` to `security_admin` on the ACL preset must visibly demonstrate document-level authorization pre-filtering.
