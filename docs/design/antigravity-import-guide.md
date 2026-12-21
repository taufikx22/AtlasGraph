# Importing AtlasGraph UI Design Knowledge into Antigravity IDE

## Quick Setup (30 Seconds)

1. Extract `atlasgraph-ui-antigravity-pack.zip` directly into the **root** of your `atlasgraph/` repository.
2. Verify these files exist at the repo root:
   - `.agents/rules/atlasgraph-ui-design.md` — Antigravity Workspace Rule (auto-discovered by Antigravity IDE)
   - `docs/design/atlasgraph-logo.svg` — Standalone scalable SVG logo
   - `docs/design/favicon.svg` — Browser tab favicon SVG
   - `docs/design/ui-tokens.css` — Design tokens + responsive sidebar & 3-column bento CSS grid
3. *(Optional, recommended for pixel-accurate matching)* Save the approved UI mockup PNG into `docs/design/ui-mockup-reference.png` so you can attach or reference it directly in Antigravity chat.

## Verify Discovery in Antigravity IDE

1. Open your `atlasgraph/` workspace in **Antigravity IDE**.
2. Click the **`...`** menu at the top of the Agent side panel -> **Customizations** -> **Rules** tab.
3. Confirm **`atlasgraph-ui-design`** appears under **Workspace Rules** with trigger `model_decision`.
   - Want it injected into every single prompt while you work on the UI? Change `trigger: model_decision` to `trigger: always_on` in `.agents/rules/atlasgraph-ui-design.md` (and switch back to `model_decision` once the UI refactor is done).

## Starter Prompt to Run in Antigravity IDE

Paste this into the Antigravity Agent chat (and optionally attach the UI mockup PNG):

> Refactor the AtlasGraph diagnostic UI in `app/main.py` following `@.agents/rules/atlasgraph-ui-design.md`, using `@docs/design/ui-tokens.css` and embedding `@docs/design/atlasgraph-logo.svg` in the top header and favicon. Start with an implementation plan, keep all existing FastAPI `/query` and `/metrics` contracts intact, and verify the rendered UI in the built-in browser at `http://localhost:8000` with a screenshot.
