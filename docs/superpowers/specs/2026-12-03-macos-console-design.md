---
doc_id: fusion-rag/macos-console-design
product: fusion-rag
class: platform
entry: service
doc_type: guide
title: {zh: "macOS 风格控制台设计", en: "macOS-style console redesign design doc"}
audience: developer
status: stable
version: "1.0"
updated: "2026-12-03"
owner: "@dahai80"
source_of_truth:
  - docs/superpowers/specs/2026-12-03-macos-console-design.md
---

# macOS-style Console Redesign — Design Doc

Date: 2026-12-03. Route chosen: **B — macOS desktop-app-style rebuild of the presentation layer** (user picked from A reskin / B rebuild / B+ shared-package rewrite).

## Intent

fusion-rag console (`web/`, built into `fusion_rag/console/`, served at `/shell/fusion-rag/`) currently renders as a plain admin panel. Goal: a macOS desktop-app feel — window chrome, translucent sidebar, segmented controls, layered depth — while keeping every behavioral contract intact.

## Goals

- macOS visual language: traffic-light window chrome, unified toolbar, vibrancy sidebar, segmented-control tabs, SF-style font stack, rounded-2xl cards, multi-layer shadows, backdrop-blur.
- Dark default (already the tokens default) + light toggle, persisted.
- lucide-react icons throughout.
- Bilingual labels preserved (existing i18n).

## Non-goals / anti-goals

- No API changes, no new endpoints, no backend edits.
- No changes to `vendor/@fusion/web-ui` shared package (other fusion web modules consume the same look — out of this repo's authority). We import from it; we do not restyle it.
- No new routing lib (hash routing stays), no state lib.
- Not a failure if it still works in the union-web iframe context — it MUST keep working there (same-origin iframe, per union-web spec).

## Constraints (kept)

- Four mandatory data states per view: loading / empty / error+retry / populated (union web UI spec §6.1).
- `--fs-*` token contract consumed via `@fusion/web-ui/tokens.css`; no hardcoded hex in components (S1 rule from tokens.css).
- Tailwind via `fusionPreset`; Tailwind 3, React 18, Bun build, `bun run build` syncs dist to `fusion_rag/console/`.
- Existing api.ts / sdk.ts / i18n.ts untouched.

## Approach

New shell in `web/src/`:

- `components/AppWindow.tsx` — traffic lights (decorative), title, toolbar actions (refresh, theme toggle, health pill).
- `components/Sidebar.tsx` — translucent KB list (`bg-muted/60 backdrop-blur`), new-KB action, health footer.
- `components/SegmentedTabs.tsx` — macOS segmented control for detail tabs.
- Pages re-skinned onto the shell: ConsolePage (sidebar + detail), KbDetail tabs (Docs/Search/Chat+Pipeline/Graph/Templates/Versions), AdminPage (same chrome, inspector-style panel).
- `ThemeToggle` flips `html.light` class, persisted to localStorage; default dark.

Dependency: `lucide-react` added to web/package.json. If registry install fails offline, fall back to a small local inline-SVG icon set (same API shape) — recorded here as the builder's call.

## What's left to the builder

- Exact spacing/sizing values (Tailwind scale), gradient stops within token palette.
- Whether AdminPage gets sidebar too (builder call: yes — one shell, two routes).
- Smoke path: `bun run typecheck && bun run build`, then serve and verify via live HTTP + DOM text assertions (no screenshots — operator reads logs only).

## Verification

1. `bun run typecheck` clean, `bun run build` green, dist synced into `fusion_rag/console/`.
2. Existing tests untouched (`pytest tests/` — console dist is not asserted pixel-wise).
3. Live: restart service, curl `/shell/fusion-rag/` serves new bundle hash; playwright text assertions confirm shell renders (traffic-light container, sidebar KB rows, segmented tabs) in both themes.
