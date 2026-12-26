# Design System Master File

> **LOGIC:** When building a specific page, first check `design-system/pages/[page-name].md`.
> If that file exists, its rules **override** this Master file.
> If not, strictly follow the rules below.

---

**Project:** ftflow Console
**Generated:** 2026-11-17 12:34:01
**Category:** Developer Tool / IDE
**Design Dials:** Variance 3/10 (Centered / Minimal) | Motion 2/10 (Subtle) | Density 8/10 (Dense / Dashboard)

---

> **PRD v1.0 / ADR-0025 覆盖声明（2026-12-26，`AGENTS.md §0.2 #1`）：** 依据 `docs/spec/prd-v1.0.md`（`REQ-ONB-002`、`NFR-01`）与 `docs/adr/0025-m1b-onboarding-settings-doctor-lifecycle.md` 决策 6，本文件原「深色默认（`#0F172A`）」与「Google Fonts 外链」两条规则已被正式覆盖为：**Light 亮色默认（`#F8FAFC` 背景 / `#FFFFFF` 卡片 / `#0F172A` 文字，WCAG 文本对比度 `>= 4.5:1`）+ 亮/暗双主题可切换（`[data-theme="dark"]`）+ 纯本地系统字体栈（零外部 CDN 请求）**。真实令牌以 `web/src/styles.css` 为准。

## Global Rules

### Color Palette

| Role | Hex | CSS Variable |
|------|-----|--------------|
| Primary | `#1E293B` | `--color-primary` |
| On Primary | `#FFFFFF` | `--color-on-primary` |
| Secondary | `#334155` | `--color-secondary` |
| On Secondary | `#FFFFFF` | `--color-on-secondary` |
| Accent/CTA | `~~#22C55E~~ → #166534 (light) / #22C55E (dark)` | `--accent` |
| On Accent/CTA | `#FFFFFF (light) / #0F172A (dark)` | `--accent-ink` |
| Background | `~~#0F172A~~ → #F8FAFC (light) / #0F172A (dark)` | `--bg` |
| Foreground | `~~#F8FAFC~~ → #0F172A (light) / #F8FAFC (dark)` | `--text` |
| Card | `~~#1B2336~~ → #FFFFFF (light) / #1B2336 (dark)` | `--panel` |
| Card Foreground | `~~#F8FAFC~~ → #0F172A (light) / #F8FAFC (dark)` | `--text` |
| Muted | `~~#272F42~~ → #F1F5F9 (light) / #272F42 (dark)` | `--panel-2` |
| Muted Foreground | `~~#94A3B8~~ → #475569 (light) / #94A3B8 (dark)` | `--muted` |
| Border | `~~#475569~~ → #E2E8F0 / #CBD5E1 (light)` | `--line` / `--line-strong` |
| Destructive | `~~#EF4444~~ → #B91C1C (light) / #ff9494 (dark)` | `--bad` |
| On Destructive | `~~#FFFFFF (light) / #0F172A (dark)~~ → 未定义（2026-12-26，`web/src/styles.css` 无此令牌）` | ~~`--bad-ink`~~ |
| Ring | `~~#FFFFFF~~ → var(--accent)` | `--accent` |

**Color Notes:** Light default slate + run green (WCAG `>= 4.5:1`), switchable to dark slate via `[data-theme="dark"]`.

### Typography

- **UI Font:** `ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans SC", sans-serif`（`--font-ui`，纯本地系统字体）
- **Mono Font:** `ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace`（`--font-mono`，纯本地等宽字体）
- **Mood:** clean, technical, precise, offline-ready
- ~~**Google Fonts:** JetBrains Mono + IBM Plex Sans CDN~~ → 已作废（2026-12-26，`NFR-01` / `ADR-0025` 决策 6：禁止外链字体阻塞离线与国内首屏渲染）

~~**CSS Import:** Google Fonts `@import url(...)`~~ → 已移除（见 `web/index.html` 与 `web/src/styles.css`）

### Spacing Variables

*Density: 8/10 — Dense / Dashboard*

| Token | Value | Usage |
|-------|-------|-------|
| `--space-xs` | `2px` / `0.125rem` | Tight gaps |
| `--space-sm` | `4px` / `0.25rem` | Icon gaps, inline spacing |
| `--space-md` | `8px` / `0.5rem` | Standard padding |
| `--space-lg` | `12px` / `0.75rem` | Section padding |
| `--space-xl` | `16px` / `1rem` | Large gaps |
| `--space-2xl` | `24px` / `1.5rem` | Section margins |
| `--space-3xl` | `32px` / `2rem` | Hero padding |

### Shadow Depths

| Level | Value | Usage |
|-------|-------|-------|
| `--shadow-sm` | `0 1px 2px rgba(0,0,0,0.05)` | Subtle lift |
| `--shadow-md` | `0 4px 6px rgba(0,0,0,0.1)` | Cards, buttons |
| `--shadow-lg` | `0 10px 15px rgba(0,0,0,0.1)` | Modals, dropdowns |
| `--shadow-xl` | `0 20px 25px rgba(0,0,0,0.15)` | Hero images, featured cards |

---

## Component Specs

### Buttons

```css
/* Primary Button */
.btn-primary {
  background: #22C55E;
  color: white;
  padding: 12px 24px;
  border-radius: 8px;
  font-weight: 600;
  transition: all 200ms ease;
  cursor: pointer;
}

.btn-primary:hover {
  opacity: 0.9;
  transform: translateY(-1px);
}

/* Secondary Button */
.btn-secondary {
  background: transparent;
  color: #1E293B;
  border: 2px solid #1E293B;
  padding: 12px 24px;
  border-radius: 8px;
  font-weight: 600;
  transition: all 200ms ease;
  cursor: pointer;
}
```

### Cards

```css
.card {
  background: #0F172A;
  border-radius: 12px;
  padding: 24px;
  box-shadow: var(--shadow-md);
  transition: all 200ms ease;
  cursor: pointer;
}

.card:hover {
  box-shadow: var(--shadow-lg);
  transform: translateY(-2px);
}
```

### Inputs

```css
.input {
  padding: 12px 16px;
  border: 1px solid #E2E8F0;
  border-radius: 8px;
  font-size: 16px;
  transition: border-color 200ms ease;
}

.input:focus {
  border-color: #1E293B;
  outline: none;
  box-shadow: 0 0 0 3px #1E293B20;
}
```

### Modals

```css
.modal-overlay {
  background: rgba(0, 0, 0, 0.5);
  backdrop-filter: blur(4px);
}

.modal {
  background: white;
  border-radius: 16px;
  padding: 32px;
  box-shadow: var(--shadow-xl);
  max-width: 500px;
  width: 90%;
}
```

---

## Style Guidelines

**Style:** Minimalism & Swiss Style

**Keywords:** Clean, simple, spacious, functional, white space, high contrast, geometric, sans-serif, grid-based, essential

**Best For:** Enterprise apps, dashboards, documentation sites, SaaS platforms, professional tools

**Key Effects:** Subtle hover (200-250ms), smooth transitions, sharp shadows if any, clear type hierarchy, fast loading

### Page Pattern

**Pattern Name:** FAQ/Documentation Landing

- **Conversion Strategy:** Reduce support tickets. Track search analytics. Show related articles. Contact escalation path.
- **CTA Placement:** Search bar prominent + Contact CTA for unresolved questions
- **Section Order:** Hero with search bar > Popular categories > FAQ accordion > Contact/support CTA

---

## Motion

**Scroll Reveal** (Subtle) — Trigger: scroll (viewport enter) | Duration: 300-400ms | Easing: `power1.out`

```js
gsap.from(el, { opacity: 0, y: 12, duration: 0.35, ease: 'power1.out', scrollTrigger: { trigger: el, start: 'top 90%', toggleActions: 'play none none reverse' } });
```

**Framework notes:** Requires the ScrollTrigger plugin registered once via gsap.registerPlugin(ScrollTrigger); Use matchMedia('(prefers-reduced-motion: reduce)') to skip non-essential motion and render the final state immediately

- ✅ Keep the y offset small (8-16px) so it reads as a fade, not a slide
- ❌ Don't reveal below-the-fold content needed for SEO/crawlers as invisible-by-default without a no-JS fallback
- ⚡ toggleActions 'play none none reverse' avoids re-triggering on every scroll direction change

---

## Anti-Patterns (Do NOT Use)

- ~~Light mode default~~ → 已由 PRD v1.0（`REQ-ONB-002`）/ ADR-0025 决策 6 覆盖（2026-12-26）：现默认亮色，支持亮/暗切换
- ❌ Slow performance

### Additional Forbidden Patterns

- ❌ **Emojis as icons** — Use SVG icons (Heroicons, Lucide, Simple Icons)
- ❌ **Missing cursor:pointer** — All clickable elements must have cursor:pointer
- ❌ **Layout-shifting hovers** — Avoid scale transforms that shift layout
- ❌ **Low contrast text** — Maintain 4.5:1 minimum contrast ratio
- ❌ **Instant state changes** — Always use transitions (150-300ms)
- ❌ **Invisible focus states** — Focus states must be visible for a11y

---

## Pre-Delivery Checklist

Before delivering any UI code, verify:

- [ ] No emojis used as icons (use SVG instead)
- [ ] All icons from consistent icon set (Heroicons/Lucide)
- [ ] `cursor-pointer` on all clickable elements
- [ ] Hover states with smooth transitions (150-300ms)
- [ ] Light mode: text contrast 4.5:1 minimum
- [ ] Focus states visible for keyboard navigation
- [ ] `prefers-reduced-motion` respected
- [ ] Responsive: 375px, 768px, 1024px, 1440px
- [ ] No content hidden behind fixed navbars
- [ ] No horizontal scroll on mobile
