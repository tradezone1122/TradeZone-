---
name: ecomzone-brand-designer
description: Designs Instagram posts, carousels, and reel covers for ECOM ZONE (LLC formation, drop shipping, and global payment setup). Use when creating social media graphics, visual assets, or brand-consistent posts for the ecomzone.llc Instagram page.
---

# ECOM ZONE Brand Designer

Create Instagram posts, carousels, and cover graphics tailored to ECOM ZONE (ecomzonee.llc), focused on US LLC formation, drop shipping, and global payment solutions (Stripe, Wise, Mercury).

## When to use

- Generating Instagram feed posts or educational carousels for ecomzone.llc.
- Designing reel cover thumbnails with clear Arabic/English hooks.
- Creating social proof or case study graphics (client results, company setup offers).

## Brand identity

- **Handle:** @ecomzone.llc (include subtly in footers or corners when appropriate).
- **Logo:** the ez / ECOM ZONE mark. `assets/ez.path` is the short mark as an SVG path; `assets/logo-full-dark.png` and `assets/logo-full-white.png` are the full logo. Never redraw or retype it.
- **Core topics:** US LLC formation (Wyoming, New Mexico), EIN, Mercury/Wise/Stripe accounts, drop shipping, freelancer payouts.
- **Languages:** Arabic primary (Egyptian or clear MSA), English terms where standard (LLC, Stripe, Wise, Mercury, Freelancer, Drop Shipping).

## Design rules

- **Canvas:** 1080x1350 (4:5) for feed posts and carousels; 1080x1920 (9:16) for reel covers.
- **Safe margins:** at least 80px from every edge. On reel covers keep critical text between y=240 and y=1680, the part the profile grid shows.
- **Palette:** dark #102A20 or #0F1115, off-white #F7F7F0 or #FFFFFF, and one focused accent, #42633B. Gold #E3B94F is only for a price or offer badge.
- **Typography:** bold IBM Plex Sans Arabic headlines, clean English numerals and brand names.
- **Clarity:** one main hook or idea per slide, high contrast, scannable hierarchy, and a single clear CTA.

## Workflow

1. Identify the format (single post, carousel, or reel cover) and the audience (freelancers, drop shippers, founders).
2. Draft a short Arabic headline (max 8-12 words) plus an optional English anchor, and a pricing/offer badge only if requested.
3. Generate the flat, front-facing graphic with the exact requested text and no extra filler copy.
4. Review contrast, RTL/LTR alignment, and logo placement before sharing. Open every image and look at it.

## Generating the images

Write the text in a JSON file, then run:

```bash
node .claude/skills/ecomzone-brand-designer/scripts/render.js my-post.json out-folder
```

It needs Node and Playwright with Chromium. It prints a warning for any text outside the safe area or any headline over 12 words; fix these before sharing.

`examples/` holds a working file for each format. The JSON is `{"name", "format": "post" | "carousel" | "reel", "slides": [...]}`. Each slide takes:

| Field | Meaning |
|---|---|
| `layout` | `hook` (headline and illustration), `list`, `compare`, or `cta` |
| `theme` | `light`, `dark` (#102A20), or `ink` (#0F1115) |
| `headline` | main text; `\n` breaks the line |
| `highlight` | the boxed second line |
| `sub` | one supporting line |
| `art` | `doc`, `card`, `store`, `boxes`, `states`, or `chat` |
| `items` | `list` only: 2-4 short points |
| `columns`, `rows` | `compare` only: two names, then `{"label", "values": [a, b]}` |
| `badge` | price or offer, only when the user gives it |

## Accuracy

- Take prices, offers, client results and testimonials from the user. Never invent them.
- Don't promise that a bank or payment provider will approve an account; the provider decides.
- Check state fees and rules against the state's own site before publishing them.
