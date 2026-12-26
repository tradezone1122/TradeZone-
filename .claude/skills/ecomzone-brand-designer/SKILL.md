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

- **Canvas:** 1080x1440 (3:4) for feed posts and carousels, the shape of the Instagram profile grid; 1080x1920 (9:16) for reel covers.
- **Safe margins:** at least 80px from the sides and top. On reel covers keep critical text inside the middle 3:4 area, the part the profile grid shows.
- **Palette:** black and white only. White background, black for everything else, and grey only as light and shadow inside a scene. No accent color.
- **Layout, the same on every post:** headline at the top right, a black box with the second line under it, one supporting line, a scene, three short points with icons, then the black contact bar.
- **Scenes:** white rooms with black arches, soft daylight, and one object that shows the service. Documents, cards and passports in them are samples and never show real client data.
- **Typography:** bold IBM Plex Sans Arabic headlines, clean English numerals and brand names.
- **Clarity:** one main hook or idea per slide, high contrast, scannable hierarchy, and a single clear CTA.

## Workflow

1. Identify the format (single post, carousel, or reel cover) and the audience (freelancers, drop shippers, founders).
2. Draft a short Arabic headline (max 8-12 words) plus an optional English anchor, and a pricing/offer badge only if requested.
3. Generate the graphic with the exact requested text and no extra filler copy.
4. Review contrast, RTL/LTR alignment, and logo placement before sharing. Open every image and look at it.

## Generating the images

Write the text in a JSON file, then run:

```bash
node .claude/skills/ecomzone-brand-designer/scripts/render.js my-post.json out-folder
```

It needs Node and Playwright with Chromium. It prints a warning for text outside the safe area, text that overlaps something, and headlines over 12 words; fix these before sharing.

`examples/` holds a working file for each format. The file is `{"name", "format": "post" | "carousel" | "reel", "contact", "links", "slides": [...]}`. `contact` is the phone number for the bar, and `links` is up to two websites; without `links` the bar shows the handle. Ask the user for the current number if you don't have it. Each slide takes:

| Field | Meaning |
|---|---|
| `headline` | main text, one line when there is a scene; `\n` breaks the line |
| `highlight` | the boxed second line |
| `sub` | one supporting line |
| `scene` | an image from `assets/scenes`: `company`, `payments`, `travel`, `store`, `boxes`, `ein`, `world`, `steps`, `whatsapp`, `laptop`, `states`, `checkout`, `chat` |
| `points` | three `[icon, text]` pairs under the scene; the script lists the icon names if one is wrong |
| `items` | 2-4 short points for a slide without a scene |
| `arch` | 2-3 letters in a black arch beside `items` |
| `columns`, `rows` | a comparison: two names, then `{"label", "values": [a, b]}` |
| `badge` | price or offer, only when the user gives it |
| `theme` | `light` (default) or `dark`, for a slide without a scene |

## Accuracy

- Take prices, offers, client results and testimonials from the user. Never invent them.
- Don't promise that a bank or payment provider will approve an account; the provider decides.
- Check state fees and rules against the state's own site before publishing them.
