# TechnoSport demo: build guide for the agent building the website

Read this whole file first. It is the single source of truth for this task. Written 22 Dec 2026.
The earlier conversation is not available to you; everything you need is here or in the files it points to.

## 1. What we are building and why

TechnoSport (technosport.in, an Indian activewear brand) is a prospective client for our live webcam
clothes try-on. They want to see **their own catalogue** in it. The deliverable is a **private demo**:

1. A **storefront that looks like technosport.in** (same layout, colours, fonts, navigation, product cards,
   product pages), filled with their real scraped catalogue, and
2. a **"Try it on" feature** on it: the shopper clicks a product, allows the camera, and sees themselves
   wearing that garment live, using our existing GPU try-on.

Success = a TechnoSport person opens the link, believes it is their site, browses, clicks **Try it on** on
a T-shirt or jacket and sees it on themselves.

### Hard rules (non-negotiable)

- **Private demo only.** It must never be published on a public URL or pushed to the public GitHub repo.
  Their photos, logo and catalogue data are gitignored (`demos/*/data/` is already ignored; also ignore
  `demos/technosport/site/public/brand/` and `demos/technosport/site/dist/` when you create them).
  Show a small, discreet "Demo prepared for TechnoSport" note in the footer so nobody mistakes it for the real store.
- **No checkout, accounts or real orders.** Cart / wishlist / profile are visual only (local state).
- **Never print, copy or commit tokens or keys** (`tools/.env`, Modal/Runpod tokens, viewer access tokens, private links).
- **No paid action without the user's explicit yes** with GPU, time and cost stated: no GPU session, deploy,
  Pod, or AI API call. Develop and test locally with no GPU (see section 8). One GPU at a time, always verify it is off after.
- **Do not edit** (they are frozen or shared): `versions/v1_normal_b200/`, `versions/v2_h100/` (copy from it, do not change it),
  `versions/v3..v5/`, `site/` (the main legacy page), `server/live_server.py`, `server/tryon_server.py`.
  All your work goes in **`clothes_tryon/demos/technosport/site/`** (create it).
- Be polite to technosport.in if you fetch more from it: public pages only, never `/api/`, `/cart`, `/checkout`,
  `/account`, `/orders`, `/search` or any `?filters=` / `?sort=` URL (their robots.txt disallows those), one request at a time, about 1 per second.
- Update `clothes_tryon/CONTEXT.md` ("Current state") at the end of each piece of work, as the repo rules require.

## 2. Data you have (all local, private, in `demos/technosport/data/`)

| Item | What it is |
|---|---|
| `products.jsonl` | **1,002 products**, one JSON per colour variant. Men 702, Women 200, Boys 100. Fields: `id, url, name, description, sku, color, category, keywords, material, group, attributes{Pattern,Fit,Neck,Sleeve Length,Fabric}, price, mrp, currency, availability, rating, reviews, images[], breadcrumb[]` |
| `images/<id>.jpg` | first product photo (model wearing it), 900 px wide, all 1,002 |
| `flat_flux2/<id>_s<seed>.jpg` | **flat garment pictures made by our FLUX model**, 3 candidates (seeds 52, 7, 123) per product, 1024x1024, garment on plain light grey. **Being generated right now** (see status below) |
| `select_flat.py` (parent folder) | free CPU script: picks the best seed per product, scores it against the photo, writes `flat_best/<id>.jpg` and `selection.json` |
| `selection.json` | per product: `best`, scores, `tier` = `pass` / `review` / `reject`, `patterned`, `zip_risk`, `kind` (top/bottom) |
| `flat_flux/` | the earlier 10-product pilot (PNG). Good for early layout tests only |
| `scrape_catalog.py` | the scraper (resumable). Only about 1,002 of ~3,758 sitemap products are scraped so far; more can be added later |

### Status of the flat garment pictures (check before you rely on them)

- A GPU run is producing them for **832 products** (572 tops/jackets/sweatshirts/shirts/tank tops and 260 trousers/joggers/shorts, Men + Women only; Boys are not included because the try-on page has no kids filter).
  At time of writing about 160 of 832 were done; the rest were still generating. **Check `ls data/flat_flux2 | wc -l`** (finished when it is 832 x 3 = 2,496) and whether `data/selection.json` exists. If not, run `python select_flat.py` yourself after the run ends, or build against the 10 pilot pictures meanwhile.
- **Quality is mixed.** Solid colours come out well. Patterned / colour-blocked garments and fine lettering can come out wrong (lost pattern, invented text, wrong zip). `select_flat.py` rejects clearly wrong colours and flags the rest:
  - `tier == "pass"`: offer **Try it on**.
  - `tier == "review"`: offer Try it on only after a human glance (keep a `"verified": true` field in your manifest, default false, so the user can flip them).
  - `tier == "reject"`: **no Try-it-on button** on that product. The product still shows normally in the shop.
- Nothing about the flat pictures changes what the shop *displays*: the shop always shows TechnoSport's own model photos. The flat picture is only what we send to the try-on model.

## 3. Their site: design to reproduce

Reference screenshots of the live site (home, listing, product page, 1440 px wide) are in **`demos/technosport/data/reference/`** (`home.png`, `list.png`, `pdp.png`). **Open and study them before you write any CSS.**
To re-take them any time with headless Chrome (`chrome --headless=new --window-size=1440,2400 --virtual-time-budget=6000 --screenshot=...`) on **public pages only**.
Their site is Next.js with Tailwind; the product listing is loaded client-side (search by Unbxd), the product pages are server-rendered. Reproduce the *look*; you do not need their code.

### 3.1 Tokens (read from their CSS)

- **Font:** Inter (variable, weights 300-900) for everything. Headings are Inter 800/700, uppercase, wide-looking, in the dark indigo. Prices Inter 700. (Their CSS also declares franklinGothic, montserrat, helveticaNeue for a few special banners; ignore.)
- **Primary (dark indigo):** `hsl(251 40% 19%)` = about `#241D44`. Shades: 500 `#594B9B`, 100 `hsl(251 30% 90%)` (pale lilac). Used for the announcement bar, headings, active pills, primary buttons.
- **Accent (orange):** `#FF7A00` (`hsl(29 100% 50%)`), light `hsl(29 100% 92%)`. Used for the "Best Seller" tag, the star icon, CTA underline, promo code highlight.
- **"EXPLORE" nav item** is a pink-to-orange gradient text. Other nav items are dark indigo/near-black, uppercase, ~15 px, weight 600.
- **Discount badge:** small pill, pale mint background, dark green bold text ("10% OFF"). **Strike-through MRP** in grey.
- **Neutrals:** white page, borders `#D0D5DD`-ish, text near-black/indigo, light grey image backdrops. Corner radius is generous: cards about 12 px, hero and category cards about 24 px, pills fully round. Soft shadows.
- **Section backgrounds:** subtle pastel gradients (light blue wash behind Top Collections; cream-to-white behind the listing header; a lilac-to-peach gradient band for "Our New Launches").

### 3.2 Global chrome

1. **Announcement bar:** full-width dark indigo, centred white bold 13 px text, e.g. `Avail 5% off On Your First Order Using Code "WELCOME5"` (code in orange).
2. **Header (white, sticky):** left: logo (swift/bird mark, file `techno-web-img/icons/technosport_logo_primary.png` on their image CDN) then `MEN  WOMEN  KIDS  EXPLORE  FABRICS`. Centre-right: pill search box (rounded, grey border, magnifier, placeholder "Search for products ..."). Right: four icon+label buttons: Profile, Wishlist, Cart, Our Stores.
3. **Mega menu on hover** for MEN / WOMEN / KIDS / FABRICS. The full tree is in 3.3.
4. **Footer:** columns Quick links (Men, Women, Kids, Accessories, Fresh Picks, Trendsetters), About (Our Story, Blog, Media Coverage, B2B Retail Enquiry, Bulk Orders, Store Near Me), Help (Contact Us, FAQ), Information (Returns & Refunds, Self-Ship Returns, Shipping & Delivery, Terms & Conditions, Privacy Policy, Cancellation, Important Information, CSR Policy, Vigil Mechanism Policy), social icons (Facebook, Instagram, LinkedIn, YouTube), "(c) TechnoSport 2026. All Right Reserved." Link targets can be dead (`#`) except where a page exists in the demo.
5. **Mobile:** a fixed bottom nav with Home / Category / My Bag / Profile / Wishlist. Hero uses separate mobile images. The demo must work on a phone (the try-on is used on phones too).

### 3.3 Navigation tree (labels with their sub-captions, and original paths)

- **MEN** `/men`: Tops: T-Shirts "Everyday Essentials" `/men/tshirts`; Sweatshirts "Cozy & Stylish"; Jackets "Layer up"; Shirts "Classic & casual"; Vests "Stylish & Bold"; Hoodies "Comfort meets style"; Polos "Sporty & Timeless" `/men/tshirts/polo-neck`; Plus Size; Pack of 2/3. Bottoms: Formal Trousers; Joggers "Built for movement"; Cargos; Shorts; Tights; Trackpants "Move with ease"; Co-ords. Innerwear: Briefs & underwear. Accessories: Shoes, Caps, Socks.
- **WOMEN** `/women`: T-Shirts, Sweatshirts, Jackets, Crop Tops, Tank Tops, Hoodies, Sports Bra, Polos, Pullovers, Flare pant, Tights, Cargos, Shorts, Joggers, Trackpants, Co-ords.
- **KIDS** `/kids`: T-Shirts, Sweatshirts, Jackets, Hoodies, Pullovers, Trackpants, Joggers, Shorts, Cargo Trackpants, Cargo Shorts.
- **FABRICS** `/fabric-tech`: TechnoCool+, TS DuraFlex, Cotflex, CloudFlex, DoubleCool, DuraCool+, Matpiq, ElastoPlus, ElastoLite, TechnoLite, TS Lytra, TS Flexi, TechnoWarm+, VentMesh.
- **EXPLORE:** collections: New Arrivals `/collections/new-arrivals`, Below 499, Starting at 299, Men's Winter, Travel in Comfort, Her Winter Edit.

For the demo, build working pages for: Home, Men, Women, one listing per category that exists in our data (T-Shirts, Jackets, Sweatshirts, Shirts, Tank Tops, Trackpants, Joggers, Shorts, Trousers...), and the product page. Other menu entries may show a friendly "Not part of this demo" page. Boys data exists but Kids pages are optional.

### 3.4 Home page (top to bottom, desktop 1440 px)

1. Announcement bar, header (above).
2. **Hero carousel:** a wide rounded banner (about 1408 x 415), prev/next circular dark arrows on the edges, small dot indicators below (active dot is indigo, elongated). 5 slides. Banner images (CDN, desktop + mobile variants): `cms/page/home/hero_banner/desktop/*.jpg`, `.../mobile/*.jpg` (names seen: `desktop-101`, `technosport_exclusive_website_launch_d`, `technosport_travel_wear_banner2_d`, `technosport_seasonal_essential_banner_winter10_d`, `winter_essentials_banner_d`).
3. **TOP COLLECTIONS:** centred indigo uppercase title; a row of 6 rounded square cards with a caption under each: New Arrivals, Below 499, Starting at 299, Men's Winter, Travel in Comfort, Her Winter Edit (images under `cms/page/home/top_collections/desktop/`). Pale blue gradient wash behind.
4. **Four big category cards** (pastel tints: blue / pink / peach / grey), each with a big faded uppercase word (MEN, WOMEN, KIDS, ACCESSORIES) top-left, a cut-out model photo and a white "Shop Now" pill at the bottom centre (images `techno-web-img/top-category/{men,women,kids,accessories}-2.png`).
5. **OUR NEW LAUNCHES:** full-width lilac-to-peach gradient band with a "NEW ARRIVAL" badge, the title, and on the right a white tab holder with an indigo pill "Winter essentials". Below: a tall promo image on the left (diagonal dark stripe, "STAY WARM, STAY FRESH") and, to its right, a **horizontal scrolling row of product cards**.
6. **SHOP BY CATEGORY:** centred title; pill tabs `Men` (active, filled indigo) `Women` `Kids` `Shoes & Accessories` (outlined); a grid of category tiles below (not captured: build it from the nav tree).
7. Footer (3.2).

### 3.5 Product card (used in rows and listings)

Rounded white card with soft shadow. Portrait photo (about 4:5, grey-backed, rounded 12 px). Top-left tag "Best Seller" (orange text with a small orange badge icon). Bottom-left of the photo a dark translucent rating chip with an orange star and value (e.g. `4.9`). Under the photo, 3 small carousel dots (photos). Below: name (2 lines, ellipsis), a heart (wishlist) at right, then price in bold (`₹303`), MRP struck through in grey, mint `5% OFF` pill. Cards with no discount show only the price. Hover on desktop reveals Add to cart (not needed in the demo; use it for **Try it on** instead, see section 5).

### 3.6 Listing page (e.g. `/men/tshirts`)

- Cream-to-white header wash with a **row of sub-category image chips** (small white tiles with a model photo and a caption: Half Sleeve, Crew Neck, Printed, Polo Neck, Solid Tshirts, Full Sleeves, Oversized T-Shirt).
- Breadcrumb `Home > Men > T-Shirts`, bold page title `Men T-Shirts`, small grey `1380 Products`. Right side: two pill buttons: `Best Sellers` (sort dropdown, with icon) and `Filters` (opens a side drawer).
- Product grid: **5 columns on desktop**, 2 on mobile, uses the card from 3.5. Infinite scroll or "load more".
- Filters drawer (build working, client-side): Size, Colour, Price, Fit, Sleeve Length, Neck, Pattern, Rating; sort: Best Sellers, Price low-high, Price high-low, New. Use the fields in `products.jsonl.attributes`.

### 3.7 Product detail page (`/products/<slug>/<id>`)

Verified from a screenshot (`data/reference/pdp.png`, taken from
`https://www.technosport.in/products/men-slim-fit-round-neck-tshirt-technocool-plus-white/11655`; a few of their icons did not load in the headless capture, they are small line icons). Page background is a very light grey (`#FAFAFA`), content width about 1160 px, two columns.

- **Breadcrumb** at the top: `Home > Men > T-Shirts > <full product name>`; links grey, last item dark.
- **Left column (about 440 px wide, starts about 205 px from the left edge):** one large portrait photo with rounded corners and a soft shadow, **round white prev/next arrow buttons** at the middle left/right, a small round icon button (zoom/share) top-right, and a **dark translucent caption bar along the bottom** with white text: "The model (height 6') is wearing a size L". It is a carousel of that colour's photos (their page has 7 to 14). Below it on the real site there are further blocks (similar products); build "More like this" with the same card.
- **Right column (x from 672 to 1360):**
  - Title in regular weight about 20 px, dark indigo; a share icon at the far right of the title row.
  - **Price row:** `₹303` bold 20 px, MRP struck through in grey, `(5% Off)` in green, `(Inclusive Of Taxes)` in small orange text, then an orange star `4.9 | (162)`.
  - A grey bar below the price is a loading placeholder for their offers strip; show an offers/bank-offers line (for example the `WELCOME5` code) or leave it out.
  - **`Color: White`** (label bold) and a row of **square thumbnail swatches** (about 60 px, the product photo of each colour). The selected one has an **orange border with a small orange tick** badge. Colours are the products sharing the same `group` in `products.jsonl`.
  - **`Size`** heading on the left and an orange **`View Size Chart >`** link on the right. Under it `Product Measurements:` in indigo with the values (`Length: 27 inch | Chest: 37 inch | Shoulder: 16 inch`, labels indigo, values bold).
  - **Size boxes** S M L XL 2XL 3XL: square outlined boxes about 42 px; the selected one is filled dark indigo with white text.
  - A pale lilac strip with a shirt icon: "Our customers generally prefer one size higher than usual. Please check size chart for measurements."
  - **`Add To Cart`**: wide pill button, dark indigo, white bold text with a bag icon, next to a **round outlined heart** (wishlist). **Put our `Try it on` button here too** (section 5.3), as a second pill in the accent orange outline next to or just under Add To Cart.
  - **`Check Delivery Dates`** section header (with an icon) and a pincode input with an orange `CHECK` text button at its right.
  - **`Suitable for`**: icon chips (for example Training Gym, Running).
  - **`Key Highlights`**: two-column grid of key (grey) over value (bold), thin dividers: Country Of Origin, Product Type, Sleeve Length, Fit, Neck, Print & Pattern Type.
  - A **pale lilac band with three reassurance items** (icon, bold line, grey line): Free Shipping / on all orders; Cash on Delivery / on all orders; Easy Returns / for 7 days.
  - **Accordion card** with a thin border and rounded corners: `Product Details` (open, bullet list from the description) and `Care Instructions` (closed), each with a chevron button at the right.
  - **`SKU ID: <sku>`** right-aligned under the card.
- Extra product photos: only the first photo per product is downloaded. The rest are in each record's `images[]` (CDN URLs, append `?tr=w-900,f-jpg,q-85`). Download them for the products you show on product pages (politely, 1 request per second) into `demos/technosport/data/images_full/<id>/`.

## 4. Architecture (decided; follow it)

Why: our existing live try-on page (`versions/v2_h100/b200_match/site/`, source `src/livegpu.ts` about 1,800 lines) is tightly coupled to the DOM ids of its own `share.html`. Do **not** try to import it as a library or rewrite it.

```
demos/technosport/site/            <- you create this (Vite + TypeScript, your choice of UI framework or plain TS)
  src/shop/...                     <- the storefront pages (home, listing, product, drawers, cart-as-state)
  src/tryon/                       <- FORK of versions/v2_h100/b200_match/site/src (copy, never edit the original)
  tryon.html                       <- the try-on screen, skinned with TechnoSport colours/fonts
  public/brand/                    <- their logo/banner images (gitignored)
  public/garments/<id>.png         <- cut-out garments for the try-on (generated)
  src/tryon/garments.json          <- generated manifest (section 5.2)
  dist/                            <- build output (gitignored)
```

- The shop and `tryon.html` are built into **one static folder**. The GPU server (`versions/v2_h100/b200_match/server_h100.py`) serves any folder you give it with `--site <dir>` at `/` and exposes the WebSocket at `/ws?token=...`. Served from there the page and the live connection share one https origin, which the camera requires. So **no CORS and no server change are needed**.
- The viewer token comes in the link as `#t=<token>` or `?t=<token>`. **Keep it alive across the whole shop**: on first load read it, store it in `sessionStorage`, strip it from the address bar if you like, and append it again when you open `tryon.html`. Never write a token into source or docs.
- A **deep link** `tryon.html?garment=<id>` must open the try-on with that garment already selected and the camera prompt ready. After the camera starts, the shopper can switch garments from a small tray of the same category (the existing grid code can be restyled), and a **Back to product** button returns to the product page.
- Keep the existing try-on behaviours: one viewer per GPU, benchmark panel behind `?bench=1`, report download, the reacquire logic, etc. Do not remove them; hide them from normal viewing.

## 5. How a garment reaches the try-on

### 5.1 What the page sends

The try-on page sends the **garment picture** (a transparent PNG cut-out or the flat picture with its backdrop removed, 512 x 512 reference) plus a **text prompt** over the WebSocket (`type: "conditioning"`, fields `image`, `text`, `mode`...). The prompt is built in the page from the garment's fields by `src/core/prompts.ts` (`promptFor(garment)` for one garment, `outfitPromptFor(top, bottom)` for outfits). So **any flat garment picture can be supplied by the shop; the server needs no change.**

### 5.2 Garment manifest your build must generate

Generate `src/tryon/garments.json` (array) from `selection.json` + `products.jsonl`, one entry per try-on-capable product, in the **exact shape** of `clothes_tryon/site/src/garments.json` (see the `Garment` type in `clothes_tryon/site/src/garments.ts`):

```
id, name, category ("tshirts"|"polos"|"shirts"|"formal"|"sweats"|"jackets"|"bottoms"),
gender ("men"|"women"), sleeves ("long"|"short"|"none"), length ("full"|"midi"|"short"; bottoms only),
hood (bool), pattern (bool), frontState ("open"|"closed"|"partial"|"none"|"unknown"), layered (bool),
colour, file ("garments/<id>.png"), width, height, shoulderY, shoulderLeft, shoulderRight, swatch (#hex),
sleeveL/sleeveR (null is fine)
```

Mapping from TechnoSport data:

| Our field | From |
|---|---|
| `category` | breadcrumb[2]: T-Shirts -> `tshirts` (name contains "Polo" -> `polos`), Shirts -> `shirts`, Sweatshirts -> `sweats`, Jackets -> `jackets`, Tank Tops -> `tshirts`, Trackpants/Joggers/Cargo*/Trousers/Pants/Shorts -> `bottoms` |
| `gender` | breadcrumb[1] lower-cased |
| `sleeves` | attributes["Sleeve Length"]: Half/Short -> `short`, Full -> `long`, Sleeveless -> `none`, Raglan/other -> look at the picture |
| `length` | Shorts -> `short`, everything else `full` |
| `hood` | name contains "Hood" |
| `pattern` | **only** a regular check/plaid/gingham/stripe (see the prompt rules); a one-off print is `false` |
| `frontState` | tees/polos/tanks `none`; zip jackets: read the flat picture (`closed` if zip is shown fastened, otherwise `unknown`); never assume open |
| `layered` | `true` for jackets and sweatshirts with a full zip worn over a top, else `false` |
| `colour`, `swatch` | `color` field; swatch = dominant colour of the cut-out |
| `file`,`width`,`height`,`shoulder*` | produced when you cut the garment out: **reuse the logic of `clothes_tryon/tools/prepare_garments.py`** (it cuts a garment out of its backdrop and measures shoulder tips) and `site/src/core/backdrop.ts`. The input is `flat_best/<id>.jpg` (grey backdrop, not white: adapt the threshold or use the colour-distance approach in `select_flat.py::candidate_pixels`). Shoulder fields only drive the optional "time warp" feature, so rough values are acceptable. |

Test the cut-outs by eye in a contact sheet before trusting them. Reject any whose cut-out lost sleeves or hood.

### 5.3 Where Try it on appears

- Product page: a prominent secondary button next to Add To Cart, styled in the accent orange outline with a small camera/hanger icon and the label **Try it on**. Hidden when the product is not try-on-capable.
- Listing cards: a small "Try on" chip (bottom-right of the photo) on try-on-capable products only, so the client can see at a glance which of their items work.
- Home "Our New Launches" cards: same chip.
- Tell the user clearly (a note on the first screen) that the feature works best for tops and jackets: stand back so the upper body is in view, good light, one person.

## 6. Quality bar

- **Looks like theirs:** side by side with the live site at 1440 px and at 390 px (phone), the structure, spacing, colours, fonts, hero, cards and footer should be hard to tell apart at a glance. Real product photos and names everywhere; no lorem ipsum, no placeholder boxes, no broken images.
- **Data is real:** names, prices, MRP, discount %, ratings, review counts, colours, fit/neck/sleeve attributes come from `products.jsonl`. Discount % is computed from `price` and `mrp`.
- **Performance:** listing pages must scroll smoothly with hundreds of cards (lazy images, `loading="lazy"`, serve resized copies, about 400 px wide for cards, generated once into `public/brand/..` or a gitignored cache).
- **Responsive:** 5-column grid desktop, 2-column mobile, working mobile bottom nav, hamburger menu.
- **Try-on screen:** keep it simple and on-brand; camera permission prompt, "Starting your try-on..." state (the first picture can take up to a minute after a cold server start), clear error text for wrong token, busy GPU ("another viewer is connected") and no camera.
- Every claim of "done" needs evidence: build output, tests, screenshots of Home, a listing, a product page, and the try-on screen (with the stand-in server), at desktop and phone widths.

## 7. Suggested order of work

1. Scaffold `demos/technosport/site/`; add the gitignore lines; set up Vite + TypeScript + a router (hash or history; the static server just serves files, so use hash routing or a `404 -> index.html` fallback only if you add one to the server wrapper, which you must not edit, so **prefer hash routing**).
2. Build a typed data layer that loads `products.jsonl` (convert once to a `products.json` plus per-category index files in `public/`).
3. Header/footer/announcement bar/mobile nav, then Home, then Listing (with filters), then Product page, then cart/wishlist as local state.
4. Fork the try-on page into `src/tryon/` and skin it; generate the garment manifest and cut-outs from whatever flat pictures exist; wire the `?garment=` deep link and the token handover.
5. Local end-to-end test with the stand-in server (section 8), then screenshots.
6. Write `demos/technosport/site/README.md` (how to run, build, and which command serves it) and update CONTEXT.md. Then stop and tell the user it is ready for a GPU test; **the user decides** when and on which workspace to run it.

## 8. Testing without a GPU

- Unit tests: copy the test setup from `versions/v2_h100/b200_match/site` (vitest) for your manifest generator and data layer.
- The try-on screen has a no-GPU path: `versions/v5_quality_first/check_live.py` starts the real `server_h100.py` against a stand-in model on the CPU and exercises the WebSocket (pattern to follow; read how it passes `--site` and a test token). Use it to prove that `tryon.html?garment=<id>` connects, sends the garment and gets frames back.
- A paid GPU test is a separate step after your work; the user will arrange it. When it happens: one GPU, time-boxed, stopped and verified afterwards.

## 9. Decisions made by the user (22 Dec 2026)

- **Scope of Try it on, phase 1: tops only** (T-Shirts, Polos, Sweatshirts, Jackets, Shirts, Tank Tops; Men and Women). Bottoms (trackpants, joggers, shorts, trousers) are **phase 2**, after phase 1 is accepted. The shop still shows bottoms normally (listings, product pages); they just have no Try it on button yet. Build the manifest generator and code so adding `bottoms` later is a data change, not a rewrite.
- **Images: download everything locally** (no hot-linking to their CDN in the final demo), so it works offline and cannot break if they change their site.
- **Kids:** not required. Build Men and Women; Kids menu entries can show the "Not part of this demo" page.
- **GPU workspace for the live test: Modal workspace `ycgqyay` only** (`MODAL_PROFILE=ycgqyay`). The user will approve each paid session separately with a time and cost limit; never start one yourself.

- **Which garments get Try it on (decided 22 Dec): only `tier == "pass"`.** Do not enable `review` ones, even with a `verified` flag, unless the user later says so. Final flat-picture results for the 572 tops: 306 pass, 193 review, 73 reject. The GPU run is finished and `data/selection.json` exists. Bottoms results (19 pass / 75 review / 166 reject) are not trustworthy yet (the bottoms colour check needs recalibrating for phase 2).

## 10. File and tool pointers

- Scraper / photos: `demos/technosport/scrape_catalog.py`. Flat garment generation: `demos/technosport/flux_extract.py` (Modal, paid, already run by the previous agent; do not rerun). Picker: `demos/technosport/select_flat.py`.
- Our existing try-on page source (copy from, do not edit): `versions/v2_h100/b200_match/site/` (`src/livegpu.ts`, `src/core/prompts.ts`, `src/core/guards.ts`, `share.html`). The garment catalogue shape: `site/src/garments.ts`, `site/src/garments.json`. Garment cut-out tooling: `tools/prepare_garments.py`.
- Server: `versions/v2_h100/b200_match/server_h100.py` (flag `--site`, route `/ws`, token via `TRYON_TOKEN`).
- Repo rules and history: `clothes_tryon/CLAUDE.md`, `clothes_tryon/CONTEXT.md`, `clothes_tryon/versions/AGENTS.md`.
