# Shtojcë — Comment 10 (Word ID 119): harta e klasave të trajnuara

**Vendimi i autorit, 27 nëntor 2026.** Harta e miratuar është `comment10_category_policy_2026_11_26`, plus 18 përjashtime cilësie TACO dhe përjashtimet Household (konflikt etiketash + kopje të sakta). Harta `comment10_corrected` **nuk** është dizajni përfundimtar; ruhet si evidencë historike metodologjike.

Numrat janë anëtarësia e **trajnuar**, jo harta më e rreptë. Validimi i ngrirë është 492 imazhe TrashNet (`4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc`), jo 501.

Kufizim semantik (i detyrueshëm në tezë): klasa `trash` e TrashNet është klasë **mbetje** (objekte që annotuesit e TrashNet nuk i vendosën te pesë materialet). Datasetet e jashtme janë mapuar sipas **materialit** (p.sh. film plastik → `plastic`, jo → `trash`). Këto dy rregulla nuk përputhen. Kjo nuk është shkelje e Comment 10; është kufizim i taksonomisë.

Burimi i politikës: `src/data/build_comment10_category_candidates.py`. 18 TACO: `taco_quality_excluded_proposal_2026_11_26`. Household 5,657: manifesti EXP-008 SHA-256 `4c45ad1a434eca0e4d7f68d8b2a0e22fd2ced29dd9d63c5e0787a68176c2826a`.

## (a) TACO — 60 kategori origjinale

`Plastified paper bag` është emër zyrtar TACO me **0** annotime në kopjen lokale; mbetet në tabelë që të jenë 60 rreshta. 59 kategoritë e tjera janë në `category_counts.csv` të politikës (3,670 të përfshira + 16 të përjashtuara = 3,686). Pas 18 përjashtimeve cilësore mbeten **3,652**.

| Kategoria origjinale | Vendimi | Klasa e studimit | N politika | Përjashtime cilësie | N e trajnuar (3,652) | Arsyeja |
|---|---|---|---:|---:|---:|---|
| Aerosol | include | metal | 10 | 0 | 10 | identity / material |
| Aluminium blister pack | include | metal | 6 | 0 | 6 | identity / material |
| Aluminium foil | include | metal | 60 | 0 | 60 | identity / material |
| Battery | exclude | — | 2 | 0 | 0 | battery |
| Broken glass | include | glass | 55 | 0 | 55 | identity / material |
| Carded blister pack | include | plastic | 1 | 0 | 1 | identity / material |
| Cigarette | include | trash | 153 | 0 | 153 | identity / material |
| Clear plastic bottle | include | plastic | 274 | 0 | 274 | identity / material |
| Corrugated carton | include | cardboard | 64 | 0 | 64 | identity / material |
| Crisp packet | include | plastic | 39 | 0 | 39 | identity / material |
| Disposable food container | include | plastic | 37 | 0 | 37 | identity / material |
| Disposable plastic cup | include | plastic | 103 | 0 | 103 | identity / material |
| Drink can | include | metal | 215 | 0 | 215 | identity / material |
| Drink carton | include | cardboard | 43 | 0 | 43 | identity / material |
| Egg carton | include | cardboard | 10 | 0 | 10 | identity / material |
| Foam cup | include | plastic | 13 | 0 | 13 | identity / material |
| Foam food container | include | plastic | 15 | 1 | 14 | include sipas materialit; minus përjashtime cilësie |
| Food Can | include | metal | 34 | 0 | 34 | identity / material |
| Food waste | exclude | — | 7 | 0 | 0 | organic_waste |
| Garbage bag | include | plastic | 31 | 1 | 30 | include sipas materialit; minus përjashtime cilësie |
| Glass bottle | include | glass | 101 | 0 | 101 | identity / material |
| Glass cup | include | glass | 6 | 2 | 4 | include sipas materialit; minus përjashtime cilësie |
| Glass jar | include | glass | 6 | 0 | 6 | identity / material |
| Magazine paper | include | paper | 12 | 0 | 12 | identity / material |
| Meal carton | include | cardboard | 30 | 0 | 30 | identity / material |
| Metal bottle cap | include | metal | 57 | 0 | 57 | identity / material |
| Metal lid | include | metal | 10 | 0 | 10 | identity / material |
| Normal paper | include | paper | 78 | 0 | 78 | identity / material |
| Other carton | include | cardboard | 91 | 0 | 91 | identity / material |
| Other plastic | include | plastic | 211 | 2 | 209 | include sipas materialit; minus përjashtime cilësie |
| Other plastic bottle | include | plastic | 49 | 0 | 49 | identity / material |
| Other plastic container | include | plastic | 5 | 0 | 5 | identity / material |
| Other plastic cup | include | plastic | 2 | 0 | 2 | identity / material |
| Other plastic wrapper | include | plastic | 246 | 1 | 245 | include sipas materialit; minus përjashtime cilësie |
| Paper bag | include | cardboard | 27 | 0 | 27 | identity / material |
| Paper cup | include | paper | 66 | 1 | 65 | include sipas materialit; minus përjashtime cilësie |
| Paper straw | include | paper | 4 | 0 | 4 | identity / material |
| Pizza box | include | cardboard | 3 | 0 | 3 | identity / material |
| Plastic bottle cap | include | plastic | 145 | 0 | 145 | identity / material |
| Plastic film | include | plastic | 442 | 4 | 438 | include sipas materialit; minus përjashtime cilësie |
| Plastic glooves | include | plastic | 4 | 0 | 4 | identity / material |
| Plastic lid | include | plastic | 71 | 0 | 71 | identity / material |
| Plastic straw | include | plastic | 121 | 0 | 121 | identity / material |
| Plastic utensils | include | plastic | 33 | 0 | 33 | identity / material |
| Plastified paper bag | not_present_in_crop_manifest | cardboard | 0 | 0 | 0 | zero annotations in the local TACO annotations used for the display-coordinate crop set |
| Polypropylene bag | include | plastic | 3 | 0 | 3 | identity / material |
| Pop tab | include | metal | 53 | 0 | 53 | identity / material |
| Rope & strings | include | trash | 27 | 0 | 27 | identity / material |
| Scrap metal | include | metal | 17 | 0 | 17 | identity / material |
| Shoe | exclude | — | 7 | 0 | 0 | apparel |
| Single-use carrier bag | include | plastic | 60 | 0 | 60 | identity / material |
| Six pack rings | include | plastic | 5 | 0 | 5 | identity / material |
| Spread tub | include | plastic | 9 | 0 | 9 | identity / material |
| Squeezable tube | include | plastic | 7 | 0 | 7 | identity / material |
| Styrofoam piece | include | plastic | 101 | 2 | 99 | include sipas materialit; minus përjashtime cilësie |
| Tissues | include | paper | 39 | 4 | 35 | include sipas materialit; minus përjashtime cilësie |
| Toilet tube | include | cardboard | 4 | 0 | 4 | identity / material |
| Tupperware | include | plastic | 4 | 0 | 4 | identity / material |
| Unlabeled litter | include | trash | 346 | 0 | 346 | identity / material |
| Wrapping paper | include | paper | 12 | 0 | 12 | identity / material |

Shuma e kolonës së trajnuar: **3652** (duhet 3,652).

Përjashtime cilësie TACO (18), të gjitha të aplikuara:

| review_id | Kategoria | Klasa e propozuar | Kriteri |
|---|---|---|---|
| taco-i0396-a001419 | Foam food container | plastic | corrected crop shows no annotated object, or shows a different object |
| taco-i0280-a000865 | Other plastic | plastic | corrected crop shows no annotated object, or shows a different object |
| taco-i0253-a000800 | Paper cup | paper | corrected crop shows no annotated object, or shows a different object |
| taco-i0363-a001278 | Plastic film | plastic | corrected crop shows no annotated object, or shows a different object |
| taco-i0630-a002033 | Plastic film | plastic | corrected crop shows no annotated object, or shows a different object |
| taco-i1430-a004563 | Plastic film | plastic | corrected crop shows no annotated object, or shows a different object |
| taco-i1268-a003934 | Styrofoam piece | plastic | corrected crop shows no annotated object, or shows a different object |
| taco-i1461-a004644 | Tissues | paper | corrected crop shows no annotated object, or shows a different object |
| taco-i0689-a002207 | Garbage bag | plastic | corrected crop shows no annotated object, or shows a different object |
| taco-i0112-a000380 | Glass cup | glass | corrected crop shows no annotated object, or shows a different object |
| taco-i0112-a000381 | Glass cup | glass | corrected crop shows no annotated object, or shows a different object |
| taco-i0853-a002639 | Other plastic | plastic | corrected crop shows no annotated object, or shows a different object |
| taco-i0623-a001976 | Other plastic wrapper | plastic | corrected crop shows no annotated object, or shows a different object |
| taco-i0305-a000932 | Plastic film | plastic | corrected crop shows no annotated object, or shows a different object |
| taco-i0940-a002856 | Styrofoam piece | plastic | corrected crop shows no annotated object, or shows a different object |
| taco-i0112-a000386 | Tissues | paper | corrected crop shows no annotated object, or shows a different object |
| taco-i0457-a001617 | Tissues | paper | corrected crop shows no annotated object, or shows a different object |
| taco-i0815-a002552 | Tissues | paper | corrected crop shows no annotated object, or shows a different object |

## (a) Garbage Classification v2 — 10 kategori

Kolona e trajnuar është anëtarësia e propozuar EXP-011 (5,213), pas filtrave të kopjeve TrashNet dhe 40 përjashtimeve train-side. Nuk është 5,238 e `comment10_corrected`.

| Kategoria origjinale | Vendimi | Klasa e studimit | N në dosje | N e trajnuar EXP-011 (5,213) | Arsyeja |
|---|---|---|---:|---:|---|
| battery | exclude | — | 756 | 0 | battery |
| biological | exclude | — | 699 | 0 | organic_waste |
| cardboard | include | cardboard | 1411 | 1024 | identity |
| clothes | exclude | — | 1892 | 0 | apparel |
| glass | include | glass | 1736 | 1344 | identity |
| metal | include | metal | 930 | 531 | identity |
| paper | include | paper | 1336 | 766 | identity |
| plastic | include | plastic | 1597 | 1146 | identity |
| shoes | exclude | — | 1449 | 0 | apparel |
| trash | include | trash | 453 | 402 | identity |

Shuma e trajnuar Garbage: **5213** (duhet 5,213). `biological` e trajnuar: **0**.

## (a) Household Waste

Politika: 24 kategori × 250 = 6,000 të përfshira; 6 kategori × 250 = 1,500 të përjashtuara. Pastaj 17 konflikte etiketash (6,000 → 5,983) dhe 326 kopje të sakta të tepërta (5,983 → **5,657**). Klasa `trash` e Household mbetet 0 sepse organike dhe veshje u përjashtuan, jo sepse u mapuan te `trash`.

| Kategoria origjinale | Vendimi | Klasa e studimit | N politika | N e trajnuar EXP-008 (5,657) | Arsyeja |
|---|---|---|---:|---:|---|
| aerosol_cans | include | metal | 250 | 243 | identity |
| aluminum_food_cans | include | metal | 250 | 241 | identity |
| aluminum_soda_cans | include | metal | 250 | 240 | identity |
| cardboard_boxes | include | cardboard | 250 | 243 | identity |
| cardboard_packaging | include | cardboard | 250 | 199 | identity |
| clothing | exclude | — | 250 | 0 | apparel |
| coffee_grounds | exclude | — | 250 | 0 | organic_waste |
| disposable_plastic_cutlery | include | plastic | 250 | 245 | identity |
| eggshells | exclude | — | 250 | 0 | organic_waste |
| food_waste | exclude | — | 250 | 0 | organic_waste |
| glass_beverage_bottles | include | glass | 250 | 234 | identity |
| glass_cosmetic_containers | include | glass | 250 | 236 | identity |
| glass_food_jars | include | glass | 250 | 235 | identity |
| magazines | include | paper | 250 | 245 | identity |
| newspaper | include | paper | 250 | 247 | identity |
| office_paper | include | paper | 250 | 245 | identity |
| paper_cups | include | paper | 250 | 236 | align_paper_cups_to_paper |
| plastic_cup_lids | include | plastic | 250 | 232 | identity |
| plastic_detergent_bottles | include | plastic | 250 | 246 | identity |
| plastic_food_containers | include | plastic | 250 | 239 | identity |
| plastic_shopping_bags | include | plastic | 250 | 244 | identity |
| plastic_soda_bottles | include | plastic | 250 | 238 | identity |
| plastic_straws | include | plastic | 250 | 244 | identity |
| plastic_trash_bags | include | plastic | 250 | 241 | identity |
| plastic_water_bottles | include | plastic | 250 | 225 | identity |
| shoes | exclude | — | 250 | 0 | apparel |
| steel_food_cans | include | metal | 250 | 175 | identity |
| styrofoam_cups | include | plastic | 250 | 240 | identity |
| styrofoam_food_containers | include | plastic | 250 | 244 | identity |
| tea_bags | exclude | — | 250 | 0 | organic_waste |

Shuma e trajnuar Household: **5657** (duhet 5,657).

## (a) RealWaste (EXP-007)

| Kategoria origjinale | Vendimi | Klasa e studimit | N | Arsyeja |
|---|---|---|---:|---|
| Cardboard | include | cardboard | 461 | identity |
| Glass | include | glass | 420 | identity |
| Metal | include | metal | 790 | identity |
| Miscellaneous Trash | include | trash | 495 | identity |
| Paper | include | paper | 500 | identity |
| Plastic | include | plastic | 921 | identity |
| Textile Trash | exclude | — | 318 | apparel |

Të përfshira: **3587**. Textile Trash e përjashtuar: **318**. EXP-007 trajnoi **3,587** (TrashNet 2,016 + RealWaste 3,587 = 5,603).

## (a) TrashNet

Mapim identiteti i 6 klasave. Split i ngrirë: trajnim 2,016, validim 492. Nuk u rihap split-i për Comment 10.

| Klasa | Trajnim | Validim |
|---|---:|---:|
| cardboard | 323 | 80 |
| glass | 400 | 100 |
| metal | 327 | 78 |
| paper | 471 | 112 |
| plastic | 385 | 96 |
| trash | 110 | 26 |
| **Total** | **2016** | **492** |

## (b) Numra të saktë pas mapimit dhe filtrimit

Numri historik i përafërt **~12,259** nuk përdoret. Numrat e mëposhtëm janë bashkësitë e trajnuara:

| Eksperimenti | Burimet | N trajnim | N validim |
|---|---|---:|---:|
| EXP-005 | TrashNet 2,016 + TACO 3,652 | 5,668 | 492 |
| EXP-007 | TrashNet 2,016 + RealWaste 3,587 | 5,603 | 492 |
| EXP-008 | TrashNet 2,016 + TACO 3,652 + Household 5,657 | 11,325 | 492 |
| EXP-011 (propozuar, i pangrirë) | + Garbage v2 5,213 | **16,538** | 492 |

Klasat e EXP-011 16,538: cardboard 2,061; glass 2,615; metal 2,219; paper 2,416; plastic 6,189; trash 1,038.

16,578 (CSV i kontaminuar `d855879f…`) minus 40 rrugë = 16,538. CSV-ja 16,538 **nuk** është shkruar në këtë hap.

## (c) biological — u hoq, nuk u justifikua si trash

Comment 10(c) lejon dy degë: arsyeto `biological`→`trash`, **ose hiqe** dhe shpjego ndikimin. Harta e miratuar përdor degën e **heqjes**.

- Garbage v2 `biological`: 699 skedarë, `exclude` / `organic_waste`. Në 16,538: **0** rrugë `/biological/`.
- TACO `Food waste`: 7, exclude.
- Household: `coffee_grounds`, `eggshells`, `food_waste`, `tea_bags` (4 × 250 = 1,000), exclude.
- RealWaste Food Organics / Vegetation nuk janë në kopjen lokale.

Ndikimi në klasën `trash`: klasa e mbetjes është më e vogël dhe pa mbetje organike të dosjes. Nëse 699 `biological` do të ishin mapuar te `trash`, trash i EXP-011 do të rritej me ato skedarë (pas çdo filtri kopjesh). Harta historike i vendoste te `trash`; harta e miratuar nuk e bën. Kjo është zgjedhja e lejuar e Comment 10, jo heshtje.

## (d) EXP-008 — përzierja, raportet, balancimi, validimi

Burimi: `results/retraining_2026/manifests/exp008_proposed_11325_2026_11_26/summary.json` (status `frozen` si listë).

| Burimi | N | Përqindje |
|---|---:|---:|
| TrashNet trajnim | 2,016 | 17.801324503311257% |
| TACO | 3,652 | 32.24724061810155% |
| Household | 5,657 | 49.9514348785872% |
| **Total trajnim** | **11,325** | 100% |

- `taco_replay`: true. `realwaste_replay`: false.
- `oversampling`: false. `undersampling`: false. Nuk u përdor sampler klase.
- Peshat e klasës `N/(6 n_c)` në humbjen e trajnimit; validimi i papeshuar.
- `exact_train_validation_overlap`: 0. `decoded_pixel_train_validation_overlap`: 0.
- Imazhet e **validimit** TrashNet (492) **u përjashtuan** nga trajnimi. Hash i val: `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc`.
- Household kontribuon 0 imazhe `trash`.

Peshat EXP-008 (indeks 0–5 = cardboard…trash): 1.8201542912246866, 1.485051140833989, 1.1181872037914693, 1.143939393939394, 0.3742811818362086, 2.967767295597484.

## Kufizimi semantik material vs trash residual

TrashNet `trash` përmban mbështjellësa, filma, gota dhe objekte të tjera që annotuesit i lanë jashtë pesë materialeve. TACO dhe Household i mapojnë filmin, mbështjellësit, gotat e letrës dhe shumë shkumë te materialet përkatëse. Prandaj një mbështjellëse plastike mund të jetë `trash` në TrashNet dhe `plastic` në TACO. Harta `comment10_corrected` do t’i afrohej rregullit residual; **nuk u adoptua**. Ky kufizim mbetet në tezë.

