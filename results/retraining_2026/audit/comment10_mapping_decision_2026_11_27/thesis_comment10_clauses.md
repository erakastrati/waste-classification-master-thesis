# Thesis-ready Comment 10 (Word ID 119)

Original reviewer text (Albanian), extracted from `Punim_Diplome_Master_Era_Kastrati_Reviewed.docx`, seq 10, `w:id` 119:

> (a) Shtoni ne shtojce nje tabele per çdo dataset, ku tregohet mapimi nga klasat origjinale te klasat e studimit, sidomos per 60 kategorite e TACO dhe 10 kategorite e Garbage v2.(b) Jepni numrin e sakte te imazheve per çdo klase pas mapimit dhe filtrimit. Numri i perafert prej 12,259 imazhesh nuk mjafton.(c) Sqaroni pse klasa biological e Garbage v2 perfshihet te trash, ndersa mbeturinat organike perjashtohen nga kriteret e studimit dhe nga RealWaste. Arsyetojeni kete zgjedhje ose hiqeni kategorine dhe shpjegoni ndikimin ne klasen trash.(d) Shpjegoni si u kombinuan datasetet TrashNet, TACO dhe Household ne EXP-008. Specifikoni raportet e perdorura, menyren e balancimit dhe nese imazhet e validimit te TrashNet u perjashtuan nga trajnimi.

The appendix tables that satisfy (a)–(d) with the **trained** map are in `appendix_comment10_tables.md`. Suggested thesis wording follows. Do not paste `comment10_corrected` counts as if they were trained.

---

## Clause (a) — appendix maps

Për çdo burim u ndërtua një tabelë që tregon kategorinë origjinale, vendimin (përfshi / përjashto), klasën e studimit (cardboard, glass, metal, paper, plastic, trash) dhe numrin e imazheve. Tabelat e TACO (60 emra, përfshi `Plastified paper bag` me 0 annotime) dhe Garbage v2 (10 kategori) janë në shtojcë. Household dhe RealWaste janë përfshirë në të njëjtën shtojcë. Harta e përdorur në eksperimentet e përfunduara është harta sipas materialit (`comment10_category_policy_2026_11_26`), jo harta më e rreptë `comment10_corrected`.

## Clause (b) — exact post-filter counts

Numri historik i përafërt ~12,259 nuk përdoret. Pas mapimit dhe filtrimit, bashkësitë e trajnimit janë: EXP-005 = 5,668 (TrashNet 2,016 + TACO 3,652); EXP-007 = 5,603 (TrashNet 2,016 + RealWaste 3,587); EXP-008 = 11,325 (TrashNet 2,016 + TACO 3,652 + Household 5,657); EXP-011 e propozuar = 16,538 (plus Garbage v2 5,213). Validimi i ngrirë mbetet 492 imazhe TrashNet për të gjitha këto eksperimente.

Për EXP-011 e propozuar, numrat sipas klasës janë: cardboard 2,061; glass 2,615; metal 2,219; paper 2,416; plastic 6,189; trash 1,038.

## Clause (c) — biological (removal branch)

Kategoria `biological` e Garbage v2 **nuk** përfshihet te `trash`. Ajo u **hoq** (699 skedarë), sepse kriteri i studimit përjashton mbetjet organike, në përputhje me mungesën e Food Organics / Vegetation në kopjen lokale të RealWaste dhe me përjashtimin e kategorive organike të Household (`coffee_grounds`, `eggshells`, `food_waste`, `tea_bags`). TACO `Food waste` (7) u hoq po ashtu. Në bashkësinë e propozuar 16,538 ka 0 rrugë `/biological/`.

Ndikimi në klasën `trash`: `trash` mbetet klasë mbetjeje e objekteve jo-organike të mapuara (p.sh. TACO unlabeled litter, cigarette, rope & strings; Garbage `trash`; TrashNet `trash`). Nuk fryhet me 699 imazhe organike. Nëse `biological` do të ishte mbajtur te `trash`, klasa e mbetjes do të ishte më e madhe dhe do të përmbante mbetje organike që studimi i përjashton.

## Clause (d) — EXP-008 mix

EXP-008 kombinon vetëm TrashNet (trajnim) + TACO + Household, pa RealWaste. Raportet e ngrira: TrashNet 2,016 (17.80%), TACO 3,652 (32.25%), Household 5,657 (49.95%), gjithsej 11,325. Nuk u përdor oversampling as undersampling. Balancimi u bë vetëm me pesha klase `N/(6 n_c)` në humbjen e trajnimit; validimi mbeti i papeshuar. Imazhet e validimit TrashNet (492) **u përjashtuan** nga trajnimi; mbivendosja train/val e verifikuar është 0. TACO e EXP-005 u rishfaq (`taco_replay`); RealWaste e EXP-007 nuk u rishfaq.

## Semantic limitation (English, for methods)

External sources were mapped by material onto TrashNet’s six names. TrashNet’s `trash` class is a residual label, not a material class. Plastic film, wrappers, paper cups, and foam can therefore carry different names in TrashNet and in TACO or Household. That limitation is accepted for this thesis. A stricter residual map exists on disk as historical evidence and was not used for training.

## What must not be written into the thesis as trained fact

- TACO 2,827 / Household 4,750 / Garbage 5,238 (`comment10_corrected`).
- The approximate historical figure 12,259 as the current training size.
- 501-image validation as the freeze split.
- Garbage `biological` mapped to `trash` in the current design.
- EXP-008 as including RealWaste, class-balanced sampling, or TrashNet validation images.
