"""Context tab: comparable manuscripts (facsimiles from Wikimedia Commons, public domain or CC BY-SA), European contact with Asia,
and what our comparison corpora cover. Images were downloaded with a generic UA into data/downloads/context_<n>/img (one directory each)
and are re-encoded here with PIL into site/context/. -> site/data/context.json. Run with python -I."""
import json, pathlib
from PIL import Image
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data/downloads"; OUT = R / "site/context"; OUT.mkdir(exist_ok=True)
C = "https://commons.wikimedia.org/wiki/File:"
ITEMS = [
 dict(n=0, slug="egerton747", group="Illustrated herbals", title="Tractatus de herbis (British Library, Egerton MS 747)", date="c. 1280–1350", place="Southern Italy (Salerno tradition)",
      why="Whole plants with roots, several to a page, each with a block of Latin text. This is the herbal layout the Voynich follows.",
      differs="Its plants are recognisable and named in a known script; most Voynich plants resist identification.",
      vms="f2r", src=C + "BL_Egerton_747,_f.045v.jpg", lic="Public domain"),
 dict(n=10, slug="tacuinum", group="Illustrated herbals", title="Tacuinum sanitatis (health handbook after Ibn Butlān)", date="15th century", place="Northern Italy / Central Europe tradition",
      why="Illustrated health and plant handbook from the same cultural world and period; one plant or food per page with a short caption.",
      differs="Captions are in ordinary Latin script; the pictures are scenes, not diagrams.", vms="f99r", src=C + "Tacuinum_sanitatis-garlic.jpg", lic="Public domain"),
 dict(n=1, slug="bencao", group="Illustrated herbals", title="Bencao pinhui jingyao (Ming imperial illustrated materia medica)", date="original 1505; this plate from d'Incarville's Beijing copy, 1746–47", place="Beijing",
      why="The East Asian counterpart: an illustrated materia medica made within a century of the Voynich vellum.",
      differs="Chinese painting conventions (coloured plates, no roots-and-text block layout); text in Chinese characters.", vms="f2r", src=C + "Bencao_pinhui_jingyao-planche_1b.png", lic="CC0"),
 dict(n=2, slug="balneis", group="Bathing", title="De balneis Puteolanis (Peter of Eboli; Biblioteca Angelica, Rome, MS 1474)", date="poem c. 1211–21; this copy 14th century", place="Naples",
      why="Illustrated poem on the medicinal baths of Pozzuoli: nude bathers in pools and tubs, the closest known parallel to the Voynich bathing section.",
      differs="Bathers are drawn naturalistically in architecture; no pipes or tubes of the Voynich kind.", vms="f78r", src=C + "De_Balneis_Puteolanis_MS_1474_Biblioteca_Angelica_de_Rome.jpg", lic="Public domain"),
 dict(n=6, slug="fontana9r", group="Cipher and invented scripts", title="Johannes de Fontana, Bellicorum instrumentorum liber, fol. 9r", date="c. 1420–1430", place="Venice (now Bayerische Staatsbibliothek, Cod.icon. 242)",
      why="The closest contemporary: a Venetian physician's illustrated book of machines and marvels, with captions in a private cipher alphabet. Same decades as the Voynich vellum, same region as its castle battlements.",
      differs="Fontana's cipher is a simple letter substitution of Latin and reads once the key is known; his text keeps Latin word lengths and statistics.", vms="f1r", src=C + "Fontana_-_Bellicorum_instrumentorum_fol._9r.jpg", lic="Public domain"),
 dict(n=5, slug="fontana45v", group="Cipher and invented scripts", title="Johannes de Fontana, Bellicorum instrumentorum liber, fol. 45v", date="c. 1420–1430", place="Venice",
      why="A drawn figure with apparatus and a cipher caption line: picture plus secret writing on one page.",
      differs="Pen-and-wash technical drawing, not botanical; cipher only in captions.", vms="f75r", src=C + "Fontana_-_Bellicorum_instrumentorum_fol._45v.jpg", lic="Public domain"),
 dict(n=11, slug="hildegard", group="Cipher and invented scripts", title="Hildegard of Bingen, Litterae ignotae (Lingua Ignota alphabet; Riesencodex)", date="language c. 1150–1170; codex c. 1175–1190", place="Rupertsberg, Rhineland",
      why="An invented alphabet of 23 letters plus a glossary of about 1,000 invented words, many of them plant names: the best precedent for a made-up vocabulary about nature.",
      differs="A glossary with Latin and German glosses, not continuous text; only a few invented words occur in running prose.", vms="f57v", src=C + "Hildegard_von_bingen_-_litterae_ignotae.jpg", lic="Public domain"),
 dict(n=9, slug="rohonc", group="Cipher and invented scripts", title="Rohonc Codex", date="paper c. 1530s; date of writing disputed", place="Hungary (Hungarian Academy of Sciences)",
      why="The other well-known illustrated book in an unknown script: 448 pages with drawings.",
      differs="Often suspected to be an 18th–19th-century forgery; its script has far more sign types than the Voynich's.", vms="f1r", src=C + "Pages_from_the_Rohonc_Codex.jpg", lic="Public domain"),
 dict(n=8, slug="opicinus", group="Diagrams and cosmology", title="Opicinus de Canistris (Vat. lat. 6435, fol. 61r)", date="1335–1338", place="Avignon",
      why="Obsessive personal cosmological diagrams packed with text by one cleric: a parallel for the Voynich's idiosyncratic circular diagrams and the Rosettes foldout.",
      differs="Written in Latin; his maps and bodies are recognisable.", vms="p157", src=C + "Opicinus_de_Canistris,_Biblioteca_Apostolica_Vaticana,_Vat._lat._6435,_fol._61r.png", lic="Public domain"),
 dict(n=7, slug="framauro", group="What Europeans knew of Asia", title="Fra Mauro world map (1806 copy of the Venetian original)", date="original c. 1450", place="Venice (Murano)",
      why="Shows what Venetians knew of Asia right after the Voynich vellum's date, partly from Niccolò de' Conti's travels (c. 1419–44).",
      differs="A map, not a book; included for context, not as a parallel.", vms="f67r1", src=C + "Fra_Mauro_World_Map,_c.1450_(1806_copy).jpg", lic="Public domain"),
 dict(n=3, slug="doctrina", group="What Europeans knew of Asia", title="Doctrina Christiana en lengua española y tagala, pp. 8–9", date="1593", place="Manila",
      why="The first book printed in the Philippines: Tagalog in the native Baybayin script beside Spanish and Tagalog in Latin letters. It shows how Europeans in Manila actually wrote the local language: in Latin letters and the existing native script, not an invented alphabet.",
      differs="Printed, 150+ years after the Voynich vellum; uses real scripts.", vms="f1r", src=C + "DoctrinaChristianaEspanolaYTagala8-9.jpg", lic="CC BY-SA 3.0"),
]
for it in ITEMS:
    im = Image.open(D / f"context_{it['n']}/img").convert("RGB"); im.thumbnail((900, 900)); im.save(OUT / f"{it['slug']}.jpg", quality=84)
    it["img"] = f"context/{it['slug']}.jpg"; it["w"], it["h"] = im.size; del it["n"]
TIMELINE = [
 ("1271–1295", "Marco Polo in Yuan China."),
 ("1307", "John of Montecorvino made archbishop of Khanbaliq (Beijing)."),
 ("1320s", "Odoric of Pordenone travels through India, Sumatra, Java and China."),
 ("1342", "Tombstone of Katerina Vilioni, from a Genoese merchant family, in Yangzhou."),
 ("1342–1346", "Giovanni de' Marignolli, papal envoy, at the Yuan court."),
 ("1347–1368", "Black Death; the Yuan dynasty falls (1368). The overland routes close; the Ming restrict foreign contact."),
 ("1403–1406", "Ruy González de Clavijo's embassy to Timur in Samarkand; meets Chinese envoys there."),
 ("1404–1438", "Carbon date of the Voynich vellum."),
 ("1405–1433", "Zheng He's Chinese fleets reach India, Arabia and East Africa. No European involvement."),
 ("c. 1419–1444", "Niccolò de' Conti (Venetian) travels through India and Southeast Asia; account recorded by Poggio Bracciolini c. 1441."),
 ("c. 1450", "Fra Mauro's world map, Venice, uses Conti's information."),
 ("1521", "Magellan's expedition: first Europeans in the Philippines."),
 ("1571", "Spanish Manila founded."),
 ("1593", "Doctrina Christiana printed in Manila (Baybayin and Latin script)."),
 ("by 1608–1612", "The Voynich is in Prague: Jacobus Horčický de Tepenec's ownership inscription (ennobled 1608); later report that Rudolf II (d. 1612) bought it."),
]
MANILA = ["Very unlikely, for three independent reasons.",
 "Timing: no European reached the Philippines before 1521, and Spanish Manila was founded in 1571. The vellum is carbon-dated to 1404–1438, and the book was in Prague by about 1608–1612. A Manila author would have had to write on vellum 130–200 years old (a large, consistent stock of it), and the finished book would then have had to reach Bohemia within a few decades.",
 "Drawings: the clothing, hairstyles, the crossbowman for Sagittarius and the castle battlements fit early-15th-century Europe. Someone drawing in 1590s Manila would draw 1590s things.",
 "Practice: Europeans in Manila wrote Tagalog in Latin letters or in the existing native script, Baybayin (see the 1593 Doctrina Christiana below). An invented alphabet would have had no purpose.",
 "Statistics: Tagalog and other Austronesian texts (Māori, Malagasy, Indonesian) are in our comparison sets. Māori comes closest on glyph predictability, but every one fails the word-level profile; Tagalog repeats whole phrases at rates far above the Voynich (4-word repeats 2,495 against 1).",
 "The same timing argument applies to anywhere in East Asia: in 1404–1438 direct European contact had nearly stopped (timeline below)."]
CORPORA = [
 ("Chinese", "Bible (segmented and as pinyin, with and without tones), Xiyouji (1592), Bencao beiyao (1694, materia medica), Shanghan lun, Baopuzi, Tang poetry",
  "Syllable-spaced pinyin is the only text to match three Voynich letter statistics together (Stolfi's East Asian hypothesis); it fails the word-level profile."),
 ("Other East and Southeast Asian", "Japanese, Korean, Vietnamese, Thai, Burmese, Hmong (Bibles); spoken Cantonese (HKCanCor)",
  "Vietnamese falls below the Voynich on within-word glyph entropy; no text reaches the word-level profile; tone-as-letter tests best 1/6."),
 ("Austronesian", "Tagalog, Māori, Malagasy, Indonesian (Bibles)", "Māori is closest on glyph predictability; all fail the word-level profile."),
 ("South Asian", "Sanskrit: Rājanighaṇṭu (plant lexicon), Caraka, Aṣṭāṅgahṛdaya, Ṛgveda, Amarakośa; Hindi, Telugu and other Bibles", "Low word association like the Voynich, but far too many one-off words and no adjacent repeats."),
 ("European medieval", "Latin herbal (Macer floridus), medieval medical texts in about 17 languages, Middle Dutch verse, Old Czech, about 100 Bible translations", "None reaches the word-level profile; whole-word memory is worth 2–3 bits/word in all of them and 0.03 in the Voynich (Entropy tab)."),
 ("Not yet in the sets", "Fontana's cipher captions, Hildegard's Lingua Ignota glossary, period-matched early-Ming or Southeast Asian texts", "Candidates to add."),
]
PORTS_NOTE = ["Unlike Manila, this scenario fits the dates and the drawings: Genoese and Venetian colonists were northern Italians, and the book looks northern Italian or Central European. There is a real precedent: the Codex Cumanicus (dated 1303, now in Venice), in which Italian merchants and German friars around the Black Sea wrote down the Turkic Cuman language in Latin letters.",
 "The word-level statistics do not depend on the alphabet. Writing a language in an invented one-letter-for-one-sound alphabet keeps every word-repetition and word-order statistic that the language has. So the question becomes whether any language spoken in these ports matches the Voynich's word profile.",
 "Below: every port we know Europeans lived in or visited by 1440, the languages spoken there, and how each language's texts score against the Voynich on 8 word-level statistics, both as written and after simulating a foreigner writing it by ear (inconsistent spelling plus filler words)."]
REP = R / "data/out_port_languages_report.json"; PORTS2 = None
if REP.exists():
    rp = json.load(open(REP)); KK = ("key", "label", "words", "D", "inside", "XW", "byear_D", "byear_in", "byear_XW", "byear_best")
    PORTS2 = dict(floor=rp["gate"]["G2_floor"], g1=[[g["target"], g["own"], g["rank"]] for g in rp["gate"]["G1"]], g1_pass=rp["gate"]["G1_pass"], g3_pass=rp["gate"]["G3_pass"],
                  ports=rp["ports"], table=[{k: r.get(k) for k in KK} for r in rp["table"]], controls=rp["controls"], unscorable=rp["unscorable"], leads=rp["leads"],
                  vms_XW=rp["ref"]["XW"], byear=any("byear_D" in r for r in rp["table"]))
    import numpy as _np, collections as _c
    _t = [r for r in rp["table"] if "byear_D" in r]
    _NL = R / "data/out_byear_nonlang.json"; _nl = ""
    if _NL.exists():
        _n = json.load(open(_NL)); _sh = [v for k, v in _n.items() if k.startswith("shuf:")]; _g = {k: v for k, v in _n.items() if not k.startswith("shuf:")}
        _nl = (f"Non-language controls through the same transform: the same 10 languages with their words shuffled reach at most {max(len(v['held_in']) for v in _sh)} of 8, below the unshuffled originals, "
               f"because shuffling removes the association between neighbouring words that the Voynich has. Generators reach at most {max(len(v['held_in']) for v in _g.values())} of 8, but in overall distance Gemini's generator (whose tables are fitted on the Voynich itself) gets closer than any language. "
               f"So 6 of 8 needs real word order, but it does not single out a language.")
    if _t:
        _rk = lambda v: _np.argsort(_np.argsort(v)); _rho = float(_np.corrcoef(_rk([r["D"] for r in _t]), _rk([r["byear_D"] for r in _t]))[0, 1])
        _cnt = _c.Counter(r["byear_in"] for r in _t); _v5 = sum(1 for r in _t if r["byear_best"][0] == 0.5); _fl = sum(1 for r in _t if r["byear_D"] <= PORTS2["floor"])
        PORTS2["byear_note"] = (f"Where things stand on a language written by ear (inconsistent spelling plus filler words), {len(_t)} texts long enough to test. "
            f"(1) Against the whole Voynich, none reaches 7 of the 8 statistics; the best reach 6, missing the word-frequency slope and local repetition. "
            f"(2) The local-repetition reference is inflated by mixing the two dialects (Currier A and B alone score 1.6 and 1.9, the whole text 2.5, random page samples of the same sizes about 2.4). Against Currier B alone, 1 to 21 of 49 languages reach 7 of 8, depending on how the tolerance and page-wrapping are set, so those are provisional. "
            f"(3) The word-frequency slope is the largest gap at the misspelling rates that fit everything else: those rates flatten it to about -0.82, against the Voynich's -1.10, 9 to 12 times the natural variation between two halves of one text. A calibrated test against single-dialect Currier B (power 0.81) found no text matching all 8 statistics including the slope: none of 240 texts matches all 8 within 2.5 noise units (power about 0.8), including when every one of the 48 settings is checked with noise measured at its own misspelling rate. The nearest are lightly misspelled (0 to 5%) texts at 3.6 to 4.5 units on the fitting text. Held out, one reaches 3.0 and the others are 3.8 to 6.0; their shuffled twins are 6 or more. In raw terms their page-to-page pairing is still 3 to 6 times Currier B's. So this is a modest negative: at low misspelling the slope is no longer the single obstacle, and at the rates where page and word pairing fit, the slope still misses by 11 to 21 units. Dropping the slope, 29 texts match the other 7 and their shuffled twins do not. "
            f"(4) Word order is needed: the same languages with their words shuffled reach at most 2 or 3 of 8. Generators fitted to the Voynich reach 5 of 8 at best but come closer in overall distance. Letting misspellings persist does not help (the fit chose no persistence for 48 of 49 languages). "
            f"(5) Which languages come closest is not evidence of the underlying language: the check that this measure can recover a text's language across genres failed. "
            )
NOIMG = [("Codex Seraphinianus (Luigi Serafini, 1981)", "A modern encyclopedia of an imaginary world in an invented script that its author says means nothing: the clearest example of meaningless writing made to look like a language. In copyright, so no facsimile here.")]
json.dump(dict(updated="2026-11-25", manila=MANILA, ports2=PORTS2, ports_note=PORTS_NOTE, items=ITEMS, timeline=TIMELINE, corpora=CORPORA, noimg=NOIMG), open(R / "site/data/context.json", "w"), indent=1, ensure_ascii=False)
print(len(ITEMS), "items")
