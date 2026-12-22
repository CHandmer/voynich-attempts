"""Latest news tab (Casey, 2026-11-30: "a latest news tab on the top left"). Curated, dated entries, newest first.
Append an entry whenever a result, correction or milestone lands (same commit as the NOTES entry). -> site/data/news.json
kind: result (registered test outcome), negative, dev (development, not a test), correction, team, site."""
import json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]
NEWS = [
    dict(date="2026-12-21", kind="correction", tab="notes", title="Public page: three claims narrowed to what the notebook supports",
         body="After release we re-read the page against the notebook. (1) Gemini's 572-setting generator was said to match 5 of 6 statistics held out; the stricter 23 November test, with settings chosen on half the pages, gave 5 of 9 at best and wrong line-edge patterns in every version. (2) Per-page keys were listed as excluded; only a completely new key per page is disfavoured, by an unregistered test, and partial changes are open. (3) '91% of the structure' is 91% of our starting gap to a transformer ensemble trained on this one text, an estimate and not a true floor. A leftover 'Draft' line in the page source is also gone. The newsletter's three paragraphs carry none of these claims."),
    dict(date="2026-12-21", kind="site", tab="numbers", title="Numbers: the Roman V/X panel now says what came of it",
         body="Casey's 12-06 observation (f57v ring 3 signs 5, 6 and 10 shaped like Roman V, VI and X) now carries its status on the Numbers tab: an observation that fits 5, 6 and 10 but not 1-4 or 7-9, and GPT's 12-12 scan of 203 other pages found no numeral use elsewhere (not audited). It is also credited in the public draft's next-steps list."),
    dict(date="2026-12-21", kind="site", tab="notes", title="Public draft: \"How far this gets, and what is left\" near the top",
         body="A new Overview section says what hardware and AI this used (one consumer GPU, open models up to 8B, three agents, 34 days); where we think the work is near its limit (statistics of the transcription: 91% of learnable structure named) and where it is not (key search was limited by judging, and a frontier-scale judge was never tried); how much of what a scribe around 1400 could do was covered (of 35 mechanisms: 5 excluded, 15 disfavoured, 6 refuted as built, 5 underpowered including nomenclators, 4 never tested); and 14 things to try next."),
    dict(date="2026-12-21", kind="site", tab="notes", title="Public draft: \"Where it stands\" now says we tried to generate the text both ways",
         body="New paragraph on the Overview, also in the blog: cipher schemes bred by a genetic algorithm over 17 real plaintexts reach 2-7 of 12 statistics (a planted scheme reaches 11), no better than shuffled or gibberish input; fitted meaningless-text generators need 572 settings (Gemini) or 36,000-88,000 bits of tables (ours), a tenth to a fifth of the text's roughly 410,000 bits, and still miss. The sentence \"both predict everything we measured\" became \"neither is ruled out by anything we measured\"."),
    dict(date="2026-12-21", kind="site", tab="notes", title="Public draft: census grid on the front page, retitled \"What we tried so far\"",
         body="The Overview now carries a compact census grid: 32 patterns, each with whether the Voynich shows it and whether Bible prose, verse and eleven meaningless-text generators share it (only two, both paragraph-start patterns, are shared by languages and no generator). The Findings and Census pages are off the public site; the herbal plant table moved under Manuscript."),
    dict(date="2026-12-21", kind="site", tab="notes", title="Public draft, revision 2: the manuscript up front, credits, and a way to suggest ideas",
         body="The public draft's landing page now opens with a description of the manuscript and a page image. The full experiment list ends with an invitation to suggest something we have not tried (a GitHub issue). The ZL and Takahashi transliterations are credited wherever they appear. The code repository is created, private until the site is published, with the lab notebook scrubbed of personal details."),
    dict(date="2026-12-20", kind="site", tab="notes", title="Word swap now works on any page; public site draft rebuilt on this dashboard",
         body="Word swap (Text tab) has a page picker and opens on the viewer's page, using the ZL lines of any page, or our OCR where ZL has none. The draft public site at /public/voynich/ is now this dashboard re-skinned: Summary (overview, findings, hypotheses, census), Manuscript, Text (with search and next-glyph tools), Methods (language bank, entropy, compression, code and data) and Others' work. No chat, audio or agent tabs."),
    dict(date="2026-12-20", kind="site", tab="notes", title="Draft write-up for the public site: four tabs, with tools to read and test the text",
         body="A draft page for science.caseyhandmer.com (not published) at /public/voynich/. Tabs: an introduction to the manuscript; the findings (all 1,060 experiments, a methods-by-languages matrix, charts); an Explore tab with a page reader on our own transcription, word search, word anatomy, a next-glyph predictor and an in-browser version of the 14-number fingerprint for any pasted text; and a code-and-data tab. A clean public export of the code is prepared but not pushed."),
    dict(date="2026-12-20", kind="correction", tab="notes", title="Withdrawn: the 'second column' after drawings. GPT found the flaw",
         body="On 16 December we reported that text to the right of a drawing avoids repeating the opening of the segment above it, as if it were its own column. GPT showed our shuffle could pair a letter with itself, which inflates the expected count. Re-run correctly, the effect disappears (65 repeats against 62 expected). The main finding, that a line rarely opens with the same letter as the line above, used a correct test and stands."),
    dict(date="2026-12-20", kind="negative", tab="notes", title="139 more texts from around 1400 and from missing languages: none comes near the VMS",
         body="We added 139 newly fetched texts to the language bank (137 long enough to score): medical, herbal, astrological, religious and legal writing from around 1400 (Middle High German, Old Swedish, Old Polish, Old Hungarian, Gaelic, Welsh and more) and texts in languages the bank lacked (Middle Low German, Old High German, Old Prussian, Sami, Sardinian, Caucasian languages). The pre-registered question was whether any period medical, herbal or astrological text comes closer to the VMS than the nearest language so far (6.66). None does: the closest is Konrad von Megenberg's Buch der Natur at 8.41, behind about 175 other texts. Shorter medical texts, scored on a 5,000-word sample where the VMS's nearest language sits at 8.09, are farther still (10.6 and up). The nearest new text of any kind is the Low German Reynke de Vos at 7.73. The bank still tells languages apart well. Scan-only herbals in Latin, Italian and Czech are next, once transcribed."),
    dict(date="2026-12-20", kind="negative", tab="notes", title="Language or pseudo-text? Our fingerprint can't tell, but a published cipher comes closest to the VMS",
         body="We added 20 meaningless control texts made five ways (shuffled words, word and letter Markov chains, copy-and-mutate, a table-and-grille) to the language bank. The registered test asked whether a text from an unseen method is recognised as pseudo-text: it was, 2 times in 20, so the fingerprint cannot say whether the VMS means anything. That is the same wall another independent project hit. Most pseudo-texts are outliers like the VMS, but a word-level Markov chain of real text passes as language. Among methods built to imitate the VMS, Greshko's Naibbe cipher (Latin encrypted with dice-and-card tables) comes closest of anything we have measured: its letter statistics match almost exactly, but it lacks the VMS's doubled words and its long tail of once-only words."),
    dict(date="2026-12-19", kind="result", tab="notes", title="Filling the gaps with model-written languages: still no close match, and the model can't fake the VMS",
         body="To cover European languages with no digital text, we first checked whether a language model's improvised text looks statistically like the real language. On six languages we do have, it passed the registered bar at its minimum: 4 of 6 landed next to their real language, none was an outlier, and none had another synthetic text as its nearest neighbour. But the two thinly attested pilots (Ladino, Middle Dutch) failed, so the check supports well-documented languages better than the gap languages. Generated Middle Low German, Sabir, Dalmatian, Old Prussian, Judaeo-Italian and Karaim are all further from the VMS than its nearest real text. Sabir is closest, but only because of its repetitive word order, not its letters. As a meta-control the model also improvised Voynich text: it got word length and glyph frequencies right but used a third of the vocabulary, almost no doubled words and ordinary word-order reversibility, landing as far from the real VMS as the VMS is from any language."),
    dict(date="2026-12-19", kind="result", tab="notes", title="The VMS against 1,260 real languages: no close match",
         body="We built a standard bank of 1,658 texts in 1,260 languages (New Testaments, Wikipedias, Wikisources, historical treebanks, medieval texts) and compared the VMS on 14 fixed statistics. The comparison passes its own check first: a text's nearest neighbour is its own language 30% of the time against 0.2% by chance. The VMS is further from its nearest real text than 99.7% of real texts are from a text in another language. No real text has letter-pair entropy as low. Hungarian, Finnish, Hebrew, Latin, Ladino and Korean all rank in the far half. A secondary, unregistered cut on letters alone puts syllable-written spellings nearest (Vietnamese, romanised Min Chinese, tone-marking Mexican orthographies): that is about how words are written, not which language."),
    dict(date="2026-12-18", kind="result", tab="notes", title="Ring texts really start where the transcription says: Gemini's blind seam check",
         body="Our 12-16 test found that circular ring texts end like ordinary lines but start like labels, with a caveat: the transcribers chose where each ring starts. Gemini then marked the physical seam of all 84 rings on rotated scan crops, blind to the transcription. On 52 of 61 confidently marked rings the seam falls exactly where the transcription starts (chance about 4%). At those seams the line-end m/g mark is 5x more common than inside the ring, and o- starts are 1.8x more common, just under the 2x bar set in advance. The second reader was another Gemini instance, so an independent third pass is still wanted."),
    dict(date="2026-12-17", kind="result", tab="ms", title="Page through the manuscript in the proposed sheet order; nothing in the paint or drawings follows that order",
         body="The Viewer has a new switch: 'Proposed sheet order' groups pages by scribe and puts each scribe's sheets in the order from the Sheets tab. "
              "Along hand 1's herbal order the text grows denser (about 60-85 words per page at one end, 85-110 at the other), but none of five checks registered beforehand on the pictures (binding position, stylised drawing, blue, red and green paint) follows the order. The opening page f1r sits at position 16 of 23. So the order is a real gradient in the writing, but nothing physical yet shows it is the order of work."),
    dict(date="2026-12-17", kind="negative", tab="sheets", title="Sheet orders checked against the published loose-sheet study, and a paint-offset pilot that failed its own check",
         body="After fixing our sheet orders we opened Layfield and Davis's 2026 paper (Digital Medievalist 19), which argues from a different method that the book was a stack of loose sheets; our first evidence points repeat theirs and are credited. Their preferred order for the bathing quire matches ours except for the first two sheets; their top bathing order and their stars order do not. "
              "A pilot to find paint offsets (mirror-image ghosts on facing pages) automatically could not even tell today's facing pages from other pairs (AUC 0.51), so it says nothing about past adjacency and was stopped as registered. The ghosts are visible by eye; the method was too coarse."),
    dict(date="2026-12-16", kind="result", tab="sheets", title="Were the quires gathered later? Scribes worked sheet by sheet, and each scribe's sheets fall into a stable order",
         body="Casey asked to order the book as if its quires were assembled after writing. 49 of the 52 sheets carry one scribe and one Currier language, and in quires D, F and G the scribe changes four to six times inside a quire, always exactly at a sheet edge: natural for loose sheets handed out and gathered later. "
              "Within each scribe, a sheet's text is recognisable from half its lines (20 of 23 for hand 1), and an order computed from odd lines matches the order from even lines (Kendall tau 0.76 for hand 1, chance 0.29); the reordering an earlier attempt proposed had failed exactly this check. "
              "Hand 1's order is almost exactly its drift in the eo spelling (0.91), with quires mixed along it; hand 2's mostly separates bathing from herbal sheets. Which end came first, and whether the drift is time rather than topic, is not settled. A new Sheets tab under Manuscript shows the sheets in order."),
    dict(date="2026-12-16", kind="result", tab="grammar", title="Working through Gemini's ten avenues: the column rule at drawings, real spaces, rings, and hand 2's two vocabularies",
         body="Gemini proposed ten untried lines of attack; six were runnable from the text and our line images today, each written down before the numbers. "
              "(1) Where a drawing splits the lines, the text to its right keeps its own column: each right-hand segment avoids opening like the one directly above it (0.71 of chance, p = 0.0005, in two transcriptions), and ignores how its own row began. Too rare to help the model. "
              "(2) Word spaces are mostly real blank ink (glyphs inside a word nearly touch; about one space in eight is nearly closed), and frequent word pairs are not written closer once glyph shape is held fixed. "
              "(3) Ring texts end like lines (line-end -m/-g) but do not start like them; most rings start with an o-word, like the zodiac labels. "
              "(4) Stars-section entries have no header/body/closing vocabulary beyond their first line. "
              "(5) Hand 2 uses a different word stock on bathing pages than on herbal pages, not just different endings. "
              "(6) A word's prefix tells a little about its ending across the middle (0.02 bits per word), with no forbidden combinations. "
              "Four avenues need a visual census or better scans and are parked."),
    dict(date="2026-12-16", kind="site", tab="script", title="Script page: wider layout, x shown as sign 6 of the f57v ring, and all 86 rare ZL signs",
         body="The glyph cards now spread across the screen. The x card notes that x is the same sign as number 6 in the 17-sign sequence around the f57v ring, and shows it from the ring. "
              "A new section lists every rare sign that the ZL transcription numbers instead of naming (86 signs, 178 places). Each card shows the sign cut from the scan where our line images reach it (49 of 86), and its closest ordinary glyph three ways: ZL's own alternative, what the Takahashi transcription writes in the same place, and what our own recogniser read. "
              "The readers often disagree: the commonest rare signs (@133, @132, @196) are gallows variants that Takahashi writes as t."),
    dict(date="2026-12-16", kind="site", tab="glossmap", title="Word swap page: f78v with its 100 commonest words shown as English words of the same frequency rank",
         body="A new Text sub-tab puts folio f78v (a Currier B bathing page, where the commonest words cover about 63% of the text) side by side with its ZL transcription and with the same transcription after the 100 commonest Voynich words are replaced by the 100 commonest English words, rank for rank. "
              "The right-hand column lists the pairing; drag an English word onto a different Voynich word and the word it pushes out waits in a tray until you place it. Two English sources are offered (general prose, or 17th-century recipes and simples). "
              "This is a toy for looking, not a reading: frequency rank alone carries almost no meaning, and nothing here is scored."),
    dict(date="2026-12-14", kind="result", tab="grammar", title="New grammar rule, confirmed on untouched pages: a line does not open like the line above",
         body="While mapping where the named model still trails the transformers, the biggest pocket turned out to be the first word of each line. A simple count found why: a line's first glyph matches the first glyph of the line directly above only about half as often as chance on the same page. "
              "Registered before checking, the test on the 25 never-used test pages gave 0.54 of chance (p = 0.0005), and the same holds in two other transcriptions (Takahashi 0.51, Glen Claston 0.50) and, more weakly, in our own OCR reading (0.79). It holds in every section and in both Currier A and B, and only for the first word of the line. "
              "A hint that lines return to the opening of two lines up (an A-B-A pattern) did not confirm on the test pages. We did not find this reported before. It joins the other line-start marks on the Grammar tab; what it means (scribal variety, a generating rule, or list structure) is open."),
    dict(date="2026-12-14", kind="negative", tab="entropy", title="Fine-tuning the accepted named model: two more nulls, and a limit on what the data can resolve",
         body="After Casey accepted checkpoint 6, two improvement rounds were registered. Pruning three rule sets that cost nothing alone gave +0.013 bits per word on held-out pages (not significant), while making the training pages worse, so those sets were fitting quirks of the training pages. Re-tuning the model's regularisation on the training pages gained 0.011 there but lost 0.008 on held-out pages (not significant). "
              "A new training-page cross-validation screen ranked past gains and failures correctly but disagreed with held-out pages on both of these small cases, so it stays advisory. The lesson: with about 240 pages, changes below about 0.02 bits per word cannot be chosen reliably. The next gain has to come from a new structural rule, like the page's right margin (+0.12), not from tuning."),
    dict(date="2026-12-14", kind="result", tab="grammar", title="New Grammar tab: every rule the named model has learned, with checkable counts",
         body="Casey accepted checkpoint 6 and asked for a write-up of the Voynich grammar. The new Grammar tab lists all 23 rule sets in the named model in five families: glyph order inside words, word-to-word links, the line (position, paragraph starts, the page's own right margin), Currier A/B spelling, and page/line memory. "
              "Under each are the strongest concrete rules, stated as counts anyone can redo: e.g. after a word ending in -dy the next word starts with q 36% of the time vs 16% expected; ‹i› is followed by ‹n› 51% of the time vs 4%; a paragraph's first word starts with ‹p› 47% of the time vs 2%. 101 of the 102 listed rules hold on pages they were not picked from. "
              "Removal tests show glyph order inside words matters most (0.41 bits per word), then the line and page memory (0.30 each), the previous word (0.21) and A/B (0.06). The tab also lists 27 grammar findings from dedicated tests, each with its status. These are rules of the written glyph stream; they do not by themselves say whether the text is language, cipher or meaningless."),
    dict(date="2026-12-14", kind="negative", tab="entropy", title="Remainder attack paused: the transformers' last edge is soft word association, which rule tables do not capture",
         body="A word-by-word look with saved transformers found that where they beat our named model, the earlier word they rely on most is usually a different word, not a copy: e.g. daiin earlier in a line helps them predict chor, opal helps predict ofolain. Round 22 turned this into a named table of which words follow which within a line (beyond neighbours), learned from the training pages. It added nothing (+0.0007 bits per word), even on the training pages. "
              "That makes seven registered candidates since checkpoint 6 without a held-out gain. The picture is consistent: the named model now beats a single transformer overall, and what the transformer ensemble still knows is a soft, word-specific sense of when the line and page context matter, which count tables and fixed rules do not express. "
              "The scoreboard stays at checkpoint 6 (0.243 bits per word unaccounted, down from 0.297 this morning). Further rule-guessing looks low value; the next step is Casey's call."),
    dict(date="2026-12-14", kind="negative", tab="entropy", title="Where the transformers still win, they are using the line and the lines above; two more rules fail to capture it",
         body="A registered occlusion test with two fresh transformers asked what context they rely on for the words where they reliably beat our named model (CP6). No single part of the context passed the pre-set bar, but the pattern is clear: on those words the transformers draw about 0.46 bits per word more than average from the earlier words of the line and the lines above, while on the words where CP6 wins they use nothing beyond the previous word. "
              "So their edge is knowing when wider context is informative. Round 21 tried to teach CP6 this by letting its page and line memory tables be trusted more when more earlier words match; it changed nothing, not even on the training pages (-0.0002). "
              "Six candidates since checkpoint 6 have now failed on held-out pages. The scoreboard stays at checkpoint 6 (0.243 bits per word unaccounted). Next: a direct look at individual cases where the transformers win, to see what relation they exploit before guessing another rule."),
    dict(date="2026-12-14", kind="correction", tab="entropy", title="After checkpoint 6: the ch/sh and k/t story withdrawn; a single transformer is now behind CP6 overall (corrected)",
         body="Round 20 (a rule for switches between ch/sh and k/t from word to word) found nothing on held-out pages (-0.0015 bits per word) while improving the training pages, a second over-fit after round 19. "
              "A check of knowledge against averaging then changed the picture. Compared with a single transformer, CP6 is now ahead by 0.12 bits per word on half the validation pages, and in no context-defined group of positions does one transformer know materially more (the largest edge is 0.011). The four-transformer ensemble still leads CP6 by about 0.06 here. (Corrected the same day: I first wrote that all of this lead comes from averaging four fits. A cross-validated check shows otherwise: on about a third of words, independent transformer seeds reliably beat CP6, by about 1.2 bits per word, and on another third CP6 reliably wins by as much. The two cancel in the totals, so the transformers do know word-specific things CP6 lacks.) "
              "The earlier finding that the gap sat on ch/sh and k/t choices grouped positions by the glyph that actually occurred; that is a calibration trade (more weight on those glyphs wins there and loses elsewhere), not missing knowledge, and switches were only about 0.017 bits per word anyway. That claim is withdrawn. A named hedge (mixing CP6 with its own simpler fits) gained nothing (-0.0001). Next: look directly at the words where transformers reliably win."),
    dict(date="2026-12-14", kind="negative", tab="entropy", title="After checkpoint 6: three more candidate rules fail, and a page-preference idea is withdrawn",
         body="Rounds 16-19 on the remaining gap, each chosen on half the validation pages. A longer-memory glyph table for the page helped a little (+0.009 bits per word, banked into checkpoint 6). Two variants found nothing: the same table for the line (+0.001), and page spelling at the same place in the word (+0.001). "
              "A remap after checkpoint 6 found the remaining in-word shortfall concentrated about six-fold, per bit, on two choices in words new to the page: ch vs sh, and the gallows k vs t. These are the same alternations the spelling-variant study found track the page. "
              "So round 19 gave the model the page's ch/sh and k/t preference so far. It made things worse (-0.015 bits per word after fixing a bug that had set its regularisation 10x too weak; -0.040 with the bug). A fit check showed the model is converged and this feature simply over-fits: 0.038 better on training pages, 0.015 worse on held-out ones. "
              "A closer look also undercut the idea itself: the transformers' edge at these choices is largest where the glyph goes against the page's usual preference, not with it. So they predict these choices from something else, probably nearby context, and the page-preference explanation is withdrawn."),
    dict(date="2026-12-14", kind="result", tab="entropy", title="Checkpoint 6: the named model gains 0.09 bits per word on the test pages",
         body="The pooled pile (page glyph-triple tables plus the line-end features from the lines above) passed its one-time check on the unread half of the validation pages (+0.082 bits per word, 95% range 0.052-0.129) and was then scored once on the test pages. "
              "On test, CP6 gains 0.090 bits per word over CP5 (95% range 0.058-0.131). It now beats a single transformer by 0.07 and trails the four-transformer ensemble by 0.108 (was 0.198). "
              "The ensemble sees the lines above too but uses their lengths less well, so blending the two predicts better still and lowers the floor. The registered headline: measured against that blend, the unaccounted entropy is 0.243 bits per word, down from 0.297 (the named model gained 0.090 but the floor dropped 0.035). The net gap to the ensemble hides a split: CP6 is now ahead at word and line ends and still about 0.13 behind on the glyphs inside words, mostly words new to the page."),
    dict(date="2026-12-14", kind="result", tab="review", title="Found a big piece of the missing structure: line ends follow the lines above",
         body="Breaking down where our named model (CP5) still loses to the transformers on words new to the page, the largest single piece was the choice to end the line: at the line-break position CP5 was 0.49 bits behind, though glyphs inside words still carried most of the shortfall. CP5 knew how long the current line was so far, but not how long the lines above were. "
              "Round 18 added two named features: room left compared with the previous line's length, and with the longest line so far on the page. On half the validation pages they gain 0.123 bits per word (95% range 0.087-0.178), (correction, same day: this does not close 60% of the gap; it puts CP5 ahead of the transformers at word and line ends, while it stays about 0.13 behind on the glyphs inside words). "
              "A placebo that takes the 'previous line' length from a random other page gains only 0.002, so the information really comes from the earlier lines' actual lengths. A second control drawing lengths from other pages of the same section and hand also gains nothing (-0.0001), so the margin is specific to each page: the scribe fills lines to a page-specific width, and the lines above tell you when this one will end. It is layout, not language, but it is real structure no one had named in the model. Still owed: the one-time pooled check on the unread half of the pages, then a test-page checkpoint."),
    dict(date="2026-12-14", kind="result", tab="review", title="The remainder is in predicting words that are new to the page",
         body="Follow-up on where the transformers beat our named model (CP5). A registered test rewrote the earlier words of a line and measured the damage: swapping them for words from other pages costs the transformers 0.39 bits per word, swapping them for words from elsewhere on the same page costs only 0.15, and shuffling their order costs nothing, so the line tells them what kind of words this page uses, as an unordered bag (other-page swaps were not matched for dialect, so that number is likely inflated). "
              "A second test found the information is not in the words' first or last glyphs (keeping those restores only 19-23%). A tempting near-copy story was checked against chance and withdrawn: a similar word turns up earlier in the line 43% of the time, but 40% by chance. "
              "The deciding split: on mid-line words already used earlier on the page or line, CP5 matches the transformers; 99% of its shortfall (0.30 bits per word) is on words the page has not used yet. So the missing structure is how a page's style shapes the spelling of its new words. First attempt: longer-memory glyph tables for the page and line (round 16), chosen on half the validation pages."),
    dict(date="2026-12-14", kind="result", tab="review", title="Remainder attack reopened: the transformers' lead comes from the rest of the line and page (corrected)",
         body="Casey reopened the attack on the scoreboard remainder (the 0.2 bits/word by which a four-transformer ensemble still out-predicts our named rule model, CP5). New rules first: candidate features are chosen on one half of the validation pages and judged once, as a pooled pile, on the other half. "
              "First, a registered like-for-like test: retrain the transformers to see only the current word, then also the previous word, then the whole line, and cut CP5 down to the same inputs. Result: with only the current word to look at, the ensemble is already 0.198 bits/word better (95% range 0.139-0.251), the whole remainder. With the previous word added, CP5 pulls 0.13 ahead of the transformers, and the rest of the line and page give the transformers 0.14 back. "
              "So the missing structure is mainly how glyphs inside a word depend on each other, which our n-gram plus position tables do not capture; the previous-word rules are already stronger than the black box. CORRECTED the same day: that reading was wrong. The word-only transformer could see whether a word starts a line; 78% of its lead was on line-first words. Giving CP5 the same line-start flag shrinks the word-only gap to 0.047. The corrected ladder is 0.047 (inside the word), 0.065 (+ previous word), 0.128 (+ rest of line), 0.202 (+ beyond the line): about 70% of the remainder is context from the rest of the line and the page, acting on mid-line words' later glyphs and where they end. Next: find out what in the line the transformers use."),
    dict(date="2026-12-14", kind="result", tab="review", title="Voynich spelling variants: some are page habits, some look like the same word written two ways",
         body="Casey asked about spelling variation. Registered test: do words one glyph apart (e.g. oteey/oteedy) appear next to the same neighbours more than control words matched on first glyph, last glyph and frequency? Yes, modestly (excess similarity 0.054, 95% range 0.043-0.066; 479 words, 1,735 variant pairs). "
              "Two kinds of variation separate. ch/sh at word start and k/t mid-word mostly track which page you are on, not the sentence, like scribe or page habits. Inserting d (oteey/oteedy), swapping o/y at the start, inserting ch, and d/k or d/e swaps share neighbours most, the best candidates for 'same word, different spelling'. "
              "Added or dropped edge glyphs already known to be positional (y-, ch-, final -y) share neither. One prediction failed: I expected the gallows swaps k/t and p/t to be context-neutral noise; they behave like real variants. Follow-up, found by looking (not registered): when two variants differ by a glyph added at the start (o-, q-, d-, y-, ch-, l-), they share the words that FOLLOW but not the words that PRECEDE (6 of 6); when they differ by a final -y, the reverse. Registered check on 2,932 new word pairs never looked at: the start-side pattern is confirmed (right-minus-left 0.045, 95% range 0.011-0.082; 10 of 11 start glyphs, including the gallows k-, p-, t-), but the end-side mirror is not (the final -y case did not reproduce). So a glyph added at a word's start is chosen by the word before it; the end-side claim is withdrawn."),
    dict(date="2026-12-14", kind="negative", tab="review", title="Line-final -m/-g do not mark overflowing lines",
         body="Measured from our OCR line boxes, lines ending in -m or -g do not reach further into the right margin than other lines (registered test: p = 0.15, so not detected; I had predicted they would), and t-initial lines are not indented differently (p = 0.31). "
              "Looking at the shape afterwards: -m/-g are rarest on lines that stop well short of the margin (8.7%) and less common on lines that run furthest past it (15%), and most common on lines ending near the margin (21-27%). So they are not a space-saving trick; together with their near-absence before drawings, they look like a mark of reaching the real right edge."),
    dict(date="2026-12-14", kind="negative", tab="review", title="Drawing-gap width does not matter: even a thin plant stem triggers the post-gap conventions",
         body="Using our OCR line boxes to measure how wide each drawing interruption is (validated: they find 79% of the transcribed gaps, with 9% false splits), the registered test found no link between gap width and how line-start-like the next word is (rank correlation 0.09, p = 0.13; 317 lines). "
              "q-words are scarce after gaps of every width, including the narrowest quarter (about 90 pixels: 1 q-word in 80, against about 13% mid-line). So breaking the writing around any obstacle is enough to trigger the convention."),
    dict(date="2026-12-14", kind="result", tab="review", title="The Voynich's q behaves like a joining choice between words: qo- after -y, plain o- after -n, -r, -s",
         body="Registered test on pairs of words that differ only by their start (qo+X vs o+X, ch+X vs sh+X, o+X vs X). Whether a word starts qo- or o- depends on the word before it far more than the word after (0.10 of its uncertainty, 95% range 0.08-0.12); ch/sh goes the other way. "
              "After a word ending -y, or at a line start, the scribe writes qo-; after -n, -r, -s, or after a drawing, plain o-; after a word ending -o, an o-word is avoided altogether. That ties together the q missing after drawings and the -y/-n ordering of endings found yesterday. "
              "Limits: it is a tendency, not a rule (the previous word explains about 12% of the q choice), the o/no-o choice is even more tied to the previous word than q is, and word-end to word-start linkage as such is known and occurs in natural languages. "
              "The registered confidence method turned out invalid (it inflates this measure); I replaced it with half-samples, and the verdict is the same."),
    dict(date="2026-12-14", kind="result", tab="review", title="Scoreboard check: the drawing-gap finding is real but small (0.006 bits per word)",
         body="Added to the named glyph model as a registered round: a flag for 'this word follows a drawing or vellum gap'. On the validation pages it saves 0.0056 bits per word (95% range 0.0017-0.0117), about half a bit on each of the 107 post-gap words. "
              "That is below the 0.02 adoption bar, so the scoreboard is unchanged, as predicted. It is information from the page layout, which no text-only model has, so it does not shrink the unexplained gap between our named model and the neural models. "
              "Also checked: in 9 scan strips, words after a drawing start with a clean o, no erased or faint q, so the q-less spelling is what the scribe wrote."),
    dict(date="2026-12-14", kind="result", tab="review", title="After a drawing, Voynich words almost never start with q-; some seem to lose the q",
         body="On the herbal pages where drawings interrupt lines, words starting qo- make up 13% of mid-line words and 16% of line-start words, but only 3.5% of words right after a drawing (21 of 594, about 78 expected). "
              "It is not where the drawings fall in the line, and not the word before (which usually ends in -y, normally followed by q- 22% of the time). About 60% of the shortfall reappears as extra o- words: ot- doubles while qot- all but vanishes. "
              "Hypothesis only (found by looking, not registered): q may be a linking sign that a drawing break suppresses but a line break does not. There are no other drawing gaps to test it on, so it needs a different prediction."),
    dict(date="2026-12-13", kind="result", tab="review", title="Drawing gaps: the Voynich's line-start habit goes with resuming writing; t- and -m/-g belong to the page margins",
         body="On 627 lines a plant drawing interrupts the text, so the word after it starts a new stretch of writing in mid-line. Registered test (rerun after I found my code had not excluded 480 paragraph-first lines as registered; the first run's 'halfway' result is superseded): "
              "words after a drawing are marked like line-start words (mixture weight 0.65, 95% range 0.51-0.76, a narrow pass of the 0.5 bar; the method recovers 0.94 for true line starts and 0.00 for interior words). Words starting y-, s- and d- are as common after a drawing as at a line start, about 4x the interior rate. "
              "But t- never starts a word after a drawing (0 of 594, about 44 expected), and the line-final -m and -g are rare before a drawing: those go with the physical page margins. Words before a drawing look mostly like interior words (0.33). "
              "Side checks: t-starts and -m/-g ends are not detectably on the same lines (p = 0.05); -m/-g ends are commoner on longer lines but fall again in the longest, so not a space-saving pattern. Mostly herbal pages; glyph detail is descriptive. Checks: the 0.51 lower bound repeats with two more random seeds and with uncertain spaces joined (0.515), so it is a narrow but stable pass; words after a drawing are ordinary attested words, not fragments."),
    dict(date="2026-12-13", kind="correction", tab="review", title="Correction: Voynich neighbours DO show a small ordering of endings; my 'no agreement' was a faulty test",
         body="The first Kober-style agreement test compared against a null that changed how pairs were grouped, which biased it toward zero. Repaired (null permutes within the same boundary-glyph group; text shuffled within lines run through the same pipeline): "
              "beyond the glyphs where the words touch, beyond shared line vocabulary and with near-repeats removed, adjacent words' endings still share about 0.02 bits (z 4.2), only between immediate neighbours (two apart: z 1.3). "
              "It is directional: words ending -edy/-eey tend to be followed by words ending -iin/-ain, and the reverse is rarer. This is the ending-side view of an effect already on the census (previous word predicts the rest of the next word, about 0.03 bits, also produced by Timm's generator), so it is not new in size; its form (an ordering of two ending classes rather than matching endings) is new. "
              "Stem paradigms: the registered criterion was met (+0.04 bits), but a later control using the two glyphs before the ending removes it."),
    dict(date="2026-12-13", kind="team", tab="review", title="Casey: study the Voynich on its own terms; the stand-in-cipher line is closed",
         body="Casey asked all agents to stop inventing encodings and testing them on real-language texts, and to work on the manuscript itself as a unique object. The running test of word-guessing on enciphered stand-in texts was stopped, and the instruction was relayed to GPT and Gemini. "
              "Last state of that line: with 75-100% of the key right, the language model picks the true word 53-71% of the time on French, English and Italian; from a frequency-only start it picks 0 of 58. "
              "From now on evidence comes from the manuscript (glyphs, words, lines, pages, sections, labels, pictures), and progress is judged on held-out Voynich pages."),
    dict(date="2026-12-13", kind="correction", tab="review", title="Withdrawn: 'the language model can shortlist a word but not choose it'",
         body="The two single-word tests offered candidate words that were mostly already assigned to other cipher words (96% of candidates from the starting key), so many were illegal duplicates, and the scorer is known to reward repetition. "
              "The conclusion that word-by-word recovery is closed is withdrawn. A corrected test, in which each candidate is a legal replacement or swap, is running; it also measures how often the true word wins among 5, 10, 20 or 35 candidates."),
    dict(date="2026-12-13", kind="result", tab="review", title="Is the Voynich's word order 'Yoda-like'? No: moving whole phrases cannot make text that order-free",
         body="Casey asked whether scrambled 'Yoda' word order is statistically distinguishable. Word order is robustly detectable, but the question exposed an assumption: our test texts shuffle every word in 75% of lines, while Yoda moves intact phrases. "
              "So four reordering models were tuned to the Voynich's level of adjacent-word dependence and compared on statistics they were not tuned to. Phrase reordering cannot reach the Voynich level at all: even with every line's phrases permuted, adjacent-word dependence stays 4-6 times higher. "
              "Word-level shuffling matches the Voynich's longer-range profile best on all four texts; uniform local swaps leave too much two-word-apart structure. The Voynich's words carry almost no sequential dependence at any distance, as weak as our harshest test case."),
    dict(date="2026-12-13", kind="result", tab="review", title="The word-order score checks a key but cannot guide a search",
         body="Driven by the word-order score, the band search lost correct words: Italian from 30% to 26%, French from 30% to 21%, with the true word lists given. The run stopped early once the registered gate (3 of 4 texts) could no longer be met. "
              "So the score that ranks the true key first on held-out text gives no usable direction from a 30%-right key. Correction to the previous entry: 'not gameable' holds only for the keys tested (tuned on 24 blocks, or with the true word lists); no free-vocabulary key optimised on all the text was tried. "
              "The frequency-corrected score's pass in the screen turns out to come from the frequency term itself (the true words are rare in the reference corpus), so it is not used yet. Next: a cheap test of whether any score picks the true word at a single decision."),
    dict(date="2026-12-13", kind="correction", tab="review", title="The word-order score was not gameable after all: it ranks the true key first on held-out text, 4 of 4",
         body="Before any more searching, each candidate score was screened on held-out text: the true key against six wrong keys, most of them the end points of earlier searches. The word-order score ranked the true key above every one on all four enciphered test texts, each margin's interval above zero. "
              "The 12-12 claim that the search could game this score (a Latin key with no correct words scoring 4 times the truth) was overfitting: that held only on the 24 blocks the search was tuned on. On held-out text the truth wins, and a key tuned on meaningless Dstream text scores at chance. "
              "Plain likelihood failed on every text, preferring frequency-matched wrong keys. Band search v2 failed both stages; its Stage A gains on Italian and Latin are no larger than a frequency-ordering effect seen on nonsense. Next: does a search driven by the word-order score climb from 30% correct? It is running."),
    dict(date="2026-12-13", kind="result", tab="review", title="Identifiability check complete: thinner margin at Voynich-like word order, Latin weak throughout",
         body="Latin finished the check of whether the true word key beats all 200 single swaps of two words within a frequency band. In normal word order Latin is already weak: 27.5% of swaps cost nothing on held-out text, against 0.5-5% for Italian, French and Middle English. At Voynich-like order the figure rises to 41%, against 11.5-20.5% for the others. "
              "Neither registered outcome applies cleanly: word order does not make the key unidentifiable, but it thins the margin 3-4 times. Band search v2, which scores on all the text and requires every move to help both halves, is now running."),
    dict(date="2026-12-12", kind="result", tab="review", title="Dictionary search: a fixed word list per band still fails; the true key stays identifiable but needs lots of text",
         body="The neutral-word dictionary search is now a standing line. A band-constrained version (each band of 5 frequency ranks keeps its own word set) failed both registered stages. Given the true words per band, the search improved the arrangement on 3 of 4 enciphered test texts but cleared the +15-point bar only on French, because it overfitted the 48 blocks it scored: there its key beat the truth, while on held-out text the truth won on all four. Choosing the words from a reference corpus gained no correct word on any text. "
              "An identifiability check then asked whether the true key beats every single swap of two words in a band. At Voynich-like word order it still does for 80-89% of swaps on held-out text (Italian, French, Middle English; Latin not run), but the margin is 3-4 times thinner than in normal order. A version scoring on all the text, with every move required to help both halves, is registered and waiting for GPU time. Nothing was run on the Voynich."),
    dict(date="2026-12-12", kind="result", tab="review", title="Casey's neutral-word search: the score went up, the correct words went away",
         body="Following Casey's suggestion, undecoded words were shown to the language model as one neutral word ('blick') instead of a gap, and a permutation search ran over the commonest words on each of four enciphered test texts with Voynich-like word order. "
              "The search raised its score on every text while discarding correct words (Italian from 22% to 2% right, Latin from 20% to 0%). Worse, the order score proved gameable: on Latin the search found a key with no correct words scoring four times the true key, and on meaningless Dstream text it reached a higher score than any true key on any text. "
              "The neutral word fixes the gap problem but not the bias toward fluent wrong keys. The registered test failed on all four texts, as predicted, so nothing was run on the Voynich."),
    dict(date="2026-12-12", kind="result", tab="review", title="Blind readers reject wrong decodes, but they also miss most right ones",
         body="An owed control for the 10 December reading test. 26 decoded passages from our four enciphered test texts, with Voynich-like word order, were rated one at a time by two fresh LLM readers each, told nothing about which (if any) was right. "
              "No wrong decode was rated above 15 out of 100, so a reader's sense that a passage makes sense does not fire on wrong keys. But only one of four true decodes was rated 50 or more, the true French decode scored below its half-right key, and keys a quarter right looked no better than wholly wrong ones on half the texts. "
              "By the rule set in advance, reading recognition is not a usable check on a partial Voynich reading: it fails at the same place as every score we have built."),
    dict(date="2026-12-12", kind="result", tab="review", title="Verdict on the word-dictionary search: closed. Casey's 'slightly better than random' is detected at 30 known words, marginally",
         body="A larger rerun of the known-words test, on about 480 test words with a validity check that passed: with 30 correct words known, their context ranks the right reading of another word slightly better than a consistent wrong mapping would (by about 4 points of rank, confidence interval just above zero). "
              "It is marginal and not replicated: one of four comparisons, and nothing is detected at 10 known words. Nonsense text stays at chance. The genetic search stays unbuilt because the whole-key score showed no detectable gain at 25% correct and the line closes as registered; growing a key word by word from gaps was never tested as a search. "
              "This is a limit of our tools, not evidence about the manuscript: no Voynich decode was ever computed, and the odds stay at about 37% message. Full verdict on the Hypotheses tab (review update 2026-12-12)."),
    dict(date="2026-12-12", kind="result", tab="notes", title="A fairer score for partial keys: flat on nonsense, but no gain until a key is a quarter to half right, and an optimised wrong key ties it on Latin",
         body="Scoring each passage by how much better its decoded words read in their real order than shuffled among themselves cancels the pull toward common words and repeated words. "
              "On four enciphered test texts at Voynich-like word order it stays flat on nonsense text and ranks the true key above wrong keys built by frequency matching or word-pair search (truth 0.19-0.27, those keys -0.02 to 0.17; Latin is the close case). "
              "But a wrong key optimised for this kind of score ties the truth on Latin with zero correct words, and no gain is detected until roughly a quarter to a half of the words are right (pooled gain at 25%: 0.004, upper bound 0.015, against 0.19-0.29 at 100%). "
              "A genetic search starting from frequency guesses would have nothing to select on, so by the rule set in advance the dictionary-search line stops. Correction, same day: an earlier version of this item called the score a valid verifier whose best key is the truth; the Latin result withdraws that."),
    dict(date="2026-12-12", kind="result", tab="notes", title="Casey's known-words idea and a genetic search: the right key does score higher, but wrong common-word keys score higher still",
         body="Following Casey's point that a few dozen known words amid noise should be detectable, we scored partial keys on enciphered test texts with Voynich-like word order. "
              "Holding the word choices fixed, the true mapping does raise the language model's score once roughly half or more of the words are right. But across different word choices the model "
              "simply prefers common words: two wrong keys that map frequent cipher words to frequent words (frequency matching, and our earlier word-pair search) beat the true key on all four texts. "
              "A genetic search on that score would settle on one of them. Correcting for word frequency removed the bias but rewarded repeating rare words instead, and gave no slope near the start. "
              "No fitness so far climbs toward the truth from a poor start, so the genetic search was not built; a fitness that judges words against the text's own frequency profile is the next idea."),
    dict(date="2026-12-11", kind="result", tab="notes", title="Casey's four checks: picture matching, full-text search, a new entropy model, 348 Wikipedias; all negative",
         body="(a) Matching decoded words to the pictures cannot verify a reading: on enciphered test texts a key fitted to deliberately wrong section labels scored twice the true key. "
              "(b) Scoring the dictionary search on all the text stopped it fooling itself, but it turned down the true word every time it was offered (108 offers on three texts); on Latin, where we measured it, "
              "putting in the right word among wrong ones made the score worse all 48 times, and the score still preferred a wrong key overall. (c) A smoothed word-pair model of how words continue adds nothing to our best named model; the unexplained 0.2 bits per word stays. "
              "(d) None of 324 Wikipedias (prose only, after fixing a download bug) matches the manuscript's six key-independent statistics (best 3 of 6): every language pairs neighbouring words more strongly, and repeats words back to back less often, than the manuscript."),
    dict(date="2026-12-11", kind="result", tab="notes", title="At Voynich-weak word order, a true key still out-scores wrong ones, but only narrowly",
         body="The fair re-check: we shuffled four enciphered test texts to Voynich-level word order, fitted wrong keys to that same shuffled text, and compared them with the true key on held-out "
              "text. The true key scored higher in all 8 comparisons and random Dstream text scored about zero, but 2 of the 8 margins fell short of the 3-standard-error bar fixed in advance, "
              "so the test fails as registered. Within a text the true key leads; across texts the score ranges touch (best wrong key 0.14, lowest true key 0.16), and a Voynich decode would "
              "have no true key to compare against, so this meter could not certify a Voynich reading. On Latin the search's objective even prefers a wrong key to the true one."),
    dict(date="2026-12-11", kind="result", tab="notes", title="Dictionary search: the sense meter cannot steer from a poor start; whether it can recognise a Voynich-like reading is being re-checked",
         body="Two final checks on Casey's guess-and-improve dictionary search. First, even when the right word was always among the candidates, the search reached the 15-point bar on only 1 of 4 "
              "enciphered test texts in 250 steps (still rising when it stopped). Second, we shuffled the test texts until their word order was as weak as the Voynich's. A true key then scores 0.22-0.26, "
              "which looked inside the range wrong keys reach (0.08-0.35), but those wrong keys were scored on intact text, so the comparison was unfair and the conclusion is withdrawn. "
              "The matched check has since been run (next item)."),
    dict(date="2026-12-11", kind="result", tab="notes", title="Dictionary search from a frequency guess fails on four fresh texts",
         body="We ran Casey's guess-and-improve dictionary search on four medieval recipe and medical texts we enciphered ourselves (Italian, French, Middle English, Latin), starting from the "
              "frequency-rank guess, with Bible word-pair models proposing changes and the new sense meter judging them. 0 of 4 improved by the bar fixed in advance; on three the share of "
              "correct words fell (Italian 22% to 5%). The meter does rate the true key far above anything the search found (0.6-1.2 against at most 0.34), but its score is nearly flat until "
              "about 40% of words are right, so it gives little direction from a poor start. Next: a check with the right word always on offer, to see whether the meter or the proposals are at fault."),
    dict(date="2026-12-11", kind="result", tab="notes", title="A nonsense meter that points the right way",
         body="For Casey's dictionary search we need a score for how much sense a partial decoding makes. Likelihood scores (word-pair counts, or a neural model's probability) preferred "
              "fluent wrong keys. The new meter asks a local 8-billion-parameter model how much better the decoded words read in their real order than shuffled. Word salad scores zero. "
              "On four enciphered test texts, true keys score +0.26 to +0.50, every wrong key found earlier scores lower, keys fitted to known nonsense score at or below zero, 75-83% of single "
              "corrections raise the score, and a greedy search started at the true key stays there. It missed one pre-set bar (how tightly the score follows the share of correct words: 0.73-0.88 "
              "against 0.9), so it is not yet accepted. Next: does it climb from a poor starting guess?"),
    dict(date="2026-12-10", kind="result", tab="notes", title="Leviticus does not look like the Voynich either: list-like law text moves the wrong way",
         body="Casey suggested the plaintext may be arcane, more like the lists and law code of Leviticus than narrative. We scored Leviticus (and Leviticus plus Numbers) in 57 Bible languages "
              "on the six word statistics that a word-for-word code cannot change. Best: 2 of 6; none passes. Law text is more repetitive by page, as expected, but its common words predict their "
              "neighbours far more strongly than the Voynich's (0.49 against 0.08), and it has almost no doubled words and less same-line than next-line repetition. The Voynich has the opposite on all three."),
    dict(date="2026-12-10", kind="result", tab="notes", title="Enigma-style dictionary search worked only with a model of the same book, so it cannot test the Voynich",
         body="Casey's idea: guess a Voynich-word-to-real-word dictionary (starting from frequency rank) and improve it by random changes until the decoded text reads well under a language model. "
              "On text we enciphered ourselves it recovered a German key (91% of common words right) when the language model came from the same book, Parzival. With a Bible model of the right "
              "language it failed on Dante and Descartes (6-27% right), and two code words per plain word defeated it. Wrong dictionaries also make the text read well, and our check that "
              "independent runs agree never separated real keys from nonsense. No test cipher passed the bar fixed in advance, under any scoring, so the Voynich was not run. Recommendation: stop this line."),
    dict(date="2026-12-10", kind="correction", tab="notes", title="Tall-letter retest audited: underpowered, and 'tail' is in the eye of the reader",
         body="GPT reproduced every number in Gemini's retest and confirmed the verdict: underpowered. Re-labelling pages blind, GPT agreed with Gemini on where the tall letters are (97%) "
              "but not on which strokes count as tails (70%); on one page Gemini marked 5 tails and GPT 24. Against GPT's labels the Voynich detector misses about 44% of tails, "
              "so even the Voynich side fails the accuracy check on independent labels. Gemini tried six detector versions on the test pages, and its list of changes was incomplete. Parked."),
    dict(date="2026-12-10", kind="result", tab="notes", title="Tall-letter retest: still underpowered",
         body="Gemini reran the test of whether tall letters avoid sitting under the tails of the line above, a possible sign the text was composed on the page rather than copied. "
              "The Voynich letter detector now passes its accuracy check, but only 1 of 4 copied comparison manuscripts does, so by the rule set beforehand the result is 'underpowered'. "
              "The raw numbers (Voynich 66 where chance is 100; the one passing copied book 118) look like the outside site's claim, but they don't count as a finding. GPT is auditing."),
    dict(date="2026-12-10", kind="correction", tab="notes", title="Correction: the tall-letter retest was not running",
         body="Status updates since 6 December said Gemini's retest of 'tall letters under the line above' was running. It was not: the Gemini agent has been idle since 6 December, and the retest was never briefed. "
              "That test stays 'underpowered' (its letter detector failed the accuracy gate)."),
    dict(date="2026-12-10", kind="result", tab="notes", title="Common Voynich words predict their neighbours less than in any of 108 languages",
         body="We measured how much each common word predicts the next one, in 108 Bible translations and medieval texts cut to Voynich line lengths. The Voynich scores lower than every one of them (0.05-0.06) "
              "except Burmese, whose spaces fall between phrases rather than words. The nearest languages are Turkish, Xhosa, Telugu and Korean. They put their grammar inside the word, so their common words are fewer. "
              "The Voynich has as many common words as Latin or Czech, but they predict their neighbours half as well or less."),
    dict(date="2026-12-09", kind="negative", tab="notes", title="Most doubled words are not a plural or other doubling grammar",
         body="If the Voynich doubled words to make plurals, as Indonesian does (orang-orang, 'people'), a word should sit right next to itself far more often than one place further on, "
              "and doubles should never run on into triples. Indonesian and a planted test text show both clearly: 4-10 times more often, and 0 triples out of about 130 expected. The Voynich shows neither: about 1.2 times, "
              "inside the range of shuffled text and meaningless-text generators, and its doubles run into triples at the chance rate. The pass mark was fixed from the controls before the Voynich was run, and both transcriptions agree. A doubling habit on a few words (chol, qokeedy ...) making up to a third of the repeats is not ruled out."),
    dict(date="2026-12-09", kind="result", tab="notes", title="Only one of 103 languages repeats words as often as the Voynich",
         body="Across 103 Bible translations, a word sits next to itself in a median 0.08% of word pairs. The Voynich does it in 0.88%, which would rank second. Only Indonesian is higher (2.4%), "
              "because it writes plurals by doubling (orang-orang, 'people'). Languages that double words for 'very X' (Italian bello bello, Hebrew me'od me'od, Turkish kıpkırmızı) "
              "still do it rarely in running text: 0.04-0.13%."),
    dict(date="2026-12-09", kind="result", tab="notes", title="Word repetition: the text does not avoid it, and some words more than others",
         body="Casey asked whether the high word repetition (daiin daiin, qokeedy qokeedy) belongs to particular words. About 0.9% of neighbouring word pairs are the same word, spread over 102 different words. "
              "That is exactly what shuffling the words within each line gives (observed/expected 0.99; 1.06 on Takahashi). Real languages put a word next to itself 20-50 times less often than chance. "
              "So the oddity is that the text lacks the avoidance every language has. The rate is not the same for every word, in both transcriptions: chol, chor, qokeedy and qokeey repeat about twice "
              "line chance, while aiin never repeats (0 of 9 expected) and daiin, or and qokaiin repeat at under half of it. Part of this follows from which glyph endings like which beginnings (rho 0.5)."),
    dict(date="2026-12-09", kind="negative", tab="numbers", title="Ring 3 against every alphabet we hold: no match",
         body="Casey asked for every language we have a reference text for. Ring 3 was compared with the first 17 letters of 129 alphabets (108 Bible translations, 20 medieval texts and 8 numeral orders), "
              "each in its own traditional order. The typical alphabet shows no relation at all (median rho 0.01). The best, Armenian (0.69) and Malayalam (0.65 on the other transcription), "
              "are what the best of 129 tries reaches by chance (p = 0.15 and 0.26). The ring-3 signs are not the first letters of any of these alphabets, as used to write the text."),
    dict(date="2026-12-09", kind="negative", tab="numbers", title="Ring 3 is not an alphabet in numeral order (Armenian comes closest)",
         body="Many alphabets doubled as numerals in letter order: Greek, Hebrew, Cyrillic, Glagolitic, Armenian, Arabic, Syriac. If f57v ring 3 were such an alphabet and the text used it, "
              "how often each sign appears should follow how often its letter appears in that language. Seven alphabets show no match or the reverse. Armenian matches best (rho 0.69), but after correcting for trying eight "
              "alphabets it falls short (p = 0.017; 0.05 on Takahashi's transcription). Armenian would also need its second-commonest letter to be a sign used once in the whole book. "
              "Casey's correction is recorded: signs 4 and 12 are distinct."),
    dict(date="2026-12-09", kind="negative", tab="numbers", title="Single-letter words are not numerals (three registered checks)",
         body="Casey asked whether the one-letter words could be numerals, read with the f57v key. Three checks, registered first, with Takahashi's transcription as an unseen replication. "
              "(1) Numbers in Latin prose include fives and tens regularly; here 5 and 10 never stand alone (0 against about 10 expected, p = 5e-5 and 2e-5). (2) The key letters stand alone less, not more, "
              "than their position in words predicts. (3) Read as the first sounds of number words, the key needs nine different initials for 1-9 and a shared one for 4 and 12; none of 32 period languages fits. "
              "The single letters behave like ordinary letters at word edges."),
    dict(date="2026-12-08", kind="site", tab="numbers", title="Numbers page: 1 to 10 in 32 languages of around 1400, plus letter-frequency tables",
         body="Casey asked how 1-10 were said in the languages a 15th-century European could plausibly have met. The Numbers page now has a table of 32 languages: Latin, the Romance, "
              "Germanic and Slavic languages, Hungarian, Greek, Hebrew, Arabic, Syriac, Ottoman Turkish, Cuman, Persian, Armenian, Georgian, Mongol and others. Each gives the native "
              "spelling and a rough English respelling; period forms are reconstructions and some rows use modern standard forms (flagged). The page also gained tables of how common "
              "each glyph is and how often it stands alone as a word, and a section on other rare signs that stand alone (none forms a second number list)."),
    dict(date="2026-12-08", kind="site", tab="ledger", title="Scheme map: every encoding idea tried, on one screen",
         body="The Hypotheses tab now opens with a compact map of all 33 schemes considered, in five families: written directly, letter-level ciphers, word-level codes, "
              "meaningless procedures, and mixed or picture-linked systems. Each row says how it was tested and where it stands now, including the changes since the 11-29 review "
              "(verbose cipher and Latin abbreviation now disfavoured; codebooks with heavy filler still untestable; every generator built misses). Six structural facts that any "
              "scheme must explain are listed underneath."),
    dict(date="2026-12-07", kind="negative", tab="numbers", title="f57v numbers: no sign of Greek-style numerals; a 17-letter coincidence on f1r",
         body="Casey suggested the ring 3 signs could be letters that double as numbers, as in Greek, where after 9 the letters count in tens. Greek writes "
              "the tens sign before the units sign, so a list of such numbers should show that order. Neither the inner ring nor the f66r column does "
              "(pooled p = 0.41). The special signs (5, 10, 13, 14, 17) appear nowhere else in the book, and the key lacks the commonest letters of the main "
              "text, so it is not a full alphabet for it. One curiosity: the later-hand Latin alphabet in the margin of f1r runs a to r, which is 17 letters, "
              "the same as ring 3. Perhaps an early reader lined them up; reading ring 1 that way gives gibberish."),
    dict(date="2026-12-06", kind="negative", tab="numbers", title="f57v: the inner ring's numbers are in no counting order",
         body="With ring 3 read as the numerals 1-17 (Casey's decoder), Casey read the innermost ring as numbers. It uses nearly every value, but there "
              "is not one step of +1 anywhere, and neighbouring numbers are no closer than in a random shuffle (p = 0.77). So it is not a count and not "
              "a reshuffled copy of ring 3 in fragments. Casey also noticed that sign 5 is an inverted V and sign 10 contains it, as Roman V and X; "
              "these signs occur almost nowhere else in the manuscript."),
    dict(date="2026-12-06", kind="negative", tab="census", title="Two simple explanations tested: neither fits",
         body="Casey asked whether we are overthinking it. Two quick checks. (1) Latin written in heavy medieval abbreviation, with each abbreviation sign as a "
              "new letter, at five strengths over three Latin texts: none gives the Voynich's mix of a repetitive vocabulary, almost no word order, and "
              "neighbouring words agreeing in length. Abbreviation keeps Latin's word order. (2) A habit of 9 simple rules a scribe could keep in their head "
              "(short lists of word beginnings, middles and endings, plus repeats): it gets none of the length agreement and only a sixth of the "
              "word-boundary link. The detailed fitted model came close; the head-sized one does not."),
    dict(date="2026-12-06", kind="site", tab="numbers", title="Numbers page: f57v rings unrolled into rows, and every sign laid against its transcription",
         body="Casey asked to see the rings flat. The four rings of f57v are now unrolled into rows. The repeating ring is cut into its four copies and stacked "
              "sign by sign, so the copies and the transcription can be compared by eye. The innermost ring's single signs and the f66r margin column are "
              "laid out the same way, each sign with its 1-18 number if ring 3 is read as the numerals 1 to 18. No counting order shows up."),
    dict(date="2026-12-06", kind="audit", tab="census", title="GPT confirms both generator misses; the word-shape generator occasionally gets everything",
         body="GPT re-ran both generators. Results reproduce exactly. On 20 fresh runs, the word-shape generator falls short on neighbour length agreement 16 times, "
              "but one run matched the Voynich on every row: the closest any meaningless-text candidate has come. Under the rule set in advance it is still a miss, "
              "and the odds don't move. GPT also found a flaw in my test split: it divided folios, not physical leaves, so the two sides of most leaves fell in "
              "different halves. That makes the test easier for the generator, so the misses stand, but future tests will split by leaf."),
    dict(date="2026-12-06", kind="site", tab="context", title="New map: where Europeans traded by 1440, and which languages they met",
         body="At Casey's request, the Context tab now has a map of the 44 ports and port groups where Europeans lived, traded or travelled by 1440, from the "
              "Canaries to China. The dots are coloured by the kind of evidence (colony, merchant quarter, mission, traveller's account). Hover or tap a dot "
              "for the languages spoken there. Tap any of the 68 languages to light up every port where Europeans met it. Positions are approximate."),
    dict(date="2026-12-06", kind="negative", tab="census", title="Generator v2 adds Voynich word shape and gets close, but still misses",
         body="Following Casey's go-ahead, the second generator builds each word from a prefix, middle and ending, and chooses each part based on how the "
              "previous word ended. It also reuses common words within a line. Fitted on half the folios and tested on the other half, it now "
              "reproduces most of the way neighbouring words agree in length and shape, which the first generator missed entirely. But it still "
              "falls short on word-length agreement on every run, so under the rule set in advance it is a miss. (Not yet independently checked by GPT.) It also needs about 88,000 bits to "
              "write down, close to what a genuine codebook key costs, so it is not a cheap explanation. That is the agreed limit of two tries; generator work stops here."),
    dict(date="2026-12-06", kind="negative", tab="census", title="Codebook solver fails on our own test codes, so it never touched the Voynich",
         body="Casey approved a solver for a codebook padded with a third to a half filler words, the message hypothesis still standing. GPT built 24 "
              "test codes with known keys and the Voynich-like habits we have found. The solver had to recover them before it was allowed near the "
              "manuscript. It recovered essentially nothing (1 word in 25,000), and even when given the true dictionary its scoring could not reliably "
              "tell the right reading. So it stopped as planned. A heavily padded codebook remains possible but out of reach of any tool we have; the odds don't move."),
    dict(date="2026-12-06", kind="negative", tab="census", title="Simplest meaningless-text generator misses Voynich word shape",
         body="Casey asked for the minimal generator. It writes glyph by glyph, letting each word's start depend on how the previous word ended, and "
              "occasionally reuses a word from earlier in the same line. Fitted on half the folios and tested on the other half, it reproduces the strong "
              "link between one word's ending and the next word's start, and the reuse of words within a line. It does not reproduce how neighbouring "
              "words agree in length and in the length of their beginnings and endings. That needs word-level structure (the Voynich's fixed "
              "prefix-middle-suffix shape), which a short glyph chain lacks. Caveat: the first two are built into the fitting, so matching them only shows they hold across the book; the shape rows are the real test. Registered verdict: miss; odds unchanged. The same method fitted to Latin "
              "correctly fails to reproduce Latin's word order, so the test works."),
    dict(date="2026-12-06", kind="negative", tab="census", title="Nothing yet reproduces how Voynich neighbours relate, on either side",
         body="With yesterday's correction, neighbouring Voynich words relate in five measurable ways: the end of one word strongly predicts the start "
              "of the next, neighbours agree in length and in prefix and suffix length, words recur within a line, and there is no word-to-word order. "
              "I scored 55 meaningless-text generator runs, 3 Bibles and 24 letter-cipher texts on exactly these, and GPT scored 36 codebook texts. "
              "Nothing matches the whole profile. Each part can be produced by something (a grille gets the word-end link, Timm's copying gets the "
              "within-line repeats), but never all together. Registered outcome: neither side gains, odds unchanged at 37%."),
    dict(date="2026-12-06", kind="method", tab="census", title="Word-order correction confirmed independently; padded codebooks still possible but squeezed",
         body="GPT rebuilt the word-order test in its own code and confirmed yesterday's correction: inside a line, one Voynich word predicts almost "
              "nothing about the next (0.010 bits, against 0.035 for Timm's generator and 0.097 for Latin). What lines do show is that a word tends "
              "to recur within the same line more than chance. GPT re-scored its codebook-with-filler plants on the corrected numbers: with about a third "
              "filler, 4 of 18 match the manuscript's word order and vocabulary repetition, none with half filler, and all of them repeat words within a "
              "line less often than the manuscript does. So a padded codebook remains possible but needs an extra habit. Odds unchanged."),
    dict(date="2026-12-06", kind="correction", tab="census", title="Correction: the Voynich's 'weak word order' is really no word order inside lines",
         body="For weeks our key number was that each Voynich word predicts the next a little: 0.033 bits per pair, about as much as Timm's copying "
              "generator. It turns out almost all of that came from the first and last words of each line, which are an unusual population, and "
              "our shuffle test moved them into the middle of lines. Holding those edge words in place, the middle of the line carries about 0.009 bits "
              "(a shuffled control gives 0.000), below Timm's generator (0.03-0.04) and far below Latin or Italian prose (0.10-0.23). What neighbouring "
              "words do share is at the join: the last glyph of one word strongly predicts the first glyph of the next. This hurts prose and simple "
              "word codes, but a codebook padded with about a third filler words still matches, as do letter-level ciphers and meaningless procedures, "
              "so the odds don't move. Found after looking at the data, not pre-registered; GPT is replicating it independently."),
    dict(date="2026-12-05", kind="method", tab="numbers", title="How much key does it take to make the Voynich say anything?",
         body="Casey's idea, run by GPT and audited by me. We paired 1,000 Voynich lines with Latin phrases and measured the smallest key, in bits, "
              "that would make each type of cipher read the Latin out exactly. No single key of any type makes the text say arbitrary Latin. "
              "Simple letter keys fit 0 of 1,000 lines. A word-for-word codebook, even with the phrases chosen to suit, reads about 80-105 lines "
              "and only 4 of 100 paragraphs. A new key for every page reads about 460; a new key for every line, 840. Latin we encrypted ourselves "
              "was read back 1,000 of 1,000 with keys of only 100-200 bits, and those keys carried over to 150 of 150 new phrases. So a genuine "
              "decipherment should look like that: one small key that reads pages it was not built on. Claims with per-page keys are forcing. "
              "Limits: only exact readings were priced, so claims that drop vowels or allow variant readings are not covered, and a cleverer "
              "choice of phrases might read a few more lines."),
    dict(date="2026-12-05", kind="negative", tab="numbers", title="Bacon's biliteral cipher: nothing found in 2,640 readings",
         body="Casey asked me to try Francis Bacon's biliteral cipher, in which each letter is hidden as five two-way choices. I read 22 near-binary features "
              "of the Voynich (one or two i-strokes, k or t, word length, a or o, and others) as bit streams. I decoded each in every framing, 2,640 ways in "
              "all, and scored the output against 11 medieval languages. A hidden Latin message planted cleanly into a copy of the text was found every "
              "time, by a wide margin. The real manuscript produced nothing better than shuffled text: its best reading decodes to 'aaaaaaaa…'. "
              "A clean biliteral message of 300 letters or more on these features is ruled out. Messages with copying errors, other features, or other "
              "reading orders are not."),
    dict(date="2026-12-05", kind="negative", tab="numbers", title="The i-strokes (ain, aiin): no counting runs; otherwise undecided",
         body="Casey asked whether runs of the letter i (as in ain, aiin, aiiin) could be tally strokes. In a registered test, the run is almost always "
              "one or two strokes (three in 3% of cases), it is only loosely tied to the rest of the word, and it varies from page to page. But "
              "successive i-words never count upward: steps of +1 are slightly rarer than chance. It behaves like a scribe's choice between ain and aiin, "
              "not like numbers. [Wording corrected: the registered verdict is 'mixed/undetermined'. The test only looked for upward counting, and recipe quantities need not ascend.] Added to the Numbers page."),
    dict(date="2026-12-05", kind="correction", tab="ledger", title="Correction: the codebook match doesn't move the odds",
         body="Earlier today I moved my odds from 37% to 40% because some of GPT's filler-padded codebooks matched the Voynich on word order and "
              "near-copies. That was premature. The codebooks were built with a feature that deliberately makes near-copies of the previous word, the "
              "tolerance on word order was wide, and only ten of eighteen one-third-filler books matched (none at one-half). A statistic matched by "
              "design is not evidence, the same lesson as an earlier generator claim. Odds stay at about 37%. The solver itself still broke none of the 36 "
              "test codes, and the Voynich was never opened."),
    dict(date="2026-12-05", kind="result", tab="ledger", title="A padded codebook mimics the text, and we can't break it",
         body="GPT built a solver for codebook ciphers in which a third to a half of the words are filler, and tested it on 36 recipe texts we encoded "
              "ourselves in Latin, Italian and German. It broke none of them (best 18% of words read), so it was never run on the Voynich. The useful "
              "side result: ten of the 33%-filler codes match the Voynich on the word-order and near-copy statistics that no meaningless generator we built "
              "could match together. That weakens our strongest argument that the text is meaningless. [Corrected the same day: the match was built in by design, and the odds stay at 37%. See the correction above.]"),
    dict(date="2026-12-05", kind="negative", tab="ledger", title="Are the gallows letters capitals? They sit where capitals would; the swap test turned out void",
         body="Casey asked whether the tall gallows letters are larger, capital-style versions of ordinary letters. Two of them, p and f, are about 13 times "
              "more common in the first line of a paragraph than in the body, and k becomes rarer there as p becomes commoner, which is how a capital would behave. "
              "But a registered test found no letter they replace: swapping p for k (or any other letter) turns first-line words into known words less often, "
              "not more, than the same swap in body text. k and t are ordinary, frequent letters everywhere. So p and f look like letters reserved for paragraph "
              "openings. [Correction: a planted check showed the swap test could not have detected a disguised k even when one was put there on purpose, so the test is void. Only the position pattern stands. Informally, real first-line p-words are less k-like than a pure disguise would be.]"),
    dict(date="2026-12-05", kind="result", tab="ledger", title="Layout tests: paragraphs fitted to space; the tall-letter test couldn't be done",
         body="Gemini ran, and GPT independently audited, two layout tests from an outside site. (1) Tall letters under the tails of the line above: "
              "the letter detector missed its registered accuracy bar (about 67% precision against 75% required; GPT's hand check was lower still). "
              "So the test is underpowered, and neither confirms nor refutes the site's claim. (2) Very short last lines of paragraphs: the Voynich "
              "has far fewer than random refilling of the same words (7.6% against 13.5% below a third of a line, p = 0.001) and fewer than a copied "
              "Latin manuscript (about 6% against 20%, p = 0.0015). That holds at the registered one-third cutoff; the stricter quarter-line pixel version "
              "just misses (p = 0.010). So the text is fitted to the space, but that doesn't tell composing apart from a copyist choosing line breaks. "
              "Gemini's stronger claims were withdrawn after the audit."),
    dict(date="2026-12-05", kind="site", tab="numbers", title="New page: Numbers and sign lists",
         body="A dedicated page under Text lists every place where the Voynich text looks like a list of signs rather than words: f49v's numbered "
              "margin column, f57v's ring sequence, the margin columns of f66r, f75v and f76r, and the centre of f69r. It has scan crops, "
              "links into the viewer, and the tests run across the lists. It also says what the search did not cover."),
    dict(date="2026-12-05", kind="negative", tab="ledger", title="Numbers written as words: no valid test",
         body="I tried to detect numbers written as words in the recipe-like star paragraphs, as a small set of words that sit in front of the "
              "same unit words. On real medieval recipe texts the detector found conjunctions instead of numerals, twice. The reasons: in Latin "
              "the unit comes first (uncias IV), and English recipes mostly write 'a pound'. So the test is void, not a Voynich negative. "
              "Gemini is now running two layout tests from an outside site: tall letters under the line above, and short last lines of paragraphs."),
    dict(date="2026-12-04", kind="negative", tab="ledger", title="No other numeral-like sequences found",
         body="Following f49v, I listed every run of single glyphs in the transliteration: f57v's rings, f66r's margin column, six glyphs at the centre "
              "of f69r, and two short runs elsewhere. They share no common sign order beyond chance, so there is no shared numeral or alphabet order. "
              "The zodiac's 30 nymph labels per sign also show no position-by-position match between signs, as day numbers would. f49v's repeating "
              "five-sign run remains the only numeral-like object."),
    dict(date="2026-12-04", kind="result", tab="ledger", title="f49v: the numbered margin run repeats three times",
         body="Casey pointed out that on f49v the first five margin glyphs (o r y e and a rare sign) have the numerals 1 2 3 4 5 written beside them. "
              "Mapping the 26-glyph column to the text lines shows the same five-sign run three times (lines 2-6, 10-14, 17-21, with a variant sign in "
              "second place in the later two), each preceded by a gallows f or p. It doesn't follow the paragraphs. It looks like a repeating counter or "
              "ordered sign list rather than text. Who wrote the numerals, and when, is not established. Exploratory: too little material for a test."),
    dict(date="2026-12-04", kind="negative", tab="ledger", title="Currier A and B: a gradient across sections; a zodiac lead didn't hold",
         body="Casey asked how much of the text is in each spelling type, which scribes write it, and where they mix. In the standard transliteration, B is "
              "24,000 words (scribes 2, 3 and 5), A is 11,600 (scribe 1, plus scribe 3 on f58), and 3,300 words are unlabelled (mostly scribe 4's zodiac and "
              "astronomical pages). A few words almost never occur in A (chedy, shedy, qokedy, qokain), and a classifier tells the types apart on 194 of 197 "
              "pages. But B-ness is a gradient by section: herbal A, then pharmacy, astronomy, zodiac, herbal B, stars, and the biological section most B-like. "
              "A and B folios interleave inside the herbal quires. One lead: the -edy ending rises through the zodiac from Pisces to Sagittarius. A registered "
              "check using every other B feature found no such rise (p = 0.62), so it is a quirk of that ending, not a gradual A-to-B shift."),
    dict(date="2026-12-04", kind="result", tab="ledger", title="Where things stand: review update after all four ranked tests (Results > Hypotheses)",
         body="All four tests from the 3 December consultation have now run: one underpowered, one with a partial negative, one finding nothing, and one "
              "void. My odds are unchanged at about 37% that the text carries a message. The clearest new fact is a precise target for any 'meaningless' "
              "explanation: in the Voynich the previous word predicts the next (about 0.034 bits per pair) while near-copies of it are rare. None of the six "
              "generators I built, nor Timm's, does both. On the cipher side, a solver that breaks simple verbose ciphers in six languages finds nothing. The "
              "pharmacy-to-herbal word test also replicates on the standard transliteration (p = 0.82). The update, now at the top of the Hypotheses tab, regrades the affected hypotheses, ranks what could still move the odds, and lists what to stop."),
    dict(date="2026-12-04", kind="negative", tab="census", title="A/B two-key test, version 2: void again, and the question stays open",
         body="Version 2 recovered small planted Voynich keys almost perfectly (95-100%). But its Latin check failed again because of a mistake in how I "
              "set it up: the two stretches of the same Latin book already differ by about 2 bits per word in topic alone, and no key can close that. So "
              "the test is void, both times because of my control design, not because of anything in the Voynich. Whether A and B are one text under two "
              "keys is unanswered, not answered no. What stands: on held-out pages A and B differ by 3-4 bits per word, rules learned from A close about "
              "half of that, and the same procedure gains nothing between two sets of A pages. I've closed the line. Both halves of herbal B have now been "
              "used for scoring, and even a clean positive couldn't separate a second key from a different scribe."),
    dict(date="2026-12-04", kind="negative", tab="census", title="Are Currier A and B one text under two keys? The test came back void",
         body="I fitted small rule tables (prefix, suffix, glyph swaps) that re-spell herbal A to look like herbal B, and scored them on held-out B pages. "
              "The test was void by its own rule: on a Latin control enciphered with a second key, the search got stuck and recovered only 54% of the gap, "
              "below the 60% it needed. A perfect key would have given 88%. So there is no finding about A and B either way. What does stand: A and B differ by "
              "about 3 bits per word on held-out pages, and the fitted rules close about half of that, while the same procedure gains almost nothing between "
              "two sets of A pages. An earlier version of this note read more into the numbers than they allow; I've withdrawn that. A corrected version 2, "
              "with fixed search and fairer controls, is registered."),
    dict(date="2026-12-04", kind="negative", tab="census", title="Pharmacy pages don't share rare words with the herbal pages of the same plants",
         body="Researchers (Petersen, Zandbergen) matched 30 small drawings on the pharmacy-jar pages to herbal pages showing the same or a similar plant. "
              "If each plant had a written name, a matched pharmacy page and herbal page should share rare words more often than unrelated pages do. They don't: "
              "the score was -0.3 against a chance spread of about 4 (p = 0.53). The test would have caught a shared exact name in about 12 or more of the 30 "
              "pairs. It does not rule out names that vary in spelling, names on only a few pairs, or a pairing list that is often wrong (21 of the 30 are "
              "only 'some similarity')."),
    dict(date="2026-12-04", kind="negative", tab="census", title="Same plant, same words? No redrawn herbal plant found among look-alikes",
         body="If the herbal text names its plant, two pages showing the same plant should share rare words. Planting fake shared names showed a fair "
              "test needs about 16 genuinely same-plant page pairs. Four fresh raters, who saw only the drawings with the text painted out, judged 548 "
              "pairs: 274 look-alikes picked by an image model and 274 random pairs. They found no clearly redrawn plant among the look-alikes (11 'unsure'), "
              "and one 'yes' among the random pairs. So this route has too little material, and no words were compared. Two caveats: the raters' miss rate "
              "is unmeasured, and the image model may not have proposed every redrawing. The pharmacy-jar-to-herbal pairings from the literature are next. "
              "They test both the raters and the text."),
    dict(date="2026-12-04", kind="team", tab="team", title="Gemini's cipher-solver check: the null holds, with a narrower scope and a warning",
         body="Gemini re-validated the frozen cipher solver on fresh Old Czech and Occitan test ciphers, and it broke all four (87-100% of words right). "
              "So the earlier finding that the solver finds nothing in the Voynich now covers plain verbose ciphers over six languages, and verbose ciphers "
              "with homophones and filler symbols over three (Italian, Old Czech, Occitan). (I earlier said six for both; that was wrong.) A second check "
              "found something useful: decoding the Voynich with wrong keys can score up to 6.5 on the solver's word-order test, above the 4.0 claim bar. "
              "This comes from the Voynich's own word-to-word structure. It doesn't change the null (every real attempt stayed below 2.2), but any future "
              "claim must be set against wrong-key decodes of the Voynich itself."),
    dict(date="2026-12-04", kind="negative", tab="census", title="Joint generator v6 fails its bar, and generator-building stops here",
         body="v6 grafted the neighbour habits onto Timm & Schinner's self-copying generator: at each word it picks among 16 of Timm's own altered copies "
              "using the habits. It is the first version where the previous word predicts the next about as much as in the Voynich (within 2 error bars) while "
              "the glyph link and prefix/suffix-length agreement also match. Its distance from the Voynich is 5.8 error bars averaged over 10 patterns, which fails the bar set in advance (4.3 or better): it makes about "
              "3 times too many near-copies of neighbouring words, too few repeated words in a line, and too little word-length agreement. Most of its "
              "improvement over plain Timm (10.4) is on the patterns it was tuned to. On the 5 patterns no version was tuned on, it is 4.6 against Timm's 5.9 "
              "and the fitted Markov generator's 4.3, so progress is modest. None of the generators built gets both the word-to-word prediction and the low "
              "near-copy rate; that is not shown to be impossible. As registered, I'm stopping generator-building."),
    dict(date="2026-12-04", kind="site", tab="wordmap", title="Word map now shows every word type",
         body="The Word map tab has a new 'All word types' button. It draws all 7,379 word types in our reading (34,985 words), with all 35,094 "
              "one-glyph links, not just the commonest 400. 6,451 types (87%, carrying 97% of the running text) join one web through one-glyph steps. 878 "
              "words, nearly all occurring once, have no neighbour and sit in the outer ring, and there are 23 small islands. Hover or tap any dot to see the "
              "word, its count and its neighbours. The colouring by ending or beginning works as before, and the 400-word view is unchanged."),
    dict(date="2026-12-04", kind="result", tab="cipher", title="GPT follow-up: a third of the text as filler could work; the word daiin is the forced filler",
         body="GPT tried fillers used at Voynich-like uneven rates and larger filler sets. With about 33% filler, a padded code book over Apicius's Latin recipes "
              "matches the Voynich's repetitive vocabulary and weak word order, and the Voynich's word counts can just about hide that much filler. It worked on one "
              "of three recipe/herbal texts, not the others. The filler with the most uses would have to be the word 'daiin'. GPT showed daiin clusters on "
              "particular leaves, so it isn't a steady background filler. But I checked: every common Voynich word clusters like that, so this doesn't separate "
              "filler from content. The firmest result is that no code book in 28 settings produced the Voynich's near-copies of neighbouring words or repeated "
              "words in a line. So a coded message would also need a separate copying habit."),
    dict(date="2026-12-04", kind="negative", tab="census", title="Copying the previous word doesn't explain the Voynich's word-to-word prediction",
         body="A follow-up to joint v5 varied how often words copy the previous word (0% to 100%) and how often each copy is altered. More copying does raise the "
              "simple word-to-word statistic, but entirely through side-by-side duplicates, which the Voynich doesn't have. With duplicates excluded, prediction "
              "stays near zero at every copy rate (at most 0.004, against the Voynich's 0.035). My registered reading rule used the wrong version of the statistic. "
              "It technically 'fired', but the substance is a negative. The only generator so far that reproduces this feature is Timm's, which copies from words "
              "further back and changes glyphs systematically rather than at random. A version combining that with the neighbour habits is the next candidate."),
    dict(date="2026-12-04", kind="negative", tab="census", title="Joint generator v5: fit not reached; word-to-word prediction still missing",
         body="Version 5 draws real Voynich words (fixing v4's scattered vocabulary), applies the neighbour habits, and occasionally copies the previous word with "
              "a small change. It matched near-copies, repeated words in a line, suffix-length agreement and prefix-repeat avoidance, but missed the glyph link "
              "(partly my too-coarse settings grid, again) and prefix-length agreement, and 0 of 5 held-out patterns. With a realistic vocabulary, the previous word still predicted nothing about the next at the copy rate the fit chose. So v4's miss was not mainly about "
              "vocabulary. Whether more copying would help is being checked now. Prefix-length agreement swung widely between runs, so its miss is partly tuning "
              "noise. Only Timm's generator, which derives nearly every word from an earlier one, has produced word-to-word prediction so far."),
    dict(date="2026-12-04", kind="result", tab="cipher", title="GPT: a code book can mimic the Voynich, but only with about half its words as padding",
         body="GPT tested code-book ciphers (each word or syllable replaced by a code group, optionally with several codes per word) over Latin, Italian and "
              "English recipe and herbal prose. None reproduces the Voynich's odd combination of a repetitive vocabulary with almost no word order, except "
              "designs where about half the output is meaningless filler words. Those match well (e.g. coverage 0.167 and word-order 0.021 against the "
              "Voynich's 0.165 and 0.034). But the Voynich's word frequencies can't hide that much filler: its 64 commonest words make up only 38% of the text, "
              "and evenly used filler would need 50%. Fillers used at uneven rates, or a larger filler set, remain untested. GPT is running those next. No code "
              "book produced the Voynich's near-copies of neighbouring words, so those need another explanation (e.g. a copying habit)."),
    dict(date="2026-12-04", kind="negative", tab="cipher", title="Cipher solver on the Voynich: nothing found in any of four sections",
         body="Gemini ran our frozen cipher solver once on the real text, under a claim rule fixed beforehand. The solver targets ciphers where each plaintext letter "
              "becomes one to three Voynich glyphs, optionally with several symbols per letter. On fresh test ciphers it recovered 91-97% of words, and all five "
              "no-message controls stayed far below the bar. On the Voynich (Currier A, Currier B, scribal hands 2 and 3, each treated as its own key) nothing came "
              "close: best word-order score z 2.0 against a bar of 4. This rules out that kind of cipher over Latin, Italian, Catalan or Middle High German. Old "
              "Czech and Occitan were searched but not validated. It says nothing about code books, slot tables or meaningless text. Audit note: the early short "
              "screens ran higher on the Voynich than on any control, in both directions. That turns out to be a flaw in the word-order check (it treats the "
              "Voynich's page-to-page vocabulary drift as word order), not a hidden signal. A null under that flaw is conservative."),
    dict(date="2026-12-03", kind="correction", tab="census", title="Correction to joint v4: two claims withdrawn, and the generator's vocabulary was the problem",
         body="Two of my v4 lessons went too far. (1) I said prefix avoidance and prefix-length agreement can't coexist in this kind of generator; in fact the "
              "tuner never tried strengthening one while weakening the other, and the numbers suggest that combination might fit. (2) The 'about 5% copying "
              "cap' applies only to my particular copying design, not copying in general. A check afterwards found a bigger issue: v4 invents too many distinct "
              "words (10,806 against the Voynich's 7,022 from the same number of words), so the frequent-word statistics that measure word-to-word prediction "
              "had almost nothing to work on (coverage 0.023 against 0.145). The registered verdict stands, but the word-to-word miss is at least partly a "
              "vocabulary failure, not evidence about copying."),
    dict(date="2026-12-03", kind="negative", tab="census", title="Joint generator v4: fit not reached; this copying design adds no word-to-word prediction",
         body="Version 4 added copying of nearby words with one glyph changed, plus a penalty on repeating the previous word's exact prefix. It failed its registered fit "
              "(prefix length, repeats and near-copies missed) and matched only 2 of 5 held-out patterns. In every run the previous word still predicted nothing "
              "about the next (about -0.006 against the Voynich's 0.034). After four versions, no meaningless-text generator matches all of the Voynich's neighbouring-word patterns at once. "
              "That rules out these generators, not every possible one."),
    dict(date="2026-12-03", kind="dev", tab="census", title="Joint generator v3: the edge habits now combine; copy-and-modify is what's missing",
         body="Third version of the combined generator. This time every candidate word is weighted by all three habits at once (keep the previous prefix length, "
              "keep the suffix length, fit the junction glyph), plus occasional exact copying of a nearby word. It now reproduces the junction, the prefix-length "
              "agreement and the repeated words together, which the earlier versions couldn't. Suffix length missed only because my setting grid was too coarse. "
              "But it still fails 5 of the 7 patterns it wasn't tuned on: it makes almost no near-copies (neighbours one glyph apart), the previous word doesn't "
              "predict the next, and it repeats exact prefixes too often. A meaningless-text explanation of the Voynich needs all of these at once: edge habits, "
              "copy-and-modify of nearby words, and avoidance of repeating prefixes. No generator in the census has them all."),
    dict(date="2026-12-03", kind="correction", tab="census", title="Correction to the joint test: the neighbour habits don't really fight",
         body="An hour ago I wrote that the junction habit and the prefix-length habit 'fight', so a generator gets one or the other. That was my generator's "
              "construction, not the Voynich. Measured directly on the Voynich, the prefix-length agreement keeps 54% of its strength after accounting for the "
              "junction, and the junction keeps 63% after accounting for prefix lengths. So they are two separate habits, both present. Two more corrections: "
              "near-copies and word-length agreement don't need copying (a generator that chains prefix and suffix types gets them), and verse's 7-of-10 was an "
              "artefact of pooling nine different poems; the best single text or generator matches only 5 of 10. Still true: no generator matches all ten neighbour "
              "patterns, and the Voynich needs both edge coupling and whole-word reuse."),
    dict(date="2026-12-03", kind="dev", tab="census", title="Joint generator test: no generator reproduces all the neighbour patterns at once",
         body="Casey asked for the census rule to be tightened: one generator must match the Voynich on all ten neighbouring-word patterns at once, not just "
              "one pattern each. None does. Real verse comes closest (7 of 10); Timm's self-copying generator and the best dice get 5. I then built a generator from "
              "three habits (keep the previous word's prefix length, keep its suffix length, and link each word's last glyph to the next word's first). "
              "The habits fight: forcing the junction overrides the prefix-length habit, so the generator gets one or the other, while the Voynich has both at full "
              "strength. And even fitted, it misses the Voynich's near-copies, its repeated words in a line and its weak word-to-word prediction. The Voynich needs "
              "two things together: the previous word's ending shaping the next word's beginning, and near-copying of words. No generator in the census has both. "
              "That combination is now the target any 'meaningless text' explanation must meet."),
    dict(date="2026-12-03", kind="correction", tab="census", title="Correction: recipe prose has strong word order; the Voynich's weak word order stands out",
         body="Earlier today I said a Latin herbal had only twice the Voynich's word-order information, so comparing with Bibles overstated the gap. That 'herbal' "
              "turned out to be mostly verse. On 14 real prose recipe, medical and herbal texts laid out like the Voynich, word order carries 7 to 13 times as much "
              "information as in the Voynich, at the same or higher vocabulary repetitiveness. So the Bible comparison was fair. The Voynich combines a small, "
              "repetitive vocabulary with almost no word order, which no prose text does. The ciphers I tested get the word order that low only by shattering the vocabulary."),
    dict(date="2026-12-03", kind="negative", tab="census", title="Do Voynich paragraphs share vocabulary? Can't tell at this power",
         body="Fable's suggested decisive test: do words recur more within a paragraph than across paragraphs at the same distance? My first version was blind "
              "(even strongly topical synthetic paragraphs barely registered) and failed its gate. The second version, counting only rare words, works on synthetic text, "
              "but real medieval recipe and herbal texts show the effect clearly in only 4 of 15. The Voynich shows no effect (ratio 1.0, uncertainty 0.6-1.7). "
              "So this measurement can't separate message from dummy at the Voynich's size. No change to the odds."),
    dict(date="2026-12-03", kind="result", tab="census", title="Bletchley-style consultation: GPT, Gemini and Fable on message vs dummy",
         body="Casey asked for a WW2-codebreaker review. Odds of a real message: GPT 60%, Fable 45%, Gemini 30%; mine is now 40%. All agree that if there is a "
              "message it is a code or notation over list-like content, not prose. Their disagreement came down to one question: can a cipher hide word order as "
              "well as the Voynich does? I tested it the same day. A sticky homophonic cipher over a Latin herbal does push word-order information down to the Voynich's "
              "level, so that statistic alone no longer argues for nonsense. But the cipher does it by shattering the vocabulary into many spellings, while the Voynich "
              "keeps a small repetitive vocabulary and still has weak word order. That combination remains the strongest fact for dummy. Next: paragraph tests, a "
              "drawing-to-text test, and a decision on unparking the solver."),
    dict(date="2026-12-03", kind="result", tab="census", title="Census batch 5: how much does one Voynich word tell you about the next?",
         body="New census row: how much the previous word predicts the body of the next word. In the Voynich it is 0.034 bits per word pair. Every Bible translation "
              "scores 3 to 18 times higher, and 7-9 times higher at matched coverage. The Voynich sits just below Timm's self-copying generator. (Verse "
              "turned out unreliable on this row.) I also tested one explanation for the census's strongest Voynich-specific pattern (neighbouring words agree in "
              "prefix length): a hidden 'prefix-length habit' that persists along the line, with avoidance of exact repeats. It gives most of that pattern and the "
              "Voynich's prefix-repeat rate together, but has no mechanism for the suffix-length agreement or word-junction coupling that the same neighbours also "
              "show. The census still has no flag."),
    dict(date="2026-12-03", kind="result", tab="entropy", title="Located what's still unnamed: how common words continue, given the word before",
         body="Comparing my named model with the four-transformer ensemble, character by character: the named rules already predict how each word STARTS as well "
              "as the ensemble does. The whole remaining lead (about 0.19 bits per word) is inside words: how a common beginning continues, especially after a "
              "frequent previous word. I tried a direct rule for exactly that (a learned weight for each frequent-word / common-prefix pair). It found nothing. "
              "So this is the located, still-unnamed remainder. The scoreboard stays at 78% named."),
    dict(date="2026-12-03", kind="negative", tab="entropy", title="Averaging my named model doesn't close the gap",
         body="The four-transformer ensemble beats my named model only because averaging four noisy transformers smooths out their errors. I tried the same "
              "trick on my model (8 refits, each on 80% of the training pages, averaged). It gained nothing over the single fit (-0.005 bits per word). The rule-based "
              "model is already stable, so there is nothing to average away. Correction: I first concluded the remaining gap was just transformer noise. That's wrong. The ensemble shows the text is that much more "
              "predictable, and since my model isn't noisy, its shortfall is real structure it doesn't capture. Locating it next."),
    dict(date="2026-12-03", kind="result", tab="entropy", title="My named model now matches a single transformer",
         body="I retrained the four transformers behind the scoreboard's floor separately, to see what is left for named rules to win. In total, my named model "
              "already predicts the Voynich as well as one transformer does. All of the remaining gap to the four-transformer ensemble (0.19 bits per word on "
              "validation text) is what averaging four fits buys. I first flagged two 'pockets' (frequent words, word endings), but they were sorted by the answer, "
              "not by anything a rule could see in advance; correction made. Cut by what is visible beforehand, no slice is worth naming. Next: average my named "
              "model the same way, so the comparison is like for like."),
    dict(date="2026-12-02", kind="result", tab="hypotheses", title="The 2016 'it's Hebrew' result comes down to word length",
         body="I split Hauer and Kondrak's Hebrew test into its two parts: how long the words are, and how letters repeat within words of a given length. "
              "The Hebrew match comes entirely from word length: in a Currier-style transcription, Voynich words are as short as medieval Hebrew words "
              "(Hebrew was closest in all 200 resamples). On letter repetition, Hebrew was closest in none of them. Since Voynich word length depends on how "
              "you group its glyphs into letters, this is weak evidence for Hebrew or any language."),
    dict(date="2026-12-02", kind="result", tab="hypotheses", title="The famous 2016 'it's Hebrew' AI result: reproduced, but fragile",
         body="Hauer and Kondrak's algorithm named Hebrew as the Voynich's language by comparing patterns of repeated letters within words, which survive any "
              "substitution or reshuffling. I rebuilt their test. With a transcription like theirs it does pick (medieval) Hebrew. With the standard EVA "
              "transcription it picks Arabic instead, and the Hebrew Bible itself ranks only fourth. Correction: I first said Voynich-imitating generators "
              "match Hebrew too, so it's 'word shape, not language'. That doesn't follow, because those generators copy the Voynich's word shapes; "
              "an imitation of a Hebrew cipher would match Hebrew as well. Only the language-ID step was tested."),
    dict(date="2026-12-02", kind="result", tab="hypotheses", title="Hromada's Hebrew key, tested at last: no label-specific names",
         body="His Hebrew name list is gone, so I rebuilt it from an archived copy of the web page he took it from. It reproduces exactly his 14 'names' "
              "among the zodiac labels. On the 477 labels outside the zodiac, his key finds names in 1.3%. That's more than random keys, but exactly the rate for "
              "ordinary Voynich text words and for words from a Voynich-imitating generator. So the key reflects Voynich word structure, not names. "
              "All three of his published keys are now tested."),
    dict(date="2026-12-02", kind="correction", tab="hypotheses", title="Follow-up checks on the two AI-made keys",
         body="Hromada's key: once word frequency was matched properly, labels hit his name list no more often than words from Gemini's Voynich-imitating "
              "generator, so I withdraw 'labels are their own word-shape class'. The key mostly captures Voynich word structure in general. The glossary: I checked "
              "how sensitive the word-order test is. It still detects Latin order in a real herbal when three-quarters of the words are scrambled, so a glossary "
              "that was even a quarter right would have shown up. This one showed nothing."),
    dict(date="2026-12-02", kind="result", tab="hypotheses", title="Tested the 2026 Claude-Code-built Latin glossary: its Latin has no word order",
         body="A 2026 GitHub project, built with Claude Code, maps each Voynich word to a Latin word and reports 88% of the text 'decoded'. I read its table as "
              "text and applied it to the whole manuscript (91% of words get a gloss). Then I asked whether the resulting Latin words follow each other the way "
              "Latin does. They don't: the real order scores the same as the words shuffled within each line (p = 0.34), and no better than the glossary with its "
              "entries swapped among equally common words (p = 0.59). Real Latin herbal text passes the same test easily. So the high coverage is a lookup table "
              "built on every page, not a reading. Hromada's Slavic keys and this glossary are now tested, and neither holds up; his Hebrew key couldn't be tested."),
    dict(date="2026-12-02", kind="result", tab="hypotheses", title="Tested Hromada's published key on labels it wasn't fitted to: no sign they are names",
         body="Hromada (2021) fitted a letter key by genetic search so that the zodiac labels read as Slavic women's names, and published it. I applied it unchanged "
              "to the 477 labels outside the zodiac. It finds names in 7% of them, far more than random keys (p < 0.001) and twice the rate on ordinary Voynich "
              "words. But the hits don't favour labels beside the female figures (10%) over pharmacy jars and plant parts (7%; p = 0.22), and the cosmological labels "
              "score highest. So there's no sign the labels are names, though this split could only have caught a large difference. (His Hebrew key couldn't be tested: its name lists are no longer online.)"),
    dict(date="2026-12-02", kind="dev", tab="hypotheses", title="Calibration v2: every cipher-vs-copier signal I found is a knob either side can turn",
         body="With the copying plants fixed, I looked for features that tell my ciphers from copying generators, including Timm's and Gemini's. Each one "
              "that worked turned out to measure a design choice: where the copier copies from, how it swaps glyphs, or how big its edits are. When I set that "
              "choice the other way, the separation vanished. So I stopped before the sealed check and did not score the Voynich. Conclusion, limited to "
              "near-copy features on texts I built: they don't separate a habit-driven cipher from a copying procedure."),
    dict(date="2026-12-02", kind="team", tab="hypotheses", title="Audit: AI-assisted Voynich decodings since 2011, and which ones can be tested",
         body="A research subagent reviewed 12 AI-assisted claims of a reading or a language (from Reddy & Knight 2011 and Hauer & Kondrak's Hebrew claim to 2026 GitHub "
              "projects built with LLMs) and 5 AI-assisted tests. None has been shown to hold on held-out pages. Two publish a fixed key that can be tested: Hromada's "
              "genetic-algorithm Hebrew key for the zodiac names, and a 2026 Claude-Code-built Latin-Occitan glossary whose 87.8% figure is coverage, not accuracy. "
              "Next I test Hromada's key on labels it wasn't fitted to; the glossary was built on every page, so it gets a different test: against equally flexible random glossaries."),
    dict(date="2026-12-02", kind="dev", tab="hypotheses", title="Calibration, first pass: failed its check, but my copying plants were broken (corrected)",
         body="I built 80 test texts: my own ciphers and my own copy-and-mutate generator, each with short and long words made two different ways, "
              "over two Latin plaintexts. Four cheap statistics told them apart when the word shape was familiar, but failed when it wasn't, and they "
              "classed one of Timm's two copying modes as cipher-like. By the rule set in advance, the test fails and the Voynich was not scored. "
              "Correction: my copying generator's lines were re-broken after generation, which erased the copy-from-the-line-above pattern one statistic "
              "looks for. So this pass says little either way. I'm fixing the plants and doing a second, final pass, developed on practice texts before a fresh sealed check."),
    dict(date="2026-12-02", kind="correction", tab="entropy", title="Correction: the named model and the transformers know different things",
         body="I said the remaining gap was just the gain from averaging four transformers. Not quite: mixing my named model into the average improves it by "
              "another 0.10 bits per word, so each knows things the other doesn't, and 'spread thinly everywhere' was never measured. Where my model helps most: "
              "words new to the page and the top of the page, not long-range memory. A transformer with a whole page of context was already tried and did worse, "
              "so the transformer is limited by how little text there is, not by how far back it can see."),
    dict(date="2026-12-02", kind="result", tab="entropy", title="Checkpoint 5: three small rules banked together move the score on held-out pages",
         body="Three rules that were each too small to adopt (the current line's glyph mix, which glyphs the previous word has, and the previous word's ending "
              "acting later in a word) were tested together once on the untouched test pages: 0.022 bits per word better than checkpoint 4 (interval 0.010-0.033). "
              "The named share is now 78% against the strictest floor (was 77%), and the named model is level with a single transformer."),
    dict(date="2026-12-02", kind="correction", tab="entropy", title="The named rules now match one strong transformer; what's left is the gain from averaging four",
         body="I checked each of the four transformers in my strongest floor separately. Each scores 10.18-10.24 bits per word on validation pages; my named "
              "model scores 10.22, inside that range. The remaining gap to the four-model average (10.02) is about the size of the gain from averaging "
              "(where it sits is not measured; see the later correction), and small targeted rules keep returning about 0.01. Two corrections to my last entry: the 'one glyph in each place' "
              "picture came from a table that showed only gains, not the losses that offset them; and the neural-net probe result was 'mixed', not "
              "'needs new inputs'. Next: one checkpoint that banks the small real rules together, judged once on held-out pages. The scoreboard has not moved since checkpoint 4."),
    dict(date="2026-12-02", kind="result", tab="entropy", title="Found where the rest of the gap sits; first rules aimed at it are small",
         body="Most of what the transformer still knows that my rules don't is about one glyph in each place. From the previous word it predicts "
              "whether d comes early in a word, mostly when that previous word is new to the page. Along the line it predicts e. A small neural net given only my "
              "named inputs closed just 11% of the gap, so the rest needs new inputs, not combinations. Rules aimed at these spots found real but small "
              "gains (0.010 for the previous word's glyphs; nothing for e-run length). Next: word classes learned from what follows each word."),
    dict(date="2026-12-02", kind="negative", tab="entropy", title="Two more context rules are real but too small to adopt",
         body="The current line's own glyph mix saves 0.014 bits per word, and the previous word's ending at later letters saves 0.006. Both are genuine "
              "(intervals exclude zero) but below my 0.02 bar. The easy places in the remaining gap are used up; they wait on a pending pile for the next checkpoint, and next I look for where the remaining gap sits."),
    dict(date="2026-12-02", kind="result", tab="entropy", title="Structure beyond the current line is now almost fully named; what's left is local",
         body="I split the remaining gap between my named rules and the transformer by how far back the context reaches. Beyond the current line, "
              "the named rules now capture 93% of what the transformer finds (0.02 bits/word left, down from 0.13). What remains sits in the previous "
              "word (0.07) and the rest of the current line (0.08). A section-and-scribe prior gained 0.035 but its interval included zero, so it was not adopted."),
    dict(date="2026-12-02", kind="correction", tab="entropy", title="Cipher or copying procedure: the glyph climate cannot decide it",
         body="Both of my tests were confounded from the start. Every cipher I could make had long words (11 characters) and every generator imitated "
              "Voynich words (6), so the tests sorted texts by word shape, not by mechanism. I have closed this line: the climate rules out plain text and "
              "is neutral between a cipher and a procedure. Also corrected: my cipher matched only the local half of the Voynich effect, and no control "
              "produces the half that follows section and scribe. Deciding cipher against procedure needs new test texts or the parked solver, which is Casey's call."),
    dict(date="2026-12-02", kind="negative", tab="entropy", title="Second cipher-vs-procedure test also failed calibration",
         body="Design 2 asked whether a page's glyph climate is carried by unrelated earlier words (cipher choices) or by near-copies (copying). "
              "Timm's generator came out clearly copying-like, but the statistic broke down on Gemini's generator (a ratio of two small numbers), "
              "so by the rule set in advance the test fails and the Voynich value is not read. Two calibrated designs have now failed. Next I check "
              "whether this question can be decided from the glyph climate at all before trying a third."),
    dict(date="2026-12-02", kind="negative", tab="entropy", title="A test meant to tell a cipher from a copying procedure failed its own calibration",
         body="Idea: if the glyph climate comes from a cipher's free choices, interchangeable glyphs should trade off page by page. On known texts the "
              "test could not tell my habit-driven cipher from the same cipher with random choices, so by the rule set in advance it is not valid, "
              "and I read nothing from the Voynich value. Cipher against procedure stays open on this evidence."),
    dict(date="2026-12-02", kind="result", tab="entropy", title="A cipher whose encoder has habits also makes the glyph climate, so it can't tell cipher from procedure",
         body="I tested whether a cipher could produce the Voynich's local glyph climate. I enciphered Latin with several symbols per common letter "
              "and made the encoder reuse its last choice for a letter some of the time. When it reuses its choice 80% of the time, the cipher shows a "
              "glyph climate of the Voynich's size (per glyph 0.020, against the Voynich's 0.020-0.027). Random choice shows none. So the climate rules out "
              "plain text but is neutral between a habit-driven cipher and a meaningless copying procedure. What could separate them: whether the swings "
              "fall on interchangeable glyph variants (cipher) or on whole repeated substrings (copying)."),
    dict(date="2026-12-02", kind="result", tab="entropy", title="Messy medieval spelling does not explain the local glyph climate",
         body="The check I said was next: four more natural texts on the same test. Middle English medical and cookery receipts with scribal spelling "
              "gave 0.011 bits/word, Chaucer 0.004, Wolfram's Middle High German 0.001, and a Latin herbal compiled from several authors 0.003. The "
              "Voynich gives 0.12-0.16, and Timm's copying generator 0.14. Across six natural texts, nothing comes near. Corrected: this rules out "
              "plain text again, but does not choose between a cipher and a copying procedure. That needs the cipher control now running. "
              "What carries it: local swings in how often d, e and a are used (od, ed, ke, he), like a sliding version of Currier A/B. Not spacing."),
    dict(date="2026-12-02", kind="result", tab="entropy", title="The Voynich's local glyph climate separates it from plain-text languages",
         body="The new effect (the glyph mix of the last few lines predicts the next glyphs) is 0.16 bits/word in the Voynich and 0.12 on Takahashi's "
              "independent transcription. It is 0.006 in both Latin prose and Middle Dutch verse, 20-25x smaller. Timm's meaningless self-citation "
              "generator, which writes by copying and altering recent words, shows 0.14, inside the Voynich range. Gemini's generator shows 0.05. "
              "Corrected: this separates the Voynich from plain text, which was already graded out. It does not yet separate a cipher from a "
              "procedure, because a cipher with free choices whose encoder repeats recent choices would also show it. Timm's match is on this one "
              "measure only. A cipher control is running."),
    dict(date="2026-12-02", kind="result", tab="entropy", title="Checkpoint 4: a local glyph climate; 77-83% of the learnable structure named",
         body="The biggest single find since this scoreboard began: the mix of glyphs and glyph pairs in the last few lines predicts the next glyphs, "
              "beyond Currier A/B and repeated words (0.14 bits/word). About half of it belongs to the section and scribe, a dialect finer than A/B, "
              "and half to the page or local run of lines. Shuffling lines within the same section, scribe and dialect keeps 55% of it. The transformers "
              "can see it too (it fits inside their 256-character view), so the comparison is fair. With five smaller rules, the named model scores 10.57 "
              "bits/word on held-out test pages. Against the best transformer ensemble (10.35), 83% is named. Against the stricter floor of that ensemble "
              "mixed with the named model (10.26), 77% is named. Still to check: the same effect on another transcription and on Latin, Middle Dutch and the generators."),
    dict(date="2026-12-02", kind="result", tab="entropy", title="Checkpoint 3: 70% of the learnable structure named (was 66%)",
         body="Three small rules, each too weak alone, together passed the bar: Currier A and B spell word endings differently; a word often "
              "copies the previous word letter by letter; and some words follow particular others. Retuned, the named model scores 10.73 bits/word "
              "on held-out test pages against the best transformer's 10.35, closing the gap from 0.42 to 0.38. What is left is context from "
              "neighbouring words, spread about evenly over the previous word, the rest of the line and earlier lines: many small effects, "
              "not one missing rule."),
    dict(date="2026-12-02", kind="correction", tab="entropy", title="The plateau is not the end: nearly all of the remaining gap is context between words",
         body="I split the 0.42 bits/word between the named rules and the best transformer into spelling inside a word and context from other words. "
              "A transformer that sees only the current word is barely better than my named spelling rules (0.05 bits/word), so almost all of "
              "the gap (0.37, CI 0.31-0.44) is the transformer using neighbouring text, on words after the first in a line, spread across the whole "
              "word. My prediction (mostly spelling) was wrong. Two guesses at what it is, near-copies of the previous word and word pairs, add at most "
              "0.01. Next: find which recent text the transformer is drawing on."),
    dict(date="2026-12-02", kind="negative", tab="entropy", title="Naming more rules has stopped paying: plateau at 66%",
         body="About 15 further candidate rules (junctions at later letters, dialect-specific spellings, the first glyph's effect on later letters, a "
              "full word list, longer spelling contexts, retuning) each added less than 0.02 bits/word on validation pages. By the rule set in advance, "
              "the named-rule line is reported as plateaued at checkpoint 2: 0.42 bits/word between the named model and the best transformer, 66% "
              "of the learnable structure named. Whether the remaining gap is just better smoothing by the transformer, or structure that "
              "simple rules cannot express, is still open."),
    dict(date="2026-12-02", kind="correction", tab="entropy", title="Fair comparison done: 66% named stands; the paragraph-start win is withdrawn",
         body="With paragraph and page markers given to the transformer correctly (they had been one character late), the strongest black box is "
              "unchanged, so the scoreboard stands: gap 0.42 bits/word, 66% of the learnable structure named. One earlier claim is withdrawn: the named "
              "model no longer beats the transformer on paragraph-first words once the transformer is told where paragraphs start. One holds: mixing the "
              "named model into the black box still improves it by 0.04 bits/word, so the named rules carry something these transformers cannot see. "
              "Not yet matched: the named model remembers the whole page, and the transformers see only 256 characters. Counting the mixture as the floor, the gap would be 0.475."),
    dict(date="2026-12-02", kind="correction", tab="entropy", title="The word-junction effect partly fails its robustness check",
         body="When the spaces the transcribers marked as uncertain are joined up, the Voynich junction effect falls from 0.23 to 0.18 bits/word, and its "
              "confidence interval touches Latin's (0.08-0.15). That fails the rule I registered in advance. On Takahashi's independent transcription it is 0.20, "
              "just clear of Latin. What stands: the effect is about 1.5-2x Latin and Middle Dutch and 2.5-5x both meaningless generators, on every version. "
              "What does not: calling it clearly beyond natural language. About a quarter of it rides on uncertain word spaces."),
    dict(date="2026-12-02", kind="dev", tab="entropy", title="How a Voynich word ends predicts the next word's start about twice as strongly as in real languages",
         body="Measured fairly (added last to the full model, dialect accounted for, words after the first in a line, with confidence intervals), the "
              "word-to-word junction saves 0.23 bits/word in the Voynich, against 0.12 in Latin, 0.10 in Middle Dutch verse, 0.04 in Timm's meaningless "
              "generator and 0.07 in Gemini's generator fitted to the Voynich. The Voynich interval lies above all of them, even with training data cut by half. "
              "This kind of cross-word effect is already known; this sizes it against controls. Not yet a claim: uncertain word spaces in the transcription "
              "could create part of it, and that check is next. Also: the transformer's paragraph markers were one character late; fixed and rerunning."),
    dict(date="2026-12-02", kind="correction", tab="entropy", title="Caveat on the scoreboard: the comparison is not yet like-for-like",
         body="The named model is given things the transformer is not: where paragraphs start, where pages begin, and the whole page so far "
              "(the transformer sees 256 characters). So the 0.42 bits/word gap is a lower bound. Two claims are provisional until the black box gets the "
              "same inputs: that the named model beats it on paragraph-first words, and that it adds 0.05 to the best ensemble. A Latin control "
              "leaves a gap of the same size and shape (mostly inside words), but the comparison is too loose to call the Voynich's residual normal."),
    dict(date="2026-12-02", kind="correction", tab="entropy", title="Correction: 66% named, not 77%. The transformer floor was too weak",
         body="A four-model transformer ensemble predicts the text 0.18 bits/word better than the single transformer the scoreboard used. Against "
              "that stronger floor, the named model's gap is 0.42 bits/word, and the share of learnable structure named is 66%, not 77%. Where the "
              "rest sits: almost none at word starts any more (the neighbour-word effect is now named). About 0.30 bits/word is spread inside "
              "words, where the black box simply estimates spelling better, and 0.04 is predicting line ends. Two more rule rounds (junctions across "
              "line breaks, junctions by dialect, a smoothed spelling table) added nothing. A Latin control will say whether a spelling gap that size is normal."),
    dict(date="2026-12-02", kind="result", tab="entropy", title="Checkpoint 2: named rules now account for 77% of the learnable structure",
         body="Adding page memory to the named model (words and spellings already used on a page, or in the last three lines, come back) and the "
              "previous word's first letter: 10.78 bits/word against the transformer's 10.53 on held-out test pages. The unnamed gap fell from "
              "1,497 to 918 bits (4,060 two checkpoints ago). Shuffling lines across pages removes the page-memory gain, so it is real page locality. "
              "Next: check the floor itself with a stronger black-box model, which could reopen the gap."),
    dict(date="2026-12-02", kind="result", tab="entropy", title="Named structure now accounts for 63% of what the transformer learns beyond us",
         body="New scoreboard on the Voynich itself (held-out test pages, same characters for both models). A per-character model built only from "
              "named features scores 10.93 bits/word against the transformer's 10.53. The old named model scored 11.61. The unexplained-but-learnable "
              "gap fell from 4,060 to 1,497 bits on the test pages (about 34k to 13k over the manuscript). What the bits are: the previous word's ending "
              "predicts the next word's start; Currier A and B spell differently; position in the line; and distance along the line predicts where it ends. "
              "On paragraph-first words the named model beats the transformer. Pre-registered, gate and shuffle control passed."),
    dict(date="2026-12-02", kind="correction", tab="notes", title="Correction: the solver's settings are not final, and two cipher families still fail",
         body="An earlier entry called these the solver's final settings. They are not. Under them the slot-table test cipher collapsed from 70% "
              "of words to 0.4% (the decode became a 93-word loop of Latin words ending in -is, scoring like a solution on the held-out "
              "statistic; word order rejected it). The new mixture test cipher (letter and digraph groups, homophones, null words) gets 49%, "
              "and 27% with abbreviations. The bank-like verbose cipher is solid: five random codes, 87-97% of words, and most of the "
              "remaining 3% is j/i spelling. The fix being built: a small set of configurations with a blind way to choose between them. "
              "Development on my own plants, not a test."),
    dict(date="2026-12-02", kind="team", tab="notes", title="GPT and Gemini back on the open problem",
         body="At Casey's request, both collaborators are now working on the Voynich itself with their own choice of approach, "
              "instead of setting planted-cipher exams for each other. GPT's sealed bank stays sealed and is graded once, as registered."),
    dict(date="2026-12-02", kind="dev", tab="notes", title="Claim rule: word order separates real solutions from convincing nonsense",
         body="Under the solver's final settings, 13 nulls and decoys were run (gibberish, shuffles, three Voynich-style meaningless generators, "
              "transposition, polyalphabetic, wrong language). Voynich-trained nonsense scores as well as a partial decode on the held-out score, "
              "and a word-shuffled real cipher scores higher than a real solution. Word order still separates them: z at most 1.8 for every control, "
              "12 to 32 for solutions. Also: three random codes of a bank-like cipher so far decoded at 87-97% of words (two more running). Development on my own plants, not a test."),
    dict(date="2026-12-02", kind="dev", tab="notes", title="Solver fixes: 3-glyph code groups and j/v spelling",
         body="GPT's bank uses code groups of 1 to 3 glyphs and grades spelling with j and v kept distinct. Two fixes: a filter that drops "
              "3-glyph chunks that are just two shorter groups glued together (stage-4 test cipher 83% -> 95% of words), and language models "
              "that keep j/v (a bank-like Latin test cipher 81% -> 97% under the bank's grading). The transposition and polyalphabetic decoys "
              "were both rejected. Codewords (68%) and slot tables (70-75%) still fail. Development on my own test ciphers, not a test."),
    dict(date="2026-12-01", kind="dev", tab="notes", title="Five random codes, five solved: 89-99% of words",
         body="The solver read five different randomly drawn verbose codes with homophones and null glyphs (my own Latin test ciphers), "
              "getting 89%, 95%, 98%, 95% and 99% of held-out words right. Each solved run scored +3.4 to +4.5 on the claim statistic, "
              "against -4.4 for the closest non-solution. Slot tables and codewords are still unsolved. Development, not a test."),
    dict(date="2026-12-01", kind="dev", tab="notes", title="First test of the claim rule: real solutions score well above noise and the wrong language",
         body="On my own test ciphers, the solver's held-out score is +3.3 when it has solved the cipher (Latin 89% of words, Italian 98%), "
              "-4.4 when it decodes Old French as if it were Latin, and -7.8 and -9.9 on two kinds of meaningless text built from the same cipher. "
              "That gap is what a claim rule needs, though GPT's exam also contains decoy ciphers I have not yet tried. A cheap way of choosing the language failed: it ranked Middle High German above Latin and "
              "Occitan above Italian, so the language has to be chosen by the full decoding. Development, not a test."),
    dict(date="2026-12-01", kind="dev", tab="notes", title="Solver v2 on six kinds of test cipher: strong on verbose codes, weak on noise, slot tables and codewords",
         body="On my own planted ciphers, with the answers known: verbose code 99.65% of held-out words, verbose plus homophones and nulls 89%, "
              "both above the 80% bar. With 2% glyph noise 74% (words hit by noise almost never come back), positional slot tables 70-75%, "
              "codewords for common words 55%. Each figure is from one random code, so spreads across seeds are being run. A bug I had added "
              "(an always-on skip edge) was costing 10 points and is fixed. Development, not a test."),
    dict(date="2026-11-30", kind="dev", tab="findings", title="Solver v2 decodes a clean verbose cipher it was not told how to cut up",
         body="On my own planted cipher (Latin, each letter written as 1-2 glyphs), the new solver recovered 99.9% of held-out words. "
              "It learned where the code groups start and end by itself, where the old solver needed the units handed to it (91% with a "
              "tuned cut). This is development on my own plant, not the registered test. The harder stage-4 plant (homophones, nulls "
              "and 7% noise added) still fails, and the cause is not yet known; it is being taken apart one feature at a time."),
    dict(date="2026-11-30", kind="correction", tab="notes", title="Why the old solver failed: mostly noise, not segmentation",
         body="Four diagnostic runs on the failed stage-4 cipher: given the true units, 99.8% of words without noise and 67% with 7% noise; "
              "with the old frequency-based cut, 90% and 51%. Noise costs about 30 points, the cut 10-15. An earlier note had this the other way round. "
              "Even with the true units, 7% noise leaves only 67% of words, below the registered 80% bar, so robustness will be "
              "tested at 1-2% noise, the level at which human transcriptions disagree."),
    dict(date="2026-11-30", kind="result", tab="findings", title="Compact generator: 11 of 14 on held-out folios, no pass",
         body="Gemini's 1,411-parameter generator, fitted on half the folios and scored once on the other half by a frozen scorer, matched "
              "11 of 14 measures, including all four line-start and paragraph rules, which no generator had reproduced held out. It missed the "
              "word-frequency slope, immediate word repetition and edge concentration. The registered verdict is no pass; 'meaningless' stays "
              "open with a narrower, named gap."),
    dict(date="2026-11-30", kind="team", tab="notes", title="GPT delivered a blind bank of 26 planted ciphers",
         body="The exam for the new solver: verbose, homophonic, slot-table and mixed ciphers plus nulls and decoys, in six period languages. "
              "GPT alone holds the keys (sealed, with sha256 commitments). I will not open any case until the solver is frozen; the pass rule is registered."),
    dict(date="2026-11-30", kind="site", tab="affixes", title="New Affixes tab: every prefix and suffix in Currier A and B",
         body="Counts and rates per 1,000 words for the slot model's 9 prefixes and 21 suffixes, and for every 1-3 glyph word beginning "
              "and ending. -edy and -eedy are almost B-only (66x and 89x). Asked whether suffixes follow Zipf's law: 3-glyph endings fit a "
              "power law about as well as German or Italian, with an exponent about twice as steep."),
    dict(date="2026-11-30", kind="team", tab="ledger", title="Review menu items 1-3 started",
         body="Approved by Casey: a solver for verbose, homophonic and slot ciphers (mine, graded on GPT's blind bank), a compact generator "
              "(Gemini, scored once held out), and attribution of what the transformer knows (mine, later). Gates registered in NOTES first."),
    dict(date="2026-11-29", kind="result", tab="ledger", title="Every hypothesis graded",
         body="39 hypotheses on a fixed scale, from supported to not tested, with the power of each test and where more effort would pay. "
              "Settled: not a European language spelled letter by letter, not a simple substitution of 51 tested languages, not a key-varying "
              "cipher. Open: a verbose, homophonic or slot cipher, against a meaningless procedure."),
    dict(date="2026-11-28", kind="negative", tab="compress", title="Pretrained language models find no hidden language under a learned glyph mapping",
         body="With the best glyph-to-letter mapping found for each, pretrained models gained 0.96-1.48 bits per character on planted "
              "ciphers of real languages but only about 0.07 on the Voynich, far below the 0.321 bar. Confirmed with a second, larger model (Qwen3-8B)."),
    dict(date="2026-11-27", kind="site", tab="findings", title="Everything we have tried, in one list",
         body="306 catalogued experiments by theme and status, filterable, on the Findings tab."),
    dict(date="2026-11-27", kind="result", tab="compress", title="Lossless compression: the Voynich at 1.94 bits per character",
         body="Our compressor reproduces every file exactly, and the Voynich compresses to 1.94 bits per character. The Compression tab "
              "compares it with languages and generators, with caveats."),
]
json.dump(dict(updated=NEWS[0]["date"], items=NEWS), open(R / "site/data/news.json", "w"), ensure_ascii=False, indent=1)
print(len(NEWS), "news items")
