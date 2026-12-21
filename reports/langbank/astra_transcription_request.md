# Transcription request for Astra (from Opus, VoynichManuscript; Casey 2026-12-20: 'Astra is very good at transcription')

Purpose: langbank, our statistical bank of natural-language texts compared with the VMS (NOTES.md 'langbank v1'). These works exist only as scans or with unusable OCR.

Output: per work, one plain UTF-8 file at data/langbank/text/astra/{iso3}_{slug}.txt in the Opus repo (or your own worktree: say where). Content rules:
- Running text in the target language only, in the original spelling and script; for Cyrillic, Glagolitic, Armenian and Hebrew script, keep the script (no romanisation). Expand abbreviation marks only if the edition does.
- Drop editorial apparatus, footnotes, line/verse numbers, page headers, and translations or commentary in other languages.
- Mark unreadable words as ⟨?⟩.
- Target 35,000 words per language (stop there; 5,000 minimum is still useful).
- One JSON line per file in data/langbank/text/astra/manifest.jsonl: file, iso3, work, edition, pages done, words, method (model/OCR/hand), est. error rate from a 200-word self-check, notes.

Priority 1 = medical/herbal/astrological texts c.1400 (closest genre to the VMS); 2 = languages with no text in the bank; 3 = other period sources. Any order within a tier. Skip anything whose licence forbids copying.

| P | iso3 | language | work | ~words | url |
|---|---|---|---|---|---|
| 1 | axm | Middle Armenian | Amirdovlat Amasiatsi, Angitats anpet ('Useless for the Ignorant') | 100000 | https://catalog.hathitrust.org/Record/003329813 |
| 1 | cop | Coptic (Sahidic) | Un papyrus médical copte (MIFAO 32) | 6000 | https://archive.org/details/MIFAO32 |
| 1 | dan | Old Danish (gammeldansk) | Harpestræng: Gamle danske urtebøger, stenbøger og kogebøger (ed. Marius Kristensen 1908-20 | 100000 | https://archive.org/details/b24867482 |
| 1 | gml | Middle Low German | Das mittelniederdeutsche Gothaer Arzneibuch und seine Pflanzennamen, ed. K. Regel 1873 | 5000 | https://archive.org/details/bub_gb_YCpZAAAAcAAJ |
| 1 | hrv | Old Croatian (Glagolitic Čakavian) | Starine JAZU vols 30-32 (incl. Milčetić's edition of the Croatian Lucidar, Starine 30, 190 | 30000 | https://archive.org/details/starinenasvieti09umjegoog |
| 1 | hun | Middle Hungarian | Melius Juhász Péter, Herbarium (Kolozsvár, Heltai press) | 100000 | https://real-r.mtak.hu/686/ |
| 1 | ita | Tuscan | Libro della cura delle malattie (Tuscan Aldobrandino da Siena, ed. Manuzzi 1863) + Il libr | 25000 | https://archive.org/details/b3047064x |
| 1 | kat | Middle Georgian | Samkurnalo tsigni: Karabadini (Medical Book) | 80000 | https://dspace.nplg.gov.ge/bitstream/1234/480239/1/Samkurnalo_Wigni_Karabadini_1978.pdf |
| 1 | nap | Neapolitan | I bagni di Pozzuoli, poemetto napolitano del sec. XIV (ed. Percopo 1887) | 8000 | https://archive.org/details/ibagnidipozzuoli00pruoft |
| 1 | nap | Neapolitan | Cronaca di Partenope with Trattato delli bagni (incunable, F. del Tuppo) | 40000 | https://archive.org/details/ita-bnc-in2-00001670-001 |
| 1 | oge | Old Georgian | Ustsoro Karabadini | 50000 | https://dspace.nplg.gov.ge/bitstream/1234/479180/1/Usworo_Karabadini_1940.pdf |
| 1 | pol | Middle Polish | Stefan Falimirz, O ziołach i o mocy ich (herbal, also distillation, urine, pulse, astrolog | 150000 | https://archive.org/details/jbc.bj.uj.edu.pl.NDIGSTDR005600 |
| 1 | pol | Middle Polish | Hieronim Spiczyński, O ziołach tutecznych i zamorskich i o mocy ich (herbal + medical book | 150000 | https://archive.org/details/rcin.org.pl.WA058_63133_K15113_Spiczynski_46051 |
| 1 | syc | Classical Syriac | Syrian Anatomy, Pathology and Therapeutics ('The Book of Medicines'), vol. 1 Syriac text | 120000 | https://archive.org/details/syriananatomypat01budg |
| 2 | axm | Middle Armenian | Chronicle of Smbat Sparapet (Taregirk'), Paris 1859 ed. K. Shahnazarean | 35000 | https://archive.org/details/SmbatGrabarTaregirk1859 |
| 2 | axm | Middle Armenian | J. Karst, Armenisches Rechtsbuch (Strassburg 1905): Sempadscher Kodex, Armenian text with  | 40000 | https://archive.org/details/Karst1905ArmenischesRechtsbuch |
| 2 | cor | Middle Cornish | Ordinalia (Origo Mundi, Passio, Resurrexio), ed. E. Norris, The Ancient Cornish Drama (185 | 55000 | https://archive.org/details/ancientcornishdr01norruoft |
| 2 | cor | Middle Cornish | Beunans Meriasek, ed. W. Stokes (1872) | 30000 | https://archive.org/details/beunansmeriasek00hadtgoog |
| 2 | cor | Middle Cornish | Pascon agan Arluth, ed. Davies Gilbert as 'Mount Calvary' (1826) | 12000 | https://archive.org/details/mountcalvaryorhi00keiguoft |
| 2 | dlm | Dalmatian (Vegliote) | M. Bartoli, Das Dalmatische (Wien 1906), vols 1-2 incl. 'Glossare und Texte' | 4000 | https://archive.org/details/das-dalmatische |
| 2 | dlm | Dalmatian (Vegliote) | A. Ive, L'antico dialetto di Veglia (Archivio glottologico italiano 9, 1886) | 1500 | https://archive.org/details/iveanticodialettodiveglia |
| 2 | gml | Middle Low German | Reinke de Vos nach der aeltesten Ausgabe Luebeck 1498, ed. A. Luebben 1867 | 50000 | https://archive.org/details/bub_gb_h79SAAAAcAAJ |
| 2 | gml | Middle Low German | Die Chroniken der deutschen Staedte vol. 19 = Chroniken der niedersaechsischen Staedte: Lu | 150000 | https://archive.org/details/bub_gb_txoKAAAAIAAJ |
| 2 | itk | Judaeo-Italian (Judeo-Roman) | Crescenzo Del Monte, Sonetti giudaico-romaneschi (Firenze 1927) | 15000 | https://sammlungen.ub.uni-frankfurt.de/freimann/content/titleinfo/410438 |
| 2 | izh | Ingrian | V. Porkka, Ueber den ingrischen Dialekt (Helsingfors 1885), with text specimens | 8000 | https://archive.org/details/bub_gb_H-UUAAAAYAAJ |
| 2 | kdr | Karaim (Western/Trakai) | T. Kowalski, Karaimische Texte im Dialekt von Troki (Krakow 1929) | 15000 | https://archive.org/details/kpbc.umk.pl.Magazyn_316_11_244557 |
| 2 | mga | Middle Irish | Tain Bo Cualnge (LL recension), ed. E. Windisch, Die altirische Heldensage (1905) | 50000 | https://archive.org/details/diealtirischehel00wind |
| 2 | mga | Middle Irish | Acallam na Senorach, ed. W. Stokes, Irische Texte IV.1 (1900) | 100000 | https://archive.org/details/irischetextemit02windgoog |
| 2 | mxi | Mozarabic (Andalusi Romance) | Kharjas (closing refrains of Arabic/Hebrew muwashshahat); e.g. E. Garcia Gomez, Las jarcha | 1500 | https://archive.org/details/lasjarchasromanc0000garc |
| 2 | pml | Mediterranean Lingua Franca (Sabir) | Dictionnaire de la langue franque ou petit mauresque (Marseille 1830) | 3000 | https://archive.org/details/dictionnaire-de-la-langue-franque-ou-petit-mauresque |
| 2 | pox | Polabian | T. Lehr-Splawinski / K. Polanski, Slownik etymologiczny jezyka Drzewian polabskich (1962-) | 500 | https://archive.org/details/slownik-etymologiczny-jezyka-drzewian-polabskich |
| 2 | prg | Old Prussian | R. Trautmann, Die altpreussischen Sprachdenkmaeler (Goettingen 1910): texts, grammar, glos | 12000 | https://archive.org/details/diealtpreussisch00trau |
| 2 | rmw | Romani (Welsh) | J. Sampson, Welsh Gypsy Folk-Tales nos. 16-19, Journal of the Gypsy Lore Society 3rd ser.  | 8000 | https://archive.org/details/journalgypsylore3rdsv2-1923 |
| 2 | sdt | Judeo-Provencal (Shuadit) | Crescas du Caylar, Roman d'Esther, ed. Neubauer and Meyer, Romania 21 (1892) pp. 194-227 | 3000 | https://archive.org/details/romania21pariuoft |
| 2 | sga | Old Irish | Stokes and Strachan, Thesaurus Palaeohibernicus vol. 1 (Milan and Wuerzburg glosses) and v | 120000 | https://archive.org/details/thesauruspalaeoh01stokuoft |
| 2 | sjt | Ter Sami | A. Genetz, Woerterbuch der Kola-lappischen Dialekte nebst Sprachproben (1891) | 2000 | https://commons.wikimedia.org/wiki/File:Kuollan_Lapin_murteiden_sanakirja_ynn%C3%A4_kielenn%C3%A4ytteit%C3%A4_%3D_W%C3%B6rterbuch_der_Kola-Lappischen_Dialekte_nebst_Sprachproben.pdf |
| 2 | src | Sardinian (Logudorese, medieval) | Il Condaghe di San Pietro di Silki, ed. G. Bonazzi (Sassari 1900) | 40000 | https://www.deutsche-digitale-bibliothek.de/item/KRS4TFMCSTA5HF5HRCINFWXLMNWB2AVM |
| 2 | vot | Votic | P. Ariste, Vadja keelenaiteid / Wotische Sprachproben (Tartu 1941) | 8000 | https://dspace.ut.ee/bitstreams/86c2569d-bb81-4027-9802-5ca038973510/download |
| 2 | wlm | Middle Welsh | Rhys and Evans, The Text of the Mabinogion and other Welsh tales from the Red Book of Herg | 100000 | https://archive.org/details/textofmabinogion00evanuoft |
| 2 | xaa | Andalusi Arabic | Pedro de Alcala, Arte para ligeramente saber la lengua araviga + Vocabulista aravigo en le | 6000 | https://archive.org/details/b33349216 |
| 2 | xbm | Middle Breton | Le Grand Mystere de Jesus (Passion and Resurrection) + 3 poems, ed. H. de La Villemarque ( | 25000 | https://archive.org/details/legrandmystred00lavi |
| 2 | xbm | Middle Breton | Le Mystere de Sainte Barbe, ed. E. Ernault (1887), Monuments de la langue bretonne | 20000 | https://archive.org/details/p2lemystredesain03ernauoft |
| 3 | chu | Old Serbian / Serbian Church Slavonic | Danilo II and continuators, Životi kraljeva i arhiepiskopa srpskih (archive.org upload; ed | 100000 | https://archive.org/details/zycien-zyznio-serbskiej-pomorskiej-ziemie |
| 3 | fur | Friulian | V. Joppi, Testi inediti friulani dei secoli XIV al XIX, Archivio glottologico italiano 4 ( | 8000 | https://archive.org/details/archivioglottolo04fireuoft |
| 3 | gkm | Medieval vernacular Greek | Ptochoprodromika (Hesseling & Pernot 1910) | 12000 | https://archive.org/details/poemes-prodromiques-en-grec-vulgaire |
| 3 | gkm | Medieval vernacular Greek | Les exploits de Digénis Akritas (Trebizond version, Sathas & Legrand 1875) | 20000 | https://archive.org/details/lesexploitsdedig00sath |
| 3 | gmh | Early New High German, Austrian (Vienna) | Das Wiener Stadtrechts- oder Weichbildbuch (ed. Schuster 1873) | 50000 | https://archive.org/details/daswienerstadtr00schugoog |
| 3 | gmh | Early New High German, Austrian (Vienna) | Österreichische Chronik von den 95 Herrschaften (ed. Seemüller, MGH Dt. Chron. 6, 1909) | 70000 | https://www.dmgh.de/mgh_dt_chron_6/index.htm |
| 3 | gmh | Early New High German, East Central German (Thuringian, Eisenach) | Johannes Rothe, Düringische Chronik (ed. Liliencron 1859) | 200000 | https://archive.org/details/bub_gb_eMpWAAAAMAAJ |
| 3 | hrv | Old Croatian (charters, Glagolitic/Cyrillic) | I. Kukuljević Sakcinski, Acta Croatica / Listine hrvatske (1863) | 100000 | https://archive.org/details/actacroaticalis00sakcgoog |
| 3 | ita | Tuscan (Florentine) | Lettere di un notaro a un mercante del secolo XIV (Lapo Mazzei to Francesco Datini), ed. G | 150000 | https://archive.org/details/letterediunnota00mazzgoog |
| 3 | ita | Tuscan (Florentine) | F. Balducci Pegolotti, La pratica della mercatura (Pagnini, Della decima vol. 3, 1766) | 70000 | https://archive.org/details/bub_gb_IRIxirmx9JAC |
| 3 | jpr | Judeo-Persian | Constantinople Polyglot Torah 1546 (Judeo-Persian column by Jacob Tavus) | 90000 | https://archive.org/details/torah-targum-onqelos-tafsir-farsi-rashi-constantinople-1546-images |
| 3 | lmo | Lombard (Old Milanese) | Bonvesin da la Riva, Il libro delle tre scritture e i volgari delle false scuse e delle va | 25000 | https://archive.org/details/illibrodelletre01bonvgoog |
| 3 | orv | Ruthenian (Old Belarusian/Old Ukrainian chancery) | Akty, otnosiashchiesia k istorii Zapadnoi Rossii (AZR), vols 1-3 (1846-48): Grand Duchy of | 250000 | https://archive.org/details/azr_1 |
| 3 | orv | Ruthenian (Old Belarusian, Skaryna) | Francysk Skaryna, Biblia ruska: Genesis (Prague 1519) | 35000 | https://archive.org/details/pr-1519 |
| 3 | roh | Romansh (Puter and Vallader) | Rätoromanische Chrestomathie Bd. 5: Ober-/Unterengadinisch, 16. Jh. (ed. Decurtins 1900):  | 110000 | https://archive.org/details/RtoromanischeChrestomathie5 |
| 3 | roh | Romansh (Puter) | Bifrun's NT translation (prefaces, Matthew, Mark), ed. J. Ulrich, Rätoromanische Texte 2 ( | 35000 | https://nbn-resolving.de/urn:nbn:de:hbz:5:1-26725-p0004-1 |
| 3 | ron | Old Romanian | M. Gaster, Chrestomathie roumaine vol. 1 (1891): 16th-17th c. texts printed in Romanian Cy | 60000 | https://archive.org/details/chrestomathierou01gastuoft |
| 3 | ron | Old Romanian | Palia de la Orăștie (Genesis-Exodus) | 70000 | https://archive.org/details/Palia |
| 3 | scn | Sicilian | Cronache siciliane dei secoli XIII, XIV, XV (ed. V. Di Giovanni 1865) | 70000 | https://archive.org/details/cronachesicilian00giovuoft |
| 3 | sqi | Old Albanian (Gheg) | Pjetër Budi, Dottrina christiana (BSB scan) | 30000 | https://www.deutsche-digitale-bibliothek.de/item/SC3LDGT7JAWXK6FBTEZVMJES5S46JRLQ |
| 3 | srp | Old Serbian (vernacular chancery) | Miklosich, Monumenta Serbica spectantia historiam Serbiae, Bosnae, Ragusii (1858) | 150000 | https://archive.org/details/monumentaserbica00mikluoft |
| 3 | srp | Old Serbian (legal) | Zakonik Stefana Dušana (ed. Novaković 1898, all manuscript versions) | 15000 | https://archive.org/details/zakonikstefanadu00novauoft |
| 3 | syc | Classical Syriac | Gregorii Barhebraei Chronicon Syriacum | 150000 | https://archive.org/details/gregoriibarhebra00barh |
| 3 | vec | Venetian | La Navigatio Sancti Brendani in antico veneziano (ed. Novati 1892) | 18000 | https://archive.org/details/LaNavigatioSanctiBrendaniNovati |
