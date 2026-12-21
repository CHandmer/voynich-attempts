"""Gazetteer of ports (and a few inland trade cities reached through them) with documented European presence or visits up to 1440,
and the languages present there. Evidence classes: colony | quarter (merchant quarter, fondaco or consulate) | mission (bishopric or friary) |
traveller (named in a European traveller's account). Sources are standard secondary accounts; traveller itineraries are NOT checked against the
primary texts (flagged 'secondary'). Language -> corpus rows used by scripts/port_languages.py (status generated from its output).
Imported by scripts/build_context.py."""
# (port, region, evidence class, European presence and years, source, languages)
PORTS = [
 # Black Sea and Caucasus
 ("Caffa (Feodosia)", "Black Sea", "colony", "Genoese colony 1266–1475", "Balard, La Romanie génoise (1978)", ["Ligurian Italian", "Kipchak (Cuman)", "Armenian", "Greek", "Karaim", "Hebrew", "Russian"]),
 ("Soldaia (Sudak)", "Black Sea", "colony", "Genoese 1365–1475", "Balard 1978", ["Greek", "Kipchak (Cuman)", "Armenian"]),
 ("Cembalo (Balaklava)", "Black Sea", "colony", "Genoese 1357–1475", "Balard 1978", ["Greek", "Crimean Gothic", "Kipchak (Cuman)"]),
 ("Tana (Azov)", "Black Sea", "quarter", "Venetian and Genoese posts from the 1330s; Barbaro resident 1436–1452", "Barbaro, Viaggio alla Tana", ["Kipchak (Cuman)", "Russian", "Circassian", "Alan (Ossetian)", "Mongol"]),
 ("Matrega and Copa (Taman)", "Black Sea", "colony", "Genoese; Ghisolfi lords of Matrega from 1419", "Balard 1978", ["Circassian", "Kipchak (Cuman)", "Greek"]),
 ("Sevastopolis (Sukhumi)", "Black Sea", "quarter", "Genoese consul, 14th century", "Balard 1978", ["Abkhaz", "Mingrelian", "Georgian"]),
 ("Trebizond", "Black Sea", "quarter", "Genoese and Venetian quarters to 1461", "Karpov, The Empire of Trebizond and Venice (1986)", ["Greek", "Laz", "Armenian", "Georgian", "Turkish"]),
 ("Moncastro and Licostomo (Danube–Dniester mouths)", "Black Sea", "colony", "Genoese, 14th–15th century", "Balard 1978", ["Romanian", "Greek", "Kipchak (Cuman)", "Bulgarian"]),
 ("Pera / Galata (Constantinople)", "Black Sea", "colony", "Genoese suburb 1267–1453; Venetian quarter in the city", "Balard 1978", ["Greek", "Turkish", "Armenian", "Hebrew"]),
 ("Sarai and Astrakhan (Golden Horde, inland via Tana)", "Black Sea", "mission", "Franciscan custody of Gazaria and Sarai, 14th century", "Richard, La papauté et les missions d'Orient (1977)", ["Kipchak (Cuman)", "Mongol", "Russian", "Persian"]),
 ("Tabriz and Sultaniyya (inland via Trebizond)", "Persia", "mission", "Genoese and Venetian merchants; Dominican archbishopric of Sultaniyya 1318", "Richard 1977", ["Persian", "Azerbaijani Turkic", "Armenian", "Mongol"]),
 # Eastern Mediterranean
 ("Chios, Lesbos, Phocaea", "Aegean", "colony", "Genoese Maona of Chios 1346–1566; Gattilusio Lesbos 1355–1462", "Balard 1978", ["Greek", "Turkish"]),
 ("Crete (Candia), Negroponte, Modon, Coron, Corfu", "Aegean", "colony", "Venetian, 13th–15th century", "Thiriet, La Romanie vénitienne (1959)", ["Greek", "Albanian", "Hebrew"]),
 ("Rhodes", "Aegean", "colony", "Knights Hospitaller 1310–1522", "Luttrell, The Hospitallers in Cyprus, Rhodes, Greece and the West (1978)", ["Greek", "Hebrew"]),
 ("Famagusta and Nicosia (Cyprus)", "Levant", "colony", "Lusignan kingdom; Genoese Famagusta 1373–1464", "Edbury, The Kingdom of Cyprus and the Crusades (1991)", ["Greek", "Arabic", "Armenian", "Syriac"]),
 ("Beirut, Tripoli, Damascus, Aleppo", "Levant", "quarter", "Venetian and Genoese consuls and fondaci, 14th–15th century", "Ashtor, Levant Trade in the Later Middle Ages (1983)", ["Arabic", "Syriac", "Armenian", "Hebrew"]),
 ("Alexandria and Cairo", "Egypt", "quarter", "Venetian, Genoese and Catalan fondaci", "Ashtor 1983", ["Arabic", "Coptic", "Hebrew"]),
 # Western Mediterranean and Atlantic
 ("Tunis, Bougie, Honaine", "Maghreb", "quarter", "Genoese, Pisan and Catalan fondaci", "Dufourcq, L'Espagne catalane et le Maghrib (1966)", ["Arabic", "Berber", "Hebrew"]),
 ("Ceuta", "Maghreb", "colony", "Portuguese from 1415", "Russell, Prince Henry 'the Navigator' (2000)", ["Arabic", "Berber"]),
 ("Granada and Málaga", "Iberia", "quarter", "Genoese merchants in Nasrid ports", "Fábregas García, on the Genoese in Nasrid Granada", ["Andalusi Arabic", "Hebrew", "Castilian"]),
 ("Majorca, Valencia, Barcelona", "Iberia", "colony", "Crown of Aragon ports with Jewish and Muslim communities", "Abulafia, A Mediterranean Emporium (1994)", ["Catalan", "Arabic", "Hebrew"]),
 ("Malta and Sicily", "Central Mediterranean", "colony", "Crown of Aragon", "Abulafia 1994", ["Maltese (Siculo-Arabic)", "Sicilian", "Greek"]),
 ("Ragusa (Dubrovnik)", "Adriatic", "colony", "Venetian to 1358, then a Latin-run republic", "Krekić, Dubrovnik in the 14th and 15th Centuries (1972)", ["Croatian", "Dalmatian", "Italian"]),
 ("Canary Islands", "Atlantic", "colony", "Norman-Castilian conquest from 1402", "Le Canarien (chronicle)", ["Guanche"]),
 ("Morocco and Saharan coast (Cape Bojador 1434, Rio de Oro 1436)", "Atlantic", "traveller", "Portuguese voyages", "Zurara, Crónica da Guiné (secondary)", ["Berber", "Arabic"]),
 # Red Sea and Ethiopia
 ("Ethiopian court (inland via the Red Sea)", "Ethiopia", "traveller", "Pietro Rombulo resident c. 1407–1448; Ethiopian embassies to Venice 1402 and the Council of Florence 1441", "Salvadore, The African Prester John (2017), secondary", ["Ge'ez", "Amharic", "Tigrinya", "Oromo", "Arabic"]),
 ("Aden and Jeddah", "Red Sea", "traveller", "Conti on his return, 1430s", "Conti via Poggio, De varietate fortunae IV (secondary)", ["Arabic", "Somali"]),
 # Persian Gulf and India
 ("Hormuz", "Persian Gulf", "traveller", "Odoric c. 1321; Conti", "Yule, Cathay and the Way Thither (secondary)", ["Persian", "Arabic", "Balochi"]),
 ("Thana and Sopara (near Mumbai)", "India, west coast", "mission", "Four Franciscans martyred 1321; Jordan of Catalonia preached there", "Jordanus, Mirabilia descripta (secondary)", ["Marathi", "Konkani", "Gujarati", "Persian"]),
 ("Cambay and Broach (Gujarat)", "India, west coast", "traveller", "Jordan of Catalonia 1320s; Conti", "Yule; Poggio (secondary)", ["Gujarati", "Sindhi", "Persian", "Arabic"]),
 ("Honavar and the Kanara coast (Pacamuria, Mount Eli)", "India, west coast", "traveller", "Conti", "Poggio (secondary)", ["Kannada", "Tulu", "Konkani", "Malayalam"]),
 ("Calicut", "India, Malabar", "traveller", "Conti 1420s–1430s", "Poggio (secondary)", ["Malayalam", "Arabic", "Tamil"]),
 ("Cochin", "India, Malabar", "traveller", "Conti", "Poggio (secondary)", ["Malayalam", "Hebrew (Cochin Jews)", "Syriac"]),
 ("Quilon (Kollam)", "India, Malabar", "mission", "Latin bishopric 1329 (Jordan of Catalonia); Marignolli c. 1348", "Yule (secondary)", ["Malayalam", "Tamil", "Syriac (St Thomas Christians)", "Arabic"]),
 ("Vijayanagara (inland)", "India, Deccan", "traveller", "Conti c. 1420", "Poggio (secondary)", ["Kannada", "Telugu", "Sanskrit"]),
 ("Mylapore (San Thomé)", "India, Coromandel", "traveller", "Odoric c. 1322; Marignolli c. 1349; Conti", "Yule; Poggio (secondary)", ["Tamil", "Telugu", "Syriac"]),
 ("Bengal and the Ganges ports", "India, east", "traveller", "Conti", "Poggio (secondary)", ["Bengali", "Persian", "Sanskrit"]),
 ("Inland India (Deccan and eastern hills, trading through these ports)", "India, inland", "traveller", "no direct European presence; reached through the coastal ports", "—", ["Indian minority languages"]),
 ("Ceylon", "Sri Lanka", "traveller", "Marignolli c. 1349 (Adam's Peak); Conti", "Yule; Poggio (secondary)", ["Sinhala", "Tamil", "Pali"]),
 ("Maldives", "Indian Ocean", "traveller", "on the Arab route; no European visit attested before 1500 (Ibn Battuta, not European, 1343)", "—", ["Dhivehi"]),
 # Southeast and East Asia
 ("Arakan, Pegu, Ava, Tenasserim", "Myanmar", "traveller", "Conti", "Poggio (secondary)", ["Burmese", "Mon", "Arakanese"]),
 ("Sumatra (Samudra-Pasai) and Java", "Indonesia", "traveller", "Odoric c. 1323; Conti", "Yule; Poggio (secondary)", ["Malay", "Acehnese", "Javanese", "Sundanese"]),
 ("Champa", "Vietnam", "traveller", "Odoric", "Yule (secondary)", ["Cham", "Vietnamese"]),
 ("Zaytun (Quanzhou), Canton, Khanbaliq", "China", "mission", "Franciscan bishoprics 1307–c. 1368 (Andrew of Perugia at Zaytun; Marignolli 1342–46); ended with the Ming", "Yule (secondary)", ["Chinese", "Persian", "Uyghur", "Mongol"]),
]
# language -> corpus row keys in out_port_languages.json (roster names, eb:<id>, wiki:<code>, med:/genre:/verse:)
LANG = {
 "Ligurian Italian": ["Italian", "verse:Dante"], "Italian": ["Italian", "verse:Dante"], "Sicilian": ["Italian"],
 "Greek": ["Greek", "med:grc"], "Turkish": ["Turkish", "eb:turytc", "wiki:tr"], "Kipchak (Cuman)": ["wiki:crh", "wiki:kk", "wiki:tt"],
 "Armenian": ["Armenian-PART"], "Georgian": ["wiki:ka"], "Laz": [], "Mingrelian": ["wiki:xmf"], "Abkhaz": ["wiki:ab"],
 "Circassian": ["wiki:ady", "wiki:kbd"], "Alan (Ossetian)": ["wiki:os"], "Russian": ["Russian"], "Romanian": ["Romanian"], "Bulgarian": ["Bulgarian"],
 "Hebrew": ["Hebrew", "med:heb_med", "med:heb_med_pd"], "Hebrew (Cochin Jews)": ["Hebrew", "med:heb_med"], "Karaim": [], "Crimean Gothic": [],
 "Persian": ["Farsi", "med:fas_cla", "eb:pesOPV"], "Azerbaijani Turkic": ["eb:azb"], "Mongol": ["wiki:mn"], "Uyghur": ["eb:uigara"],
 "Arabic": ["Arabic", "med:ara_cla", "eb:arb-vd", "eb:arbnav", "eb:aeb", "wiki:ar"], "Andalusi Arabic": ["med:ara_cla"],
 "Coptic": ["Coptic-NT"], "Syriac": ["Syriac-NT", "eb:aii"], "Syriac (St Thomas Christians)": ["Syriac-NT", "eb:aii"],
 "Berber": ["Kabyle-NT", "Tachelhit-NT", "eb:rifa", "wiki:kab"], "Catalan": ["med:cat_med", "genre:cat_coch"], "Castilian": ["Spanish", "med:spa_old"],
 "Maltese (Siculo-Arabic)": ["wiki:mt"], "Croatian": ["Croatian"], "Dalmatian": [], "Albanian": ["Albanian"], "Guanche": [],
 "Ge'ez": [], "Amharic": ["Amharic", "eb:amh"], "Tigrinya": ["wiki:ti"], "Oromo": ["eb:gaze"], "Somali": ["Somali", "eb:som", "wiki:so"], "Balochi": ["eb:bcc"],
 "Marathi": ["Marathi"], "Konkani": ["wiki:gom"], "Gujarati": ["Gujarati-NT", "eb:guj2017"], "Sindhi": ["wiki:sd"], "Kannada": ["Kannada", "eb:kanokcv"],
 "Tulu": ["wiki:tcy"], "Malayalam": ["Malayalam", "eb:mal", "eb:mal2015", "wiki:ml"], "Tamil": ["eb:tam2017", "wiki:ta"], "Telugu": ["Telugu", "eb:tel2017"],
 "Sanskrit": ["wiki:sa"], "Bengali": ["eb:ben2006", "eb:benirv"], "Sinhala": ["wiki:si"], "Pali": ["wiki:pi"], "Dhivehi": ["eb:div", "wiki:dv"],
 "Burmese": ["Burmese", "eb:myajvb"], "Mon": [], "Arakanese": [], "Malay": ["eb:zlmKSZI", "eb:mkn", "wiki:ms"], "Acehnese": ["wiki:ace"], "Javanese": ["wiki:jv"],
 "Sundanese": ["wiki:su"], "Cham": [], "Vietnamese": ["Vietnamese"], "Chinese": ["Chinese-tok"],
 "Indian minority languages": "EB_INDIA",   # every eBible row whose description names India (filled in at build time)
}
