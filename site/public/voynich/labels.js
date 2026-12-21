/* Picture labels · register before app.js binds navigation. No fetch until opened. */
(() => {
  'use strict';
  const words = document.querySelector('.tabs button[data-tab="words"]');
  if (!words || document.getElementById('tab-labels')) return;
  words.insertAdjacentHTML('afterend', `<button role="tab" data-cat="text" data-tab="labels"
    aria-selected="false" aria-controls="tab-labels" id="pl-tab">Picture labels</button>`);
  const panel = document.createElement('section');
  panel.id = 'tab-labels';
  panel.className = 'tab';
  panel.setAttribute('role', 'tabpanel');
  panel.setAttribute('aria-labelledby', 'pl-tab');
  document.querySelector('main').append(panel);
  const q = s => panel.querySelector(s);
  const pageSize = 10;
  let bank, data, page = 0;
  const names = {Zodiac:'Zodiac', Baths:'Baths', Plants:'Plants & vessels'};
  const fmt = n => n.toLocaleString('en-US');
  const pct = x => (100*x).toFixed(1) + '%';
  const points = x => (x < 0 ? '−' : '+') + Math.abs(100*x).toFixed(1);
  const ratio = m => fmt(m.multi) + ' / ' + fmt(m.n);
  const code = s => `<code>${s}</code>`;
  const parts = a => a.map(code).join('<span class="pl-cut"> · </span>');
  function folio(addr) {
    const f = 'f' + addr.split('.')[0];
    return `<a href="?tab=ms#${f}" data-folio="${f}" title="Open ${f} in the manuscript viewer">f${addr} ↗</a>`;
  }
  function plate(index) {
    const [addr, ref] = bank.plates[index];
    const [, , raw, pieces] = data.table.find(row => row[0] === addr);
    const note = [
      'The label sits just below a green leaf. Look for the gap before the last group of signs in the prose.',
      'The label is above a figure’s head. The middle line on the other leaf has a small gap after the first two signs.',
      'The inner ring of Pisces, around eight o’clock, shown turned 120° clockwise. Compare the middle line in the prose.'
    ][index];
    const guides = [[[77,210,254],[130,160,263]], [[159,119,126],[151,153,159]], [[130,155,181],[97,169,257]]][index];
    const shot = (location, word, which) => {
      const [x,y,w] = guides[which];
      const title = which ? 'Prose on another leaf' : 'Picture label';
      return `<figure>
        <figcaption><span>${title}</span>${folio(location)}</figcaption>
        <div class="pl-photo"><img width="450" height="250" src="data/labels/${location}.webp"
          alt="${title}, f${location}, transcribed ${word}">
          <span aria-hidden="true" style="left:${pct(x/450)};top:${pct(y/250)};width:${pct(w/450)}"></span>
        </div>
        <div class="pl-word">${code(word)}</div></figure>`;
    };
    q('#pl-photos').innerHTML = shot(addr,raw,0) + shot(ref,pieces.join(' '),1);
    q('#pl-caption').textContent = note;
    panel.querySelectorAll('[data-plate]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.plate === index));
  }

  function bars(group) {
    const {label,body} = data.stats[group];
    const bar = (name, numbers) => {
      const percent = pct(numbers.multi/numbers.n);
      return `<div class="pl-bar"><span>${name}</span><span><i style="width:${percent}"></i></span>
        <b>${percent}</b><small>${ratio(numbers)}</small></div>`;
    };
    return `<div class="pl-bars"><strong>${names[group]}</strong>
      ${bar('Labels',label)}${bar(group==='Zodiac' ? 'Ring text' : 'Prose',body)}</div>`;
  }

  function findings() {
    const {stats, phrase:p, shuffle:[s,strict]} = data;
    const {label,body,matched:[edges,m]} = stats.Prose;
    const plants = stats.Plants.matched[1];
    q('#pl-results').innerHTML = `
      <article>
        <h3>How often does a word divide?</h3>
        <p>We split words into blocks using recurring endings. The bars show the share with <b>two or more blocks</b>.</p>
        ${Object.keys(names).map(bars).join('')}
        <p>In the baths and plant sections together, <strong>${pct(label.multi/label.n)}</strong> of labels divide, against <strong>${pct(body.multi/body.n)}</strong> of prose words.</p>
        <p class="pl-test"><b>Matching changes the picture.</b> Compare words on the same panel with the same length and outer signs. The gap is ${points(edges.delta)} percentage points. Also match the presence of ${code('e')} and ${code('i')} and it becomes <strong>${points(m.delta)} points</strong>.</p>
        <details><summary>How many comparisons survived?</summary>
          <p>Only ${m.n} of ${label.n} labels had a match after both checks. Of these, ${m.informative} differed from at least one match. Across all pairs the label alone divided ${m.wins} times, prose alone ${m.losses} times, with ${m.ties} ties.</p>
          <p>We averaged first within each label and then within each leaf, giving every leaf equal weight. The sample changes as we add checks. Baths account for most of the reversal. We cannot tell what caused it.</p>
          <p>On the plant and vessel pages reserved for this prediction, the label alone divided in ${plants.wins} of ${plants.wins+plants.losses} decisive comparisons. The target was 65%. The prediction failed.</p>
        </details>
      </article>
      <article>
        <h3>Do the same parts turn up together?</h3>
        <p>We looked for two blocks of at least two signs each, then searched prose on other leaves for both words.</p>
        <dl class="pl-count">
          <div><dt>Eligible labels</dt><dd>${p.eligible}</dd></div>
          <div><dt>Both parts occur as words</dt><dd>${p.free}</dd></div>
          <div><dt>Side by side, same order</dt><dd>${p.forward}</dd></div>
          <div><dt>Side by side, reversed</dt><dd>${p.reverse}</dd></div>
        </dl>
        <p>The ${p.forward} matches cover ${p.distinct} different spellings on ${p.hitLeaves} leaves. The proposed divisions beat arbitrary cuts by ${(100*p.delta).toFixed(1)} percentage points. That test favors cuts at common word endings.</p>
        <p class="pl-test"><b>Common parts explain much of the match.</b> Swap second blocks among labels on the same leaf and we expect ${s.expected.toFixed(1)} matches. We found <strong>${s.seen}</strong>, or ${(s.seen/s.expected).toFixed(2)}× expectation. The test required 1.5× in both transcriptions.</p>
        <details><summary>How strong is the evidence?</summary>
          <p>The first test allowed all other cuts with at least two signs on each side. Labels with four signs have no alternative. One-sided leaf test, p = ${p.p.toFixed(6)}.</p>
          <p>We registered a harder test after seeing that result. Over 19,999 shuffles, the central 95% ranged from ${s.range[0]} to ${s.range[1]} pairs. The upper-tail p was ${s.p}. Keeping the second block’s length fixed and using divisions after l, m, n or r gave ${strict.seen} vs ${strict.expected.toFixed(1)} expected, p = ${strict.p}.</p>
          <p>We required both 1.5× expectation and p ≤ 0.01 in each transcription. The pairings fell short. A smaller effect remains possible.</p>
        </details>
      </article>`;
  }

  function entry([a,section,raw,b,peers,pair]) {
    const common = bank.firm[a];
    const together = pair && pair[2];
    const status = common ? 'Both readings' : together ? 'Pair found' : pair ? 'No pair' : 'Outside test';
    const examples = peers.map(([loc,w,g]) => `<li>${folio(loc)} ${code(w)} <span>${parts(g)}</span></li>`).join('');
    const witness = (w,loc) => `<div>${code(w)} ${loc ? folio(loc) : 'unseen'}</div>`;
    return `<details class="pl-entry">
        <summary><span>f${a}</span> ${code(raw)} <span>${names[section]}</span>
          <span class="${together ? 'pl-hit' : ''}">${status}</span></summary>
        <div class="pl-extra">
          <div><h4>${folio(a)} · ${parts(b)}</h4>
            ${raw!==b.join('') ? '<p>Rare signs normalized for the comparison.</p>' : ''}
            ${pair ? `<p>Examples in prose on other leaves</p>${witness(b[0],pair[0])}${witness(b[1],pair[1])}
              ${witness(b.join(' '),pair[2])}${witness([b[1],b[0]].join(' '),pair[3])}` :
              '<p>The pair test requires exactly two blocks of at least two signs each.</p>'}
            ${common ? `<p><b>Same two words in both readings with a firm space</b></p>${common.map(folio).join(' · ')}` : ''}
          </div>
          <div><h4>Matched ${section==='Zodiac' ? 'ring text' : 'prose'} on this panel (${peers.length})</h4>
            ${examples ? `<ul>${examples}</ul>` : '<p>No word matches on length, outer signs and presence of e and i.</p>'}
          </div>
        </div>
      </details>`;
  }

  function catalogue(reset = true) {
    if (reset) page = 0;
    const search = q('#pl-search').value.trim().toLowerCase();
    const section = q('#pl-group').value;
    const filter = q('#pl-filter').value;
    const rows = data.table.filter(([a,group,word,b,peers,pair]) =>
      (!search || ('f'+a).includes(search) || word.includes(search) || b.join(' ').includes(search)) &&
      (!section || group===section) &&
      (!filter || (filter==='matched' && peers.length) || (filter==='firm' && bank.firm[a]) ||
        (filter==='pair' && pair?.[2]) || (filter==='miss' && pair && !pair[2]) ||
        (filter==='reverse' && pair?.[3]) || (filter==='single' && b.length===1)));
    const start = pageSize * page;
    const slice = rows.slice(start, start+pageSize);
    q('#pl-count').textContent = rows.length === 1 ? '1 label' :
      rows.length ? `${start+1}–${start+slice.length} of ${rows.length} labels` : 'No labels found';
    q('#pl-prev').disabled = !page;
    q('#pl-next').disabled = start + pageSize >= rows.length;
    q('#pl-list').innerHTML = slice.map(entry).join('') || '<p>Try a shorter spelling or clear the filters.</p>';
  }

  function update() {
    const src = q('#pl-source').value, mode = q('#pl-space').value;
    data = bank[src][mode] || bank[src].join;
    q('#pl-note').textContent = `${data.table.length} single-word labels. ` + (src==='IT'
      ? 'Takahashi gives the same results under either spacing rule.'
      : 'Uncertain spaces are marked by commas in this transcription.');
    findings();
    catalogue();
  }

  function render() {
    const n = Object.keys(bank.firm).length;
    const k = Object.values(bank.firm).flat().length;
    panel.innerHTML = `<div class="pl-scroll"><div class="pl-page">
      <div class="pl-title"><h1>Picture labels</h1><button id="pl-browse">Browse all labels ↓</button></div>
      <p class="pl-intro">Both transcriptions agree on <strong>${n} picture labels</strong> that also appear as two consecutive words on another leaf. Common endings account for many of these matches. We can compare the spacing, but we still don’t know what the labels mean.</p>
      <div class="pl-gallery">
        <div class="pl-flex">
          <div class="pl-choice" role="group" aria-label="Example">
            <button data-plate="0">Plant</button><button data-plate="1">Bath</button><button data-plate="2">Zodiac</button>
          </div>
          <label><input type="checkbox" id="pl-guides" checked> Mark words</label>
        </div>
        <div id="pl-photos" class="pl-grid"></div>
        <div class="pl-flex"><span id="pl-caption" aria-live="polite"></span><button id="pl-agreed">See all ${n} matches ↓</button></div>
      </div>
      <div class="pl-flex pl-config"><h2>Testing the pattern</h2>
        <div class="pl-tools">
          <label>Transcription <select id="pl-source"><option value="ZL">Zandbergen–Landini</option><option value="IT">Takahashi</option></select></label>
          <label>Uncertain spaces <select id="pl-space"><option value="join">Join</option><option value="split">Split</option></select></label>
        </div>
      </div>
      <p id="pl-note" aria-live="polite"></p>
      <div class="pl-grid" id="pl-results"></div>
      <details class="pl-method"><summary>Why match on e and i? A clue from five bath drawings</summary>
        <p>On ${folio('77r.49')} a label reads ${code('otchdy')}. On the same page a line of prose has ${code('otedy')} at ${folio('77r.25')}. The sign we write as ch changes to e. Four more pairs differ by just one sign.</p>
        <ul>
          <li>${folio('75v.36')} ${code('olkchy')} and ${folio('75v.15')} ${code('olkey')}</li>
          <li>${folio('78r.2')} ${code('okchdy')} and ${folio('78r.13')} ${code('okedy')}</li>
          <li>${folio('80r.2')} ${code('olchdy')} and ${folio('80r.34')} ${code('olchey')}</li>
          <li>${folio('83v.34')} ${code('okchdy')} and ${folio('83v.8')} ${code('okchey')}</li>
        </ul>
        <p>In an earlier test on f75–84 and f87–102 we paired words of the same length and outer signs on one panel. When just one lacked both e and i, we picked it as the label. Zandbergen–Landini gave <b>205 correct, 31 wrong and 290 ties</b>. Takahashi gave 235, 33 and 289. Words can appear in several pairs. Without reuse the first file gave 49 correct, 6 wrong and 66 ties. This suggests a spelling preference. The drawings alone cannot tell us why.</p>
        <p>These are fixed results from 18 December. See collab/gpt/tablet_replay.py.</p>
      </details>
      <details class="pl-method"><summary>Selection, block rules and sources</summary>
        <p>We included single readable words marked as labels in the transcription on f70v–73v, f75–84, f88–89 and f99–102. Positions beside drawings do not prove what a word refers to. We excluded unresolved signs. Local comparisons use circular writing in the zodiac and paragraph text elsewhere.</p>
        <p>The letters are EVA sign names. A dot between blocks marks a proposed cut. A space in prose comes from the transcription. For example, ${parts(['okal','dal'])} divides after the first l. We count ch, sh and crossed gallows as single signs, normalize rare letters and split after l, m, n or r and certain occurrences of i, o, a or y. We keep oe together. This approximates <a href="https://www.voynich.nu/wmod/m1_dev.html" target="_blank" rel="noreferrer">René Zandbergen’s model</a> in two different files. His <a href="https://www.voynich.nu/wmod/m2_wrd2blk.html" target="_blank" rel="noreferrer">Table 10</a> uses another transcription.</p>
        <p>For a pair we require adjacent words on a single uninterrupted prose line on a different numbered leaf, excluding both faces of the source leaf. The strict list requires the identical caption and pair on the same respective lines in both files, no substitutions and a firm space. Its ${n} labels give ${k} links to prose rows. The two files describe the same manuscript. We chose the three examples after counting.</p>
        <p>Beinecke MS 408, Yale University Library · ZL3b-n and IT2a-n · 20 December 2026. Registrations 23ff8f1c8, cda294f53 and 70bda4255. Scripts in collab/gpt/ are picture_parts.py, picture_shuffle.py and picture_export.py.</p>
      </details>
      <div id="pl-index">
        <div class="pl-flex"><h2>Label index</h2><button id="pl-reset">Clear filters</button></div>
        <p>Expand a label to see its blocks, local comparisons and prose examples. Links open the full manuscript page. The number after the dot identifies the line or label in the transcription.</p>
        <div class="pl-tools">
          <input id="pl-search" type="search" aria-label="Find a label or folio" placeholder="Try okaldal or f80r">
          <select id="pl-group" aria-label="Section"><option value="">All sections</option><option value="Zodiac">Zodiac</option><option value="Baths">Baths</option><option value="Plants">Plants &amp; vessels</option></select>
          <select id="pl-filter" aria-label="Evidence"><option value="">All labels</option><option value="firm">Both readings agree</option><option value="pair">Pair found</option><option value="miss">Pair absent</option><option value="reverse">Reverse pair found</option><option value="matched">Has a local match</option><option value="single">One block</option></select>
        </div>
        <div class="pl-flex pl-pages"><span id="pl-count" role="status"></span><div><button id="pl-prev">Previous</button> <button id="pl-next">Next</button></div></div>
        <div id="pl-list"></div>
      </div>
      <div class="pl-foot"><button id="pl-top">Back to examples ↑</button></div>
    </div></div>`;

    function clear(filter) {
      q('#pl-search').value = q('#pl-group').value = '';
      q('#pl-filter').value = filter;
      catalogue();
    }
    function jump(filter) {
      clear(filter);
      q('#pl-index').scrollIntoView();
      q('#pl-search').focus({preventScroll:true});
    }
    q('#pl-browse').onclick = () => jump('');
    q('#pl-agreed').onclick = () => jump('firm');
    q('#pl-reset').onclick = () => clear('');
    q('#pl-top').onclick = () => { q('.pl-scroll').scrollTop = 0; q('#pl-browse').focus(); };
    q('#pl-prev').onclick = () => { page--; catalogue(false); };
    q('#pl-next').onclick = () => { page++; catalogue(false); };
    q('#pl-source').onchange = q('#pl-space').onchange = update;
    q('#pl-group').onchange = q('#pl-filter').onchange = q('#pl-search').oninput = () => catalogue();
    q('#pl-guides').onchange = e => q('#pl-photos').classList.toggle('pl-unmarked', !e.target.checked);
    panel.querySelectorAll('[data-plate]').forEach(b => b.onclick = () => plate(+b.dataset.plate));
    panel.addEventListener('click', e => {
      const link = e.target.closest('a[data-folio]');
      if (!link || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
      const i = window.VOY?.pages.findIndex(p => p.folios.includes(link.dataset.folio));
      if (i >= 0) { e.preventDefault(); window.showTab('ms'); window.go(i); }
    });
    update();
    plate(0);
  }
  async function load() {
    try {
      panel.textContent = 'Loading picture labels…';
      const response = await fetch('data/labels.json', {cache:'no-cache'});
      if (!response.ok) throw Error(response.status);
      bank = await response.json();
      render();
    } catch (error) {
      console.error('Picture labels', error);
      panel.innerHTML = '<p>Picture labels could not be loaded. <button>Retry</button></p>';
      q('button').onclick = load;
    }
  }
  const observer = new MutationObserver(() => {
    if (!panel.classList.contains('active')) return;
    observer.disconnect();
    load();
  });
  observer.observe(panel, {attributes:true,attributeFilter:['class']});
})();
