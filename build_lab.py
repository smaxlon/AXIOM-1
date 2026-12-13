"""Export an offline lab view from the verified dataset."""

import json
from pathlib import Path

from dataset import read_verified_dataset
from tokenizer import Tokenizer


ROOT = Path(__file__).resolve().parent
tokenizer = Tokenizer()
manifest, splits = read_verified_dataset(ROOT / "data")
samples = {}
for name, rows in splits.items():
    if name in ("train", "validation"):
        samples[name] = [
            {
                **row,
                "ids": tokenizer.encode(row["prompt"] + row["answer"]),
                "prefix": len(tokenizer.encode(row["prompt"], end=False)),
            }
            for row in rows[:8]
        ]

payload = json.dumps({"manifest": manifest, "samples": samples, "tokens": tokenizer.tokens})

page = """<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AXIOM-1 · Datenlabor</title>
<style>
* { box-sizing: border-box }
:root { color-scheme: dark; --bg:#0e1618; --panel:#151f21; --line:#2b3c3e; --text:#edf7f4; --muted:#a9bfba; --mint:#84e4c4 }
body { margin:0; background:var(--bg); color:var(--text); font:15px/1.5 system-ui,sans-serif }
header,main,footer { width:min(1136px,calc(100% - 48px)); margin:auto }
header { display:flex; align-items:center; justify-content:space-between; gap:20px; padding:24px 0; border-bottom:1px solid var(--line) }
.mono, output, th, .chip { font-family:Consolas,monospace }
.brand { letter-spacing:.16em; font-size:12px; color:var(--mint) }
.stage { color:var(--muted); font-size:13px }
a { color:var(--mint); text-underline-offset:3px }
h1 { margin:0; font-size:clamp(2.6rem,6.8vw,5.25rem); letter-spacing:-.065em; line-height:1 }
h2 { font-size:19px; letter-spacing:-.02em; margin:0 0 16px }
p { color:var(--muted); margin:0 }
.hero { padding:38px 0 26px }
.hero p { margin-top:12px; max-width:620px }
.metrics { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:1px; border:1px solid var(--line); background:var(--line); border-radius:12px; overflow:hidden }
.metric { background:var(--panel); padding:15px 20px }
.metric span { display:block; font-size:12px; color:var(--muted); margin-bottom:3px }
.metric output { display:block; font-size:clamp(18px,3vw,30px); color:var(--mint) }
.workspace { display:grid; grid-template-columns:1fr 1.15fr; align-items:start; gap:16px; margin:20px 0 }
.card { border:1px solid var(--line); background:var(--panel); border-radius:12px; padding:20px; min-width:0 }
table { width:100%; border-collapse:collapse; text-align:left }
th { color:var(--muted); font-size:12px; font-weight:normal }
td,th { padding:9px 5px 9px 0; border-bottom:1px solid var(--line) }
td:last-child,th:last-child { padding-right:0; text-align:right }
.hint { margin-top:15px; font-size:13px }
label { display:block; font-size:13px; color:var(--muted); margin-bottom:6px }
select { font:inherit; width:100%; color:var(--text); background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:8px }
select:focus-visible { outline:2px solid var(--mint); outline-offset:3px }
.expression { margin:12px 0; font:clamp(24px,4vw,36px)/1.2 Consolas,monospace; color:var(--text) }
.tokens { display:flex; flex-wrap:wrap; gap:6px }
.chip { display:grid; gap:2px; min-width:32px; border:1px solid var(--line); padding:4px 7px; border-radius:5px; background:var(--bg); text-align:center }
.chip small { color:var(--muted); font-size:11px }
.answer { color:var(--mint); border-color:#47776a }
footer { color:var(--muted); border-top:1px solid var(--line); padding:15px 0 22px; font-size:12px }
@media (max-width:760px) { .workspace { grid-template-columns:1fr } header,main,footer { width:calc(100% - 30px) } .metric,.card { padding:12px } }
</style>
</head>
<body>
<header><span class="brand mono">ENSAR AI LABS</span><nav><span class="stage">Datenlabor</span> · <a href="architecture.html">Architektur</a> · <a href="training.html">Training</a> · <a href="benchmark.html">Benchmark</a></nav></header>
<main>
  <section class="hero">
    <h1>AXIOM-1</h1>
    <p>Untersuche, wie Additionsaufgaben in Token zerlegt und für das spätere Training aufgeteilt werden.</p>
  </section>
  <section class="metrics" aria-label="Messwerte der Datenerzeugung">
    <div class="metric"><span>Aufgaben insgesamt</span><output id="rows"></output></div>
    <div class="metric"><span>Durch Prüfer bestätigt</span><output id="verified"></output></div>
    <div class="metric"><span>Datensatz-Seed</span><output id="seed"></output></div>
  </section>
  <div class="workspace">
    <section class="card">
      <h2>Datensplits</h2>
      <table>
        <thead><tr><th scope="col">Split</th><th scope="col">Operanden</th><th scope="col">Aufgaben</th></tr></thead>
        <tbody id="splits"></tbody>
      </table>
      <p class="hint">ID prüft neue Zahlenpaare aus demselben Bereich. OOD prüft Additionen mit zwei dreistelligen Zahlen.</p>
    </section>
    <section class="card">
      <h2>Tokenizer unter der Lupe</h2>
      <label for="sample">Beispiel aus Training oder Validierung</label>
      <select id="sample"></select>
      <div aria-live="polite">
        <p id="expression" class="expression"></p>
        <div id="tokens" class="tokens" aria-label="Zeichen und Token-IDs"></div>
      </div>
      <p class="hint">Unter jedem Zeichen steht seine ID. Grün markiert die Zielsequenz aus Antwort und Endtoken.</p>
    </section>
  </div>
</main>
<footer>Stand der Datenerzeugung · Datensatz-Seed 42</footer>
<script type="application/json" id="data">__PAYLOAD__</script>
<script>
const {manifest, samples, tokens} = JSON.parse(document.querySelector('#data').textContent);
const labels = {train:'Training', validation:'Validierung', test_id:'Test ID', test_ood:'Test OOD'};
const format = new Intl.NumberFormat('de-DE');
const entries = Object.entries(manifest.splits);
for (const field of ['rows', 'verified']) {
  document.getElementById(field).textContent = format.format(
    entries.reduce((sum, [,split]) => sum + split[field], 0)
  );
}
document.querySelector('#seed').textContent = manifest.seed;
for (const [name, split] of entries) {
  const row = document.querySelector('#splits').insertRow();
  for (const value of [labels[name], name === 'test_ood' ? '100–999' : '0–99', format.format(split.rows)]) {
    row.insertCell().textContent = value;
  }
}
const picker = document.querySelector('#sample');
for (const [group, examples] of Object.entries(samples)) {
  const options = document.createElement('optgroup');
  options.label = labels[group];
  for (const [index, example] of examples.entries()) {
    options.append(new Option(example.prompt, group + ':' + index));
  }
  picker.append(options);
}
function showSample() {
  const [group, index] = picker.value.split(':');
  const row = samples[group][index];
  document.querySelector('#expression').textContent = row.prompt + row.answer;
  const chips = row.ids.map((id, index) => {
    const chip = document.createElement('span');
    chip.className = index < row.prefix ? 'chip' : 'chip answer';
    const label = document.createElement('span');
    label.textContent = tokens[id];
    const number = document.createElement('small');
    number.textContent = id;
    chip.append(label, number);
    return chip;
  });
  document.querySelector('#tokens').replaceChildren(...chips);
}
picker.addEventListener('change', showSample);
showSample();
</script>
</body>
</html>
"""

(ROOT / "lab.html").write_text(page.replace("__PAYLOAD__", payload.replace("<", r"\u003c")), encoding="utf-8")
