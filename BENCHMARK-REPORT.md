# AXIOM-1 · Holdout-Evaluation

**ENSAR AI LABS · 11. Dezember 2026 · Meilenstein 4**

Der vorab anhand der Validierung ausgewählte Checkpoint aus **Epoche 17** löst **423 von 505 ID-Aufgaben (83,76 %)**. Bei zwei dreistelligen Operanden löst er **0 von 505 OOD-Aufgaben**. Der Benchmark umfasst 1.010 Aufgaben und beide Modellzustände. Die Checkpoints und die Modellparameter wurden vor und nach dem Lauf verglichen. Sie blieben identisch, und es wurden keine Gradienten erzeugt.

## Metriken

| Split | Modell | Exact Match | Token Accuracy | Cross-Entropy |
|---|---|---:|---:|---:|
| ID · Operanden 0–99 | Untrainiert | 0 / 505 · 0,00 % | 79 / 1.753 · 4,51 % | 2,7480 |
| ID · Operanden 0–99 | Trainiert | **423 / 505 · 83,76 %** | 1.665 / 1.753 · 94,98 % | 0,1505 |
| OOD · Operanden 100–999 | Untrainiert | 0 / 505 · 0,00 % | 139 / 2.311 · 6,01 % | 2,7184 |
| OOD · Operanden 100–999 | Trainiert | **0 / 505 · 0,00 %** | 500 / 2.311 · 21,64 % | 7,4709 |

Exact Match erfordert eine vollständige, eigenständig generierte Summe mit EOS. Token Accuracy erfasst, ob der häufigste nächste Token stimmt, wenn vorherige korrekte Antworttokens vorgegeben werden. Kreuzentropie bewertet außerdem, wie viel Wahrscheinlichkeit das Modell dem korrekten Token gibt. Daher können mehr Top-1-Treffer mit schlechterem Loss zusammenfallen. Der OOD-Loss von 7,4709 zeigt, wie wenig Wahrscheinlichkeit der Checkpoint vielen korrekten Zielen zuweist.

## Teilgruppen und Fehler

| Gruppe | Trainiert · ID | Trainiert · OOD |
|---|---:|---:|
| Ziffern pro Operand · 1+1 | 6 / 6 · 100,00 % | – |
| Ziffern pro Operand · 1+2 | 56 / 102 · 54,90 % | – |
| Ziffern pro Operand · 2+2 | 361 / 397 · 90,93 % | – |
| Ziffern pro Operand · 3+3 | – | 0 / 505 · 0,00 % |
| Ziffern der Sollantwort · 1 | 5 / 5 · 100,00 % | – |
| Ziffern der Sollantwort · 2 | 201 / 257 · 78,21 % | – |
| Ziffern der Sollantwort · 3 | 217 / 243 · 89,30 % | 0 / 214 · 0,00 % |
| Ziffern der Sollantwort · 4 | – | 0 / 291 · 0,00 % |
| Überträge · 0 | 113 / 148 · 76,35 % | 0 / 64 · 0,00 % |
| Überträge · 1 | 199 / 236 · 84,32 % | 0 / 189 · 0,00 % |
| Überträge · 2 | 111 / 121 · 91,74 % | 0 / 177 · 0,00 % |
| Überträge · 3 | – | 0 / 75 · 0,00 % |

Die untrainierte Referenz erzielte in allen Teilgruppen 0 exakte Antworten. Die Anzahl der Überträge ist eine rechnerische Schwierigkeitseigenschaft. In diesen Stichproben ändern sich mit ihr auch Operanden- und Antwortverteilungen. Insbesondere sind 6/6 in der Gruppe 1+1 nur sechs Beobachtungen.

- **ID:** 82 Fehler. 46 Summen wichen um ±1 ab, 21 um ±10, acht um andere Beträge und sieben hatten eine falsche Stellenzahl. `15+60=` wurde als `75<eos>` korrekt abgeschlossen. Bei `40+93=` generierte das Modell `132<eos>` statt `133`.
- **OOD:** Bei 459 Aufgaben kam sofort EOS. Die übrigen 46 Antworten bestanden aus einer Ziffer gefolgt von EOS. Nur bei einer der 505 Aufgaben stimmte die erste frei generierte Ziffer. Bei `139+392=` erwartet der Prüfer `531`, der Checkpoint erzeugte sofort EOS. Die untrainierte Referenz produzierte dort `69210` ohne EOS und erreichte bei allen 505 OOD-Aufgaben das Generierungslimit ohne Endtoken.

## Kontext und Positions-Embeddings

Der Grenztest hat **16 Eingabetokens** als Form `[1, 16, 15]` verarbeitet und eine Eingabe mit **17 Tokens** abgelehnt. Der längste OOD-Prompt umfasst **9 Tokens** mit BOS. Die längste Eingabe bei korrekten Antwortpräfixen sowie der maximal mögliche Greedy-Forward in dieser Messung umfassen jeweils **13 Tokens**. Keine der 1.010 Aufgaben wurde durch das Kontextlimit gekürzt.

Echte Trainingstokens erreichten die nullbasierten Positionen **0–9**. Die Positionen **10–15** hatten 0 echte Eingaben, 0 Loss-Ziele und exakt null in beiden gespeicherten AdamW-Momenten. Ihre Gewichte lagen jeweils ungefähr 0,0016–0,0019 in L2 von der Initialisierung entfernt. Nach analytischer Reproduktion der 1.088 Weight-Decay-Schritte betrug der gemessene Rest für jede dieser Zeilen exakt **0,0**. Die beobachtete Änderung dort wird vollständig durch Weight Decay erklärt.

Bei OOD muss das Modell die erste Antwortziffer bereits an der **trainierten Position 8** vorhersagen. Dort war EOS in 1.341 von 3.317 Trainingszielen korrekt. An Position 9 war EOS sogar bei allen 1.976 Trainingszielen korrekt. In OOD sind an diesen Positionen die erste und zweite Ziffer gefragt. Freie OOD-Ausgaben scheitern häufig schon dort, bevor Position 10 überhaupt erreicht wird. Die unbeobachteten Positionen sind deshalb ein zusätzlicher Befund. Diese Messung isoliert die Wirkung der Positionskodierung nicht von Promptlänge, Rollen der Tokens oder der veränderten Zahlenverteilung. Frühere Forschung untersucht genau den Einfluss von Positionsrepräsentationen auf die Längengeneralisierung arithmetischer Transformer. [Jelassi et al., Length Generalization in Arithmetic Transformers](https://arxiv.org/abs/2306.15400)

## Inferenzgeschwindigkeit

CPU mit einem PyTorch-Thread, Batch 1, zehn Warm-ups pro Modell auf Validierungsprompts, Greedy ohne KV-Cache. Der Timer umfasst den PyTorch-Greedy-Loop und die Ausgabe-IDs. EOS zählt als ausgegebenes Token. Die tatsächliche Laufzeit hängt von Rechnerlast und Ausgabelänge ab.

| Split | Modell | Median | p95 | Token/s | Token je Anfrage |
|---|---|---:|---:|---:|---:|
| ID | Untrainiert | 4,51 ms | 5,63 ms | 1.049,0 | 4,45 |
| ID | Trainiert | 3,50 ms | 4,63 ms | 1.047,3 | 3,48 |
| OOD | Untrainiert | 4,69 ms | 5,85 ms | 1.027,4 | 5,00 |
| OOD | Trainiert | 0,96 ms | 1,89 ms | 1.016,1 | 1,09 |

Die kurze OOD-Latenz des Checkpoints erklärt sich durch den frühen Abbruch. Pro ausgegebenem Token liegt sein Durchsatz in derselben Größenordnung.

## Reproduktion

Vorab festgelegt waren [Checkpoint, Decoding und Metriken](BENCHMARK-PROTOCOL.md). Die Holdouts enthalten jeweils 505 disjunkte Aufgaben. OOD umfasst zwei verschiedene dreistellige Operanden. Diese Stichproben messen Verhalten für die gegebenen synthetischen Formate und einen Modell-Seed. Eine kausale Folgeuntersuchung könnte Operandenzahl und absolute Tokenposition getrennt variieren und einen neuen Holdout für eine spätere Modellvariante reservieren.

Der [Benchmark-Explorer](benchmark.html) enthält alle richtigen und falschen Ausgaben beider Modellzustände, filterbar nach Split, Fehlerstatus und Prompt. Die [Rohdaten](runs/holdout-v1/results.json) enthalten Einzelantworten, Tokenzählungen, Positionsmessungen und SHA-256-Hashes der eingefrorenen Artefakte. Alle 24 automatisierten Tests bestanden. Bei einer zweiten Auswertung waren alle Vorhersagen, Qualitätsmetriken, Positionsmessungen und Hashes exakt identisch. Die verstrichene Zeit lag bei 13,11 Sekunden im ersten und 12,38 Sekunden im zweiten Lauf.

```powershell
..\..\work\axiom-venv\Scripts\python.exe -B -m unittest -v
..\..\work\axiom-venv\Scripts\python.exe -B -u evaluate.py --out runs/holdout-reproduction
python -B serve_benchmark.py --run runs/holdout-reproduction --export benchmark.html
```

Diese Befehle starten im Projektverzeichnis. Für den Fortschrittsmonitor läuft `python -B serve_benchmark.py --run runs/holdout-reproduction` in einer zweiten Konsole. Der Monitor ist lokal unter [127.0.0.1:8767](http://127.0.0.1:8767/) erreichbar.
