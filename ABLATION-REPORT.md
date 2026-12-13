# AXIOM-1 · Experiment A

**ENSAR AI LABS · 11. Dezember 2026 · Absolute Positionen gegen RoPE**

RoPE änderte das Verhalten auf dreistelligen Additionen. Sofortige EOS-Ausgaben gingen von **483 auf 7 von 505** zurück. Beide Varianten lösten dennoch **0 von 505** dieser Aufgaben vollständig. Auf dem ID-Diagnosesplit lag RoPE nach gleicher Updatezahl **16,24 Prozentpunkte** hinter der absoluten Positionsvariante. Das ist ein gepaarter Versuch mit Seed 42.

## Aufbau und Rechenbudget

Beide Varianten starteten neu und kopierten alle gemeinsam vorhandenen Tensoren zu Beginn bitgenau. Batch-Reihenfolge, Architekturbreite, Kontext, Vokabular, Daten und Zielmaskierung waren gleich. Mit Batch 64, AdamW, Lernrate 0,001, Weight Decay 0,01 und Gradient Clipping bei 1,0 erhielt jeder Arm 20 Epochen, 1.280 Updates, 751.040 echte Eingabetokens und 282.160 überwachte Zieltokens. Die alte Baseline aus Epoche 17 ist als historischer Referenzwert ausgewiesen. Der direkte Kontrast vergleicht dieselbe Epoche 20.

RoPE spart die gelernte Positionstabelle mit 1.024 Werten ein, rund 0,99 % der Parameter. Stattdessen rotieren Query und Key mit positionsabhängigen Winkeln. Der relative Winkel wirkt im Skalarprodukt, ohne für jede Position einen eigenen gelernten Vektor zu benötigen. Diese Rotation verändert die Rechenarbeit pro Update. Die gestoppten Optimierungsschritte summierten sich auf 25,77 s für absolute Positionen und 30,55 s für RoPE, gemessen in einem interleavten CPU-Lauf. Die Gesamtzeit inklusive Diagnosen und Validierung betrug 92,25 s. [RoFormer](https://arxiv.org/abs/2104.09864)

## Ergebnisse

| Variante | Parameter | Epoche | ID · exakt | OOD · exakt | ID auf drei Stellen gefüllt · exakt | Validation Loss |
|---|---:|---:|---:|---:|---:|---:|
| Historische Baseline | 103.055 | 17 | 423 / 505 · 83,76 % | 0 / 505 | – | 0,1357 |
| Absolut · Kontrolllauf | 103.055 | 20 | **387 / 505 · 76,63 %** | **0 / 505** | 0 / 505 | 0,1808 |
| RoPE | 102.031 | 20 | **305 / 505 · 60,40 %** | **0 / 505** | 4 / 505 | 0,3020 |

Der trainierte absolute Kontrollarm reproduzierte den ursprünglichen Checkpoint aus Epoche 20 **bitgenau**. Auf ID lösten beide Arme 225 Aufgaben, nur der absolute Arm 162, nur RoPE 80, und 38 blieben in beiden Armen ungelöst. Im früheren Diagnosepunkt Epoche 10 lag RoPE auf ID mit 180 zu 59 Treffern vorn. Über alle fünf vorab festgelegten Diagnosepunkte blieb die OOD-Genauigkeit bei beiden Armen null.

### Dreistellige Antworten und EOS

| OOD-Diagnose · Epoche 20 | Absolut | RoPE |
|---|---:|---:|
| Sofortiges EOS | 483 / 505 | 7 / 505 |
| Zahlenantwort mit zu wenigen Stellen und EOS | 22 / 505 | 345 / 505 |
| Erste generierte Ziffer richtig | 0 / 505 | 296 / 505 |
| Greedy-Forward erreicht Position 10 | 0 / 505 | 483 / 505 |
| Vollständig richtig | 0 / 505 | 0 / 505 |

RoPE erzeugte 324 dreistellige, 159 zweistellige und 15 einstellige Antworten. Die übrigen sieben Antworten waren leer. **Alle 291 vierstelligen Sollsummen verfehlten damit bereits die erforderliche Ausgabelänge.** Bei 465 von 505 Aufgaben begann RoPE mit `1`. Die triviale Regel „erste Ziffer immer `1`“ hätte auf diesem Split 291 richtige Anfangsziffern erzielt. Die tatsächlich gemessenen 296 richtigen Anfangsziffern sind daher für sich genommen schwache Evidenz für korrektes Rechnen.

Die Gegenprobe hält die Summandenwerte und die Sollantwort fest. Aus `15+60=` wird beispielsweise `015+060=`. Der absolute Arm erzeugte bei allen 505 aufgefüllten ID-Prompts sofort EOS. RoPE erreichte vier korrekte Antworten und erzeugte 20-mal sofort EOS. Der Einbruch lässt sich also schon mit einer Formatänderung bei denselben Zahlen beobachten. Die Probe ändert die Promptlänge und führt führende Nullen ein. Sie isoliert ihren jeweiligen Einfluss nicht.

### Überträge

| Exakte ID-Antworten · Epoche 20 | Absolut | RoPE |
|---|---:|---:|
| Kein Übertrag | 102 / 148 · 68,92 % | 116 / 148 · 78,38 % |
| Ein Übertrag | 176 / 236 · 74,58 % | 144 / 236 · 61,02 % |
| Zwei Überträge | 109 / 121 · 90,08 % | 45 / 121 · 37,19 % |

Auf ID waren in beiden Armen je neun Fehler numerisch mit einem ausgelassenen Übertrag vereinbar. Auf OOD gelang in keiner Übertragsgruppe eine vollständige Lösung. Das gilt auch für die 64 Aufgaben ohne Übertrag. Die Übertragsgruppen variieren zugleich in Zahlen- und Antwortverteilung. Aus dem Muster folgt weder eine isolierte Ursache für den OOD-Ausfall noch der Nachweis eines erlernten spaltenweisen Algorithmus.

## Integrität, Reproduktion und reservierter Holdout

**29 Unit-Tests** und ein Kurzcheck mit drei Updates pro Arm bestanden. Beide finalen Checkpoints wurden geladen und reproduzierten alle sechs abschließenden Diagnosen einschließlich der Einzelantworten. 25 Ursprungsdateien, darunter die früheren Checkpoints, Rohdaten und Dashboards, wurden vor und nach Experiment A mit SHA-256 abgeglichen.

Der [reservierte Holdout](heldout/final-v1/manifest.json) enthält je 505 neue Aufgaben in den Gruppen drei plus drei Stellen und zwei plus drei Stellen. Die kanonischen Paare sind disjunkt zu allen bisherigen Paaren und zum jeweils anderen neuen Split. Experiment A liest die beiden neuen Aufgabenbestände nicht. Für die spätere Abschlussevaluation bleiben sie reserviert.

Der [interaktive Experimentvergleich](experiment-a.html) enthält die Loss-Kurven, den Verlauf von ID und OOD, einen OOD-Umschalter für EOS und erste Ziffer, Übertragsgruppen und die filterbaren Ausgaben. Die [Rohmessungen](runs/ablation-a-v1/events.jsonl) und [Einzelantworten](runs/ablation-a-v1/responses.json) dokumentieren den Lauf. Experimente B–D zu umgekehrten Antworten, Stellenwerten und längerer Laufzeit stehen im [vorab festgelegten Protokoll](ABLATION-PROTOCOL.md).

```powershell
..\..\work\axiom-venv\Scripts\python.exe -B -m unittest -v
..\..\work\axiom-venv\Scripts\python.exe -B -u experiment_a.py --out runs/ablation-a-reproduction
python -B serve_ablation.py --run runs/ablation-a-reproduction --export experiment-a-reproduction.html
```

Die Befehle starten im AXIOM-1-Projektordner. Der Live-Monitor läuft mit `python -B serve_ablation.py --run runs/ablation-a-reproduction` in einer zweiten Konsole auf [127.0.0.1:8768](http://127.0.0.1:8768/).
