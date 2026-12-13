# AXIOM-1 · Experiment B

**ENSAR AI LABS · Umgekehrte Antwortziffern**

„Einer zuerst“ erhöhte den **ID Exact Match von 76,63 % auf 84,95 %** nach gleich vielen Updates. Der Gewinn konzentrierte sich auf Aufgaben mit null oder einem Übertrag. Bei zwei Überträgen schnitt die umgekehrte Reihenfolge schlechter ab. Auf den dreistelligen OOD-Aufgaben blieben beide Arme bei **0 von 505** vollständig korrekten Summen.

## Ein gepaarter Versuch

Beide Arme verwenden den ursprünglichen Decoder mit absoluten Positionen und je 103.055 Parametern. Sie starten mit identischen Gewichten aus Seed 42 und sehen dieselben Batches der ursprünglichen 4.040 Aufgaben. Pro Arm gab es 20 Epochen, 1.280 AdamW-Updates, 751.040 echte Eingabetokens und 282.160 überwachte Zieltokens. Die Batchgröße war 64, die Lernrate 0,001, Weight Decay 0,01 und Gradient Clipping 1,0. Die Update-Zeit auf der CPU lag bei 32,09 bzw. 32,51 Sekunden. Der gesamte gepaarte Lauf dauerte 91,01 Sekunden.

Die Kontrolle lernt aus `95+25=` die Ziele `1 2 0 <eos>`. Im zweiten Arm ist die Zielfolge `0 2 1 <eos>`. Damit kann der Decoder bei der Zehnerziffer auf seine Einerziffer zugreifen. Ein spaltenweiser Rechner arbeitet ebenfalls von rechts nach links. Das Modell erhält dabei weder explizite Übertragslabels noch zusätzliche Zwischenschritte. Für Exact Match werden die selbst erzeugten IDs vor EOS zurückgedreht und erst dann mathematisch geprüft. Eine fehlende oder vorzeitige Terminierung lässt sich durch die Umkehr nicht korrigieren. [Lee et al., Teaching Arithmetic to Small Transformers](https://arxiv.org/abs/2307.03381)

## Loss und vollständige Antworten

| Epoche | Train Loss vorwärts | Train Loss Einer zuerst | Val Loss vorwärts | Val Loss Einer zuerst | ID exakt vorwärts | ID exakt Einer zuerst |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | – | – | 2,7409 | 2,7124 | 0 / 505 | 0 / 505 |
| 5 | 0,8991 | 0,6070 | 0,8835 | 0,5431 | 34 / 505 | 219 / 505 |
| 10 | 0,7759 | 0,1196 | 0,8046 | 0,0814 | 59 / 505 | 486 / 505 |
| 15 | 0,2071 | 0,0457 | 0,2569 | 0,0856 | 315 / 505 | 446 / 505 |
| 20 · Hauptvergleich | 0,1252 | 0,0310 | 0,1808 | 0,1418 | **387 / 505** | **429 / 505** |

Der Unterschied am vorab festgelegten Ende beträgt **+42 Aufgaben bzw. +8,32 Prozentpunkte**. Bei 329 Aufgaben waren beide Arme korrekt, bei 100 nur „Einer zuerst“, bei 58 nur die Kontrolle und bei 18 keiner. Der umgekehrte Arm war auf ID schon in Epoche 10 stärker als in Epoche 20. Die Messpunkte zeigen schnelleres Lernen und Schwankungen. Der Endvergleich bleibt bei Epoche 20. Auf OOD und in der aufgefüllten ID-Gegenprobe erzielte keiner der Arme bei einem der fünf Diagnosepunkte einen Exact Match.

## Überträge

| Nötige Überträge | Exakt vorwärts | Exakt Einer zuerst | Korrekte Übertragsstellen vorwärts | Korrekte Übertragsstellen Einer zuerst |
|---:|---:|---:|---:|---:|
| 0 | 102 / 148 | **143 / 148** | – | – |
| 1 | 176 / 236 | **203 / 236** | 231 / 236 | 233 / 236 |
| 2 | **109 / 121** | 83 / 121 | **226 / 242** | 202 / 242 |
| Gesamt | 387 / 505 | **429 / 505** | **457 / 478** | 435 / 478 |

Die Einerstelle war auf ID bei 402 bzw. 488 Aufgaben korrekt. An Stellen **ohne eingehenden Übertrag** stiegen die Treffer von 659 auf 727 von 770. Die Zahl der exakten Summen stieg also, obwohl die Zahl der richtigen Ziffern an Übertragsstellen insgesamt fiel. Fehlende Stellen und syntaktisch ungültige Ausgaben zählen als falsch. Die Gruppen unterscheiden sich auch nach Operanden und Antwortlängen. Aus den Treffern lässt sich keine interne Übertragsrechnung ablesen.

## OOD, EOS und Ausgabelänge

| Dreistellige Operanden · Epoche 20 | Vorwärts | Einer zuerst |
|---|---:|---:|
| Vollständig korrekt | 0 / 505 | 0 / 505 |
| Sofortiges EOS | 483 / 505 | **3 / 505** |
| Genau eine Ziffer, dann EOS | 22 / 505 | 502 / 505 |
| EOS vor der notwendigen Ausgabelänge | 505 / 505 | 505 / 505 |
| Einerstelle richtig | 4 / 505 | 43 / 505 |
| Ziffer an einer Übertragsstelle richtig | 0 / 768 | 0 / 768 |

Alle OOD-Sollantworten brauchen drei oder vier Ziffern. Für `139+392=531` gibt „Einer zuerst“ beispielsweise `1<eos>` aus. Die Einerstelle stimmt, doch die Zehner- und Hunderterstelle werden nie erzeugt. Das frühe EOS verschiebt sich also meist um einen Schritt. Im Trainingsdatensatz waren an der nächsten absoluten Position, Index 9, alle beobachteten Ziel-Tokens EOS. Die Zielumkehr ändert deren Position nicht. Dieses Muster ist mit einer gelernten Positionsabkürzung vereinbar. Der gepaarte Versuch isoliert diese Erklärung nicht.

Die Gegenprobe mit denselben ID-Werten und drei Ziffern pro Operand ergibt ebenfalls 0 von 505 exakten Antworten in beiden Armen. Sofortiges EOS fällt dabei von 505 auf 189 Fälle, die restlichen umgekehrten Ausgaben enden nach einer Ziffer. Die Gegenprobe ändert Länge und führende Nullen gemeinsam.

## Reproduktion und Integrität

33 Tests sowie der Kurzcheck mit drei Updates pro Arm bestanden. Beide finalen Checkpoints reproduzierten nach dem Laden den Validierungswert und sämtliche diagnostischen Einzelantworten. Der Kontrollarm stimmt bitgenau mit dem absoluten Kontrollarm aus Experiment A überein. Alle 40 geschützten Ursprungsdateien stimmen in SHA-256 mit dem Stand vor dem Lauf überein. Experiment B öffnet ausschließlich die bisherigen Datensplits. Der reservierte Holdout bleibt für die Abschlussevaluation versiegelt.

[Interaktiver Experimentvergleich](experiment-b.html) · [Vorabprotokoll](ABLATION-B-PROTOCOL.md) · [Laufereignisse](runs/ablation-b-v1/events.jsonl) · [Einzelantworten](runs/ablation-b-v1/responses.json) · [Checkpoint vorwärts](runs/ablation-b-v1/normal.pt) · [Checkpoint Einer zuerst](runs/ablation-b-v1/reversed.pt)

```powershell
..\..\work\axiom-venv\Scripts\python.exe -B -m unittest -v
..\..\work\axiom-venv\Scripts\python.exe -B -u experiment_b.py --out runs/ablation-b-reproduction
python -B serve_experiment_b.py --run runs/ablation-b-reproduction --export experiment-b-reproduction.html
```

Der Live-Monitor läuft mit `python -B serve_experiment_b.py --run runs/ablation-b-reproduction` in einer zweiten Konsole auf [127.0.0.1:8769](http://127.0.0.1:8769/). Die Checkpoint-Dateien verwenden dieselbe Architektur. Beim Laden von `reversed.pt` gehört die Normalisierung aus `answer_order.py` zur Auswertung. Für eine Bestätigung über verschiedene Initialisierungen ist eine Wiederholung mit zusätzlichen gepaarten Seeds erforderlich.
