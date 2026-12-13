# AXIOM-1 · Experiment C

**ENSAR AI LABS · Feste Stellenwertcodes für Operandenziffern**

Feste Stellenwertcodes erhöhten den ID Exact Match nach 20 Epochen von **387 auf 441 von 505 Aufgaben** und verkürzten die Lernphase in diesem Lauf. Auf der alten OOD-Diagnose mit dreistelligen Operanden blieben beide Arme bei **0 von 505** vollständig richtigen Antworten. Beim Vertauschen der Zusatzcodes änderten sich 57 ID-Einzelantworten, bei nahezu gleichem Exact Match. Das zeigt, dass das Modell auf die Zuordnung reagiert. Die Qualität der Einzelstellen und die der gesamten Summe reagieren unterschiedlich.

## Aufbau und Aufwand

Bei `139+392=` erhalten die Eingabeziffern pro Operand die Exponenten `2, 1, 0`. Beide Einer teilen damit denselben festen Code, obwohl sie an verschiedenen absoluten Sequenzpositionen stehen. Das Modell addiert aus dem Prompt abgeleitete Sinus- und Kosinuswerte zum Eingabevektor. Der ursprüngliche Positionsvektor bleibt Bestandteil beider Varianten. Die Antwortpositionen erhalten keine Stellenwertcodes. Im Trainingssplit kamen **8.080 Einer- und 7.284 Zehnerziffern** pro Epoche vor. Ein Hundertercode lässt sich analytisch berechnen, seine Verwendung kam im Training jedoch nicht vor. [McLeish et al., Transformers Can Do Arithmetic with the Right Embeddings](https://arxiv.org/abs/2405.17399)

| Größe | Kontrolle | Stellenwertcodes |
|---|---:|---:|
| Trainierbare Parameter | 103.055 | 103.055 |
| Kontextlimit | 16 Tokens | 16 Tokens |
| Längste Trainingseingabe | 10 Tokens | 10 Tokens |
| Längster OOD-Prompt / OOD-Forward mit Sollpräfix | 9 / 13 Tokens | 9 / 13 Tokens |
| Echte Eingabetokens über den Lauf | 751.040 | 751.040 |
| Überwachte Ziel-Tokens über den Lauf | 282.160 | 282.160 |
| Updates | 1.280 | 1.280 |
| Zusätzliche Skalaradditionen bei Trainings-Forwards | 0 | 51.712.000 |
| Gemessene Summe der Update-Zeiten | 32,28 s | 32,32 s |

Die Zusatzoperation lädt pro Tensorposition einen Vektor aus dem festen Buffer und addiert ihn. Die Additionszahl schließt Nullcodes für Rechenzeichen, Antworten und Padding ein. Die pro Batch gemessene Materialisierung des Stellenwerttensors summierte sich separat auf 0,18 s. Beide Arme trainierten mit vier CPU-Threads und in wechselnder Reihenfolge je Batch. Der gesamte gepaarte Lauf inklusive Evaluation dauerte 92,22 s. Die kleine Zeitdifferenz liefert aus diesem einzelnen Lauf keine verlässliche Schätzung der langfristigen Laufzeitkosten.

Identische Initialisierung, Seed 42, normale Antwortreihenfolge, gleiche Batch-Reihenfolge und Antwortziele, Batch 64, AdamW mit Lernrate 0,001, Weight Decay 0,01 und Gradient Clipping bei 1,0. Die Vergleichsregeln wurden vorab im [Protokoll](ABLATION-C-PROTOCOL.md) festgelegt.

## Learning Curves und vollständige Antworten

| Epoche | Train Loss Kontrolle | Train Loss Stellenwert | Val Loss Kontrolle | Val Loss Stellenwert | ID exakt Kontrolle | ID exakt Stellenwert |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | – | – | 2,7409 | 2,7466 | 0 / 505 | 0 / 505 |
| 5 | 0,8991 | 0,8550 | 0,8835 | 0,8764 | 34 / 505 | 58 / 505 |
| 10 | 0,7759 | 0,2463 | 0,8046 | 0,2898 | 59 / 505 | 336 / 505 |
| 15 | 0,2071 | 0,1203 | 0,2569 | 0,1443 | 315 / 505 | 420 / 505 |
| 20 · Hauptvergleich | 0,1252 | 0,0825 | 0,1808 | 0,1186 | **387 / 505** | **441 / 505** |

Bei Epoche 20 entspricht das **76,63 % gegenüber 87,33 %**, also +54 Aufgaben beziehungsweise +10,69 Prozentpunkten. Beide Arme lösten 345 Aufgaben, 96 wurden nur vom Stellenwertarm gelöst und 42 nur von der Kontrolle. In OOD und in der ID-Gegenprobe mit führenden Nullen lagen beide Arme an allen fünf vorab festgelegten Diagnosepunkten bei 0 von 505 vollständigen Summen.

## Einzelstellen und Überträge

| Richtige Ziffern in ID · Epoche 20 | Kontrolle | Stellenwertcodes |
|---|---:|---:|
| Einer | 402 / 505 | **492 / 505** |
| Zehner | **476 / 500** | 447 / 500 |
| Hunderter | 238 / 243 | **242 / 243** |
| Stellen mit eingehendem Übertrag | 457 / 478 | **465 / 478** |

Die Ziffern werden in der abgeschlossenen Antwort rechtsbündig an der Sollsumme gewertet. Fehlende Stellen und ungültige Ausgaben zählen als falsch. Die Zehnerquote sinkt trotz mehr vollständiger Treffer. Bei `44+72=` ist die Sollsumme `116`. Die Kontrolle gibt `115` aus, der Stellenwertarm `126`. In diesem Beispiel wechselt die fehlerhafte Stelle.

| Vollständig richtige ID-Aufgaben nach Überträgen | Kontrolle | Stellenwertcodes |
|---|---:|---:|
| 0 | 102 / 148 | 119 / 148 |
| 1 | 176 / 236 | 210 / 236 |
| 2 | 109 / 121 | 112 / 121 |

Die Fälle, in denen eine falsche Zahl numerisch mit einem ausgelassenen Übertrag vereinbar war, sanken auf ID von neun auf sechs. Die Zunahme exakter Antworten bei einem Übertrag ging mit gleich vielen richtigen Ziffern **an** dieser Übertragsstelle einher (231 von 236). Die Gruppenergebnisse allein identifizieren keinen internen Rechenvorgang.

## EOS, Ausgabelänge und mögliche Shortcuts

| Dreistellige OOD-Operanden · Epoche 20 | Kontrolle | Stellenwertcodes |
|---|---:|---:|
| Exakte Summen | 0 / 505 | 0 / 505 |
| Sofortiges EOS | 483 / 505 | 447 / 505 |
| Genau eine Ziffer, dann EOS | 22 / 505 | 58 / 505 |
| Vorzeitiges EOS insgesamt | 505 / 505 | 505 / 505 |
| Einerziffer richtig | 4 / 505 | 7 / 505 |
| Zehnerziffer richtig | 0 / 505 | 0 / 505 |
| Hunderterziffer richtig | 0 / 505 | 0 / 505 |
| Tausenderziffer richtig | 0 / 291 | 0 / 291 |
| Ziffer an einer Übertragsstelle richtig | 0 / 768 | 0 / 768 |

Der längste OOD-Prompt hat neun Tokens und lässt im 16er-Kontext Platz für die nötige Antwort. In beiden Armen erreicht die freie OOD-Generierung nie die absolute Position 10. Das entspricht dem bekannten EOS-Muster an den letzten im Training belegten Positionen. Dass dieselben ID-Werte nach dem Auffüllen ebenfalls durchgehend scheitern, zeigt die Abhängigkeit vom Eingabeformat. Die Auffüllprobe ändert zugleich Länge und führende Nullen. Der einzelne Versuch identifiziert den Grund des Abbruchs nicht.

**Tauschprobe.** Im eingefrorenen Stellenwertarm änderten sich bei vertauschten Codes **57 von 505 ID-Ausgaben** und **24 von 505 OOD-Ausgaben**. ID Exact Match blieb mit **441 korrekt zugeordnet gegen 442 vertauscht** praktisch gleich. Die Treffer an Übertragsstellen sanken dabei von **465 auf 450 von 478**. Auf OOD blieb Exact Match null. Die Zuordnung beeinflusst einzelne Vorhersagen. Ob das Modell die Codes als mathematische Stellenwerte oder als Hilfsmerkmal für im Training gebräuchliche Eingabemuster verwendet, bleibt offen.

## Reproduktion und Integrität

38 automatisierte Tests und der Kurzcheck mit drei Updates pro Arm bestanden. Beide finalen Checkpoints reproduzierten nach dem Laden die Validierung, alle sechs regulären Diagnosen und die Tauschprobe mit identischen Einzelantworten. Der Kontrollarm stimmt bitgenau mit dem Kontrollcheckpoint aus Experiment B überein. Alle 52 geprüften Ursprungsdateien behielten ihre SHA-256-Prüfsummen. Der reservierte Abschlusstest wurde in Experiment C nicht geöffnet.

[Interaktiver Experimentvergleich](experiment-c.html) · [Laufereignisse](runs/ablation-c-v1/events.jsonl) · [Einzelantworten](runs/ablation-c-v1/responses.json) · [Kontrollcheckpoint](runs/ablation-c-v1/normal.pt) · [Stellenwertcheckpoint](runs/ablation-c-v1/place.pt)

```powershell
..\..\work\axiom-venv\Scripts\python.exe -B -m unittest -v
..\..\work\axiom-venv\Scripts\python.exe -B -u experiment_c.py --out runs/ablation-c-reproduction
python -B serve_experiment_c.py --run runs/ablation-c-reproduction --export experiment-c-reproduction.html
```

Die Befehle starten im AXIOM-1-Projektordner. Der Live-Monitor läuft mit `python -B serve_experiment_c.py --run runs/ablation-c-reproduction` in einer zweiten Konsole auf [127.0.0.1:8770](http://127.0.0.1:8770/). Beim Laden von `place.pt` erzeugt `PlaceValueTransformer` den festen Buffer erneut und erwartet Token-IDs mit passenden Prompt-Annotations-IDs. Ein einzelner gepaarter Seed reicht für den direkten Vergleich dieses Laufs.
