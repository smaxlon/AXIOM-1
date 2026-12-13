# AXIOM-1 · Untersuchungsplan für Meilenstein 5

## Experiment A · Absolute Positionen gegen RoPE

Fragestellung: Verbessert RoPE bei ansonsten gleichen Bedingungen den Transfer auf dreistellige Additionen und verringert es vorzeitiges EOS?

Beide Modellvarianten starten neu mit Seed 42. Die absoluten Positionen verwenden die ursprüngliche Architektur. Für RoPE entfällt die gelernte Positionstabelle; jeder Attention-Kopf rotiert stattdessen Query und Key in zweidimensionalen Paaren mit Basis 10.000. Die gemeinsamen Gewichtstensoren werden am Start bitgenau kopiert. Die RoPE-Variante besitzt dadurch 1.024 trainierbare Parameter weniger. Die Anzahl der Blöcke, Köpfe, Merkmalsdimensionen, der Kontext und der Tokenizer bleiben gleich. [Su et al., RoFormer](https://arxiv.org/abs/2104.09864)

Beide Arme sehen dieselben Batches der ursprünglichen 4.040 Aufgaben in derselben Reihenfolge. Batchgröße 64, AdamW mit Lernrate 0,001, Weight Decay 0,01, globale Clipping-Schwelle 1,0 und 20 Epochen mit vier CPU-Threads. Der primäre Vergleich ist **Epoche 20 gegen Epoche 20**. Die alte Baseline aus Epoche 17 ist eine historische Referenz. Wir erfassen den Validierungs-Loss je Epoche. Die alten Testaufgaben dienen bei Epoche 0, 5, 10, 15 und 20 als feste Diagnosepunkte. Sie steuern keine Updates oder Auswahl.

- Exact Match verlangt Greedy-Generierung, mathematisch korrekte kanonische Ausgabe und EOS innerhalb von fünf neuen Tokens. Train und Validation Loss sind über Antwort- und EOS-Tokens gewichtet. Die gleichen unabhängigen Prüferfunktionen wie in Meilenstein 4 prüfen alle Ausgaben.
- Die Fehleranalyse zählt sofortiges EOS, numerische Antworten mit zu wenigen Stellen und korrekte erste Ziffern. Exact Match und sofortiges EOS werden außerdem nach Anzahl der nötigen Überträge ausgewiesen. Wenn der Abstand zwischen wahrer und generierter Summe genau dem Stellenwert eines tatsächlich nötigen Übertrags entspricht, markieren wir das Muster als mit einem einzelnen ausgelassenen Übertrag vereinbar. Die numerische Übereinstimmung identifiziert keinen Rechenmechanismus.
- Eine zusätzliche Gegenprobe füllt bei denselben ID-Aufgaben beide Operanden im Prompt mit führenden Nullen auf drei Stellen auf. Die erwartete Summe und die Überträge bleiben gleich. Der Prompt wird länger und enthält führende Nullen. Die Probe erfasst beide Formateffekte gemeinsam.
- Die beiden Arme erhalten gleich viele Updates und Eingabe- und Ziel-Tokens. Wir protokollieren trainierbare Parameter und kumulierte Zeiten der Optimierungsschritte je Arm. Rotary-Operationen und die fehlende Positionstabelle verändern die Rechenarbeit pro Schritt. Dieser erste gepaarte Seed ist ein explorativer Vergleich.

## B, C und D · Festgehaltene Folgekontraste

| Experiment | Ein veränderter Faktor | Kontrolle und unvermeidbare Abweichung |
|---|---|---|
| B · Antwortreihenfolge | Antwortziffern von rechts nach links generieren, EOS danach. Vor der Prüfung die Ziffern in kanonische Reihenfolge zurückdrehen. | Gleiche Operanden, Parameterzahl, Tokenzahl und Updates. Die Reihenfolge folgt der Richtung der spaltenweisen Addition. Ausgaben mit fehlendem EOS bleiben Fehler. [Lee et al., Teaching Arithmetic to Small Transformers](https://arxiv.org/abs/2307.03381) |
| C · Stellenwertdarstellung | Jede Eingabeziffer zusätzlich mit der aus dem Prompt bekannten Stellenwertstufe kodieren. | Gleiche Sequenzlänge und Antwortreihenfolge. Ein fester Stellenwertcode hält die Parameterzahl konstant. Zielantwortlänge und Sollantwort bleiben beim Prompt-Embedding unbekannt. |
| D · Laufzeit | Den absoluten 20-Epochen-Arm mit demselben Optimizer- und Shuffle-Zustand bis Epoche 40 fortsetzen. | Architektur, Tokenizer, Lernrate und Daten bleiben gleich. Rechenbudget und Anzahl gesehener Beispiele steigen absichtlich. |

B–D werden in diesem Meilenstein festgelegt. Nur A wird jetzt ausgeführt. Eine spätere Bestätigung desselben Effekts braucht zusätzliche gepaarte Seeds. Frühere Studien demonstrieren, dass Positionsrepräsentation und Aufgabenformat für die Längengeneralisierung relevant sein können. [Jelassi et al., Length Generalization in Arithmetic Transformers](https://arxiv.org/abs/2306.15400)

## Reservierte Abschlussevaluation

Wir reservieren mit Seed 5017 zwei neue Mengen zu je 505 Paaren. Eine enthält zwei verschiedene dreistellige Operanden aus demselben Wertebereich wie der bisherige OOD-Split. Die zweite enthält einen zwei- und einen dreistelligen Operanden. Kein kanonisches Paar darf in einer früheren Datei oder im anderen neuen Split vorkommen. Für 0–99 sind bei der bestehenden Datensatzaufteilung bereits alle ungeordneten Paare vergeben. Der neue Holdout ist deshalb eine Prüfung auf Transfer. Seine JSONL-Dateien werden getrennt gespeichert. Experiment A liest weder ihre Prompts noch ihre Antworten.
