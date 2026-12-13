# AXIOM-1 · Erster Trainingslauf

**ENSAR AI LABS · 11. Dezember 2026 · Meilenstein 3**

AXIOM-1 löste im besten Validierungsdurchlauf **439 von 505 Additionen vollständig korrekt (86,93 %)**. Nach der letzten Epoche waren es **390 von 505 (77,23 %)**. Der Lauf umfasste 1.280 AdamW-Updates in 98,48 Sekunden auf der CPU. Beide Checkpoints wurden geladen und lieferten erneut ihre aufgezeichneten Validierungsergebnisse.

## Versuchsaufbau

| Einstellung | Wert |
|---|---:|
| Parameter | 103.055 |
| Trainingsaufgaben / Validierungsaufgaben | 4.040 / 505 |
| Batchgröße / Epochen | 64 / 20 |
| Lernrate / Weight Decay | 0,001 / 0,01 |
| Globale Clipping-Schwelle (L2) | 1,0 |
| Seed für Initialisierung und Shuffle | 42 |
| Validierungsgenerierung | Greedy, bis zu fünf neue Tokens |
| Umgebung | Python 3.11.9, PyTorch 2.14.1+cpu, vier CPU-Threads |

Alle vier Dateien wurden vor dem Lauf anhand ihrer Hashes, Aufgabeninhalte und Operandenpaare geprüft. Es gab 0 Überschneidungen. Der Trainer hat 14.108 überwachte Ziel-Tokens pro Trainingsepoche und 1.759 Ziel-Tokens pro Validierung überprüft. Die Trainingsverluste werden über Antwort und EOS tokengewichtet. Der Validierungs-Loss nutzt korrekte vorherige Antworttokens. Beim Exact Match startet das Modell nur mit der Aufgabe, generiert seine eigenen Folgetokens und muss eine gültige Summe samt EOS ausgeben.

Die beiden Testsplits wurden ausschließlich für den Datenaudit gelesen. Es gab darauf weder Modell-Forward-Passes noch Metriken. Für die Checkpoint-Auswahl zählte die Zahl exakter Validierungsantworten und bei Gleichstand der niedrigere Validierungs-Loss. Die 86,93 % sind ein Wert dieser Auswahl auf der Validierung.

## Messwerte

| Epoche | Train Loss | Validation Loss | Exact Match |
|---:|---:|---:|---:|
| 0 · Initialisierung | – | 2,7409 | 0 / 505 · 0,00 % |
| 1 | 1,7710 | 1,3710 | 16 / 505 · 3,17 % |
| 5 | 0,8991 | 0,8835 | 41 / 505 · 8,12 % |
| 10 | 0,7759 | 0,8046 | 62 / 505 · 12,28 % |
| 15 | 0,2071 | 0,2569 | 316 / 505 · 62,57 % |
| 17 · bester Exact Match | 0,1619 | 0,1357 | 439 / 505 · 86,93 % |
| 19 · niedrigster Validation Loss | 0,1351 | 0,1275 | 424 / 505 · 83,96 % |
| 20 | 0,1252 | 0,1808 | 390 / 505 · 77,23 % |

- Die Baseline „häufigste Trainingsantwort“ gibt immer `96` aus. Sie trifft **1 von 505** Validierungsaufgaben. Das zufällig initialisierte Modell traf **0 von 505**. Für `53+71=` erzeugte es zunächst `6+492` ohne EOS, nach Epoche 20 `124<eos>`.
- Der L2-Abstand der Gewichte zur Initialisierung betrug nach Epoche 20 **10,3227** beziehungsweise **54,36 %** der anfänglichen Parameternorm. In **1.267 von 1.280 Schritten** lag die Gradientennorm vor Clipping über 1,0. Der Median betrug 5,6074, das Maximum 32,7573.
- Der Trainer beanspruchte bei den erfassten Messintervallen im Median **32,65 %** der gesamten CPU-Kapazität. Sein maximales Working Set lag bei **294,36 MiB**. Die mediane Gesamtsystem-CPU-Auslastung betrug **55,78 %** und enthält andere Prozesse. Der Lauf nutzte die CPU.

## Fehler und Interpretation

In Epoche 20 endeten alle 505 Antworten mit EOS und hatten ein gültiges Zahlenformat. Die verbleibenden **115 Fehler waren falsche Summen**. Das Modell gab beispielsweise für `25+63=` die `87` statt `88` und für `48+67=` die `105` statt `115` aus.

| Überträge in der exakten spaltenweisen Addition | Richtig | Gesamt | Genauigkeit |
|---:|---:|---:|---:|
| 0 | 101 | 143 | 70,63 % |
| 1 | 179 | 233 | 76,82 % |
| 2 | 110 | 129 | 85,27 % |

In dieser Validierungsstichprobe war die Genauigkeit bei zwei Überträgen höher als bei null. Diese Gruppen unterscheiden sich auch in Antwortlänge und Operandenverteilung. Aus den Zahlen lässt sich deshalb noch keine kausale Aussage über den Einfluss eines Übertrags ableiten.

Der niedrigste Validierungs-Loss trat in Epoche 19 auf, der höchste Exact Match in Epoche 17. Die Metriken messen verschiedene Eigenschaften: Der Loss bewertet einzelne Ziel-Tokens anhand korrekter Präfixe. Beim Exact Match kann eine einzige falsche Ziffer die ganze Antwort ungültig machen. Der Lauf zeigt, dass das Modell viele bisher ungesehene Paare aus demselben Zahlenbereich löst. Die Reichweite auf längere Operanden bleibt offen.

## Überprüfung und mögliche Verbesserungen

- **19 automatisierte Tests** bestanden. Der Kurzcheck führte drei Updates aus und senkte den Validierungs-Loss von 2,7409 auf 2,3059. Seine drei Batch-Losses, Gradientennormen und Gewichtsabstände stimmten mit den ersten drei Schritten des regulären Laufs überein. Beide regulären Checkpoints reproduzierten nach dem Laden die komplette jeweilige Validierungsauswertung.
- PyTorch meldete beim Import fehlende optionale NumPy-Integration. Die verwendeten Tensoroperationen, das Training und die Checkpoint-Prüfung liefen vollständig mit PyTorch und der Standardbibliothek.
- Der nächste kontrollierte Vergleich kann die Clipping-Schwelle variieren, da sie in 99 % der Schritte wirksam wurde. Mehrere gemeinsame Seeds würden zeigen, ob die Genauigkeitsschwankungen auch bei anderer Initialisierung auftreten. Für einen Befund zu Überträgen könnten wir das Aufgabenformat und die Anzahl der Stellen konstant halten und Übertragsfälle gezielt variieren.

## Dateien

- [Interaktive Aufzeichnung](training.html) mit den Kurven und Modellantworten je Epoche
- [Rohmessungen](runs/seed42/events.jsonl) mit Laufkonfiguration, Quell- und Daten-Hashes
- [Bester Checkpoint](runs/seed42/best.pt) und [letzter Checkpoint](runs/seed42/last.pt)
- [Reproduktion und Erklärung eines Updates](README.md#meilenstein-3--training-und-optimierung)
