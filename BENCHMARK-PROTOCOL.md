# AXIOM-1 · Protokoll vor der Holdout-Auswertung

## Eingefrorene Vergleichsmodelle

Primäres Modell ist `runs/seed42/best.pt` aus Epoche 17, festgelegt anhand der bereits abgeschlossenen Validierung. Die Referenz rekonstruiert die ursprüngliche Zufallsinitialisierung desselben Modells aus dem gespeicherten Seed 42. Architektur, Tokenizer, Datensatz und Decoding bleiben unverändert. `last.pt` dient als zusätzlicher Integritätsanker und wird für diese Auswertung nicht bewertet. Die Auswertung läuft in `eval()` und `torch.inference_mode()`. Es gibt keinen Optimizer-Schritt.

## Messungen

- **Exact Match** ist die primäre Metrik. Start mit Prompt, Greedy-Decoding über das ganze Vokabular und höchstens fünf neue Tokens. Ein Treffer verlangt EOS und eine kanonische, vom unabhängigen spaltenweisen Prüfer akzeptierte Summe.
- **Token Accuracy und Kreuzentropie** nutzen korrekte Antwortpräfixe. Gewertet werden Antwortziffern und EOS. Prompt- und Padding-Targets werden maskiert. Alle Mittelwerte sind über die gewerteten Tokens gewichtet.
- **Teilgruppen** nach Ziffernzahl beider Operanden, Länge der Sollantwort und Anzahl der in der exakten spaltenweisen Addition nötigen Überträge. Die Gruppen werden für jeden Split separat mit Nennern gezeigt. Die gezählten Überträge umfassen einen möglichen Übertrag in die führende Spalte.
- **Fehler** werden pro Prompt gespeichert. Fehlt EOS, hat das Vorrang als Fehlerklasse. Danach folgen ungültiges Zahlenformat und falsche Zahl. Falsche Zahlen werden zusätzlich nach Ausgabelänge und absolutem Fehler 1, 10, 100, 1.000 oder sonstiger Abweichung unterteilt. Ein numerisches Muster allein identifiziert keinen internen Rechenfehler.
- **Latenz** wird auf CPU mit einem PyTorch-Thread, Batch 1 und zehn Warm-ups pro Modell anhand von Validierungsprompts gemessen. Der Timer umfasst den tatsächlichen Greedy-Loop inklusive Tensorarbeit und Umwandlung der Ausgabe-IDs. Ein- und Ausgabeprüfung liegen außerhalb. Die Reihenfolge der beiden Modelle wechselt pro Aufgabe. Median, p95 und emittierte Tokens pro Sekunde werden je Modell und Split ausgewiesen. Es gibt keinen KV-Cache. EOS zählt als emittiertes Token, und ein Lauf ohne EOS zählt seine tatsächlich emittierten Tokens.
- **Positionen** werden nullbasiert ausgewertet. Für jede Position zählen wir reale Eingabe- und Zieltoken im Trainingssplit sowie Zieltoken und Qualität im Test. Wir prüfen die Forward-Grenzen, die maximalen benötigten Längen, die Drift der Positionstabelle gegen die Initialisierung und die AdamW-Momente im gespeicherten Checkpoint. Ein analytischer Vergleich reproduziert die reine Folge der Weight-Decay-Faktoren aus den aufgezeichneten Lernraten.

Die Auswertung erfasst genau die 505 eingefrorenen ID-Aufgaben und 505 OOD-Aufgaben. Beide Splits wurden vorab auf Integrität und Überschneidungen geprüft. OOD kombiniert längere Operanden mit einer anderen Eingabeverteilung und teilweise neuen absoluten Positionen. Ergebnisse nach Untergruppen sind deskriptiv. Es werden anhand der Testwerte keine Modelle, Checkpoints, Hyperparameter oder Decoding-Einstellungen ausgewählt.
