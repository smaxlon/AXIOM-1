# AXIOM-1 · Protokoll vor Experiment C

## Ein Faktor: Stellenwertmerkmale im Prompt

Der Vergleich verwendet den ursprünglichen Decoder mit absoluten Positionen und der normalen Antwortreihenfolge. Beide Varianten starten bitgenau gleich. Im zweiten Arm erhält jede Operandenziffer zusätzlich einen festen 64-dimensionalen Vektor. Der Exponent ergibt sich durch Zählen vom rechten Rand des jeweiligen Operanden, mit 0 für Einer, 1 für Zehner und 2 für Hunderter. Bei `139+392=` erhalten die Ziffern beider Operanden die Codes 2, 1 und 0. BOS, Rechenzeichen, vorangestellte Antwortziffern beim Training, generierte Ziffern und Padding erhalten einen Nullvektor. Die Codes werden allein aus dem bekannten Prompt gebildet.

Für den Exponenten p und Frequenz f werden je ein Sinus- und Kosinuswert aus p mal f mit Amplitude 0,02 gebildet. Die 32 Frequenzen liegen geometrisch zwischen 1 und 1/16. Die Tabelle ist ein fester Buffer. Auch ein bisher ungesehener Hundertercode lässt sich so nach derselben Regel bilden. Es kommen weder Token noch trainierbare Gewichte hinzu. Die absolute Position und die Stellenbedeutung sind verschiedene Informationen. Die Variante ist durch Arbeiten mit Ziffernpositionen motiviert. Sie verwendet einen eigenen festen Code nur für den Eingabeprompt. [McLeish et al., Transformers Can Do Arithmetic with the Right Embeddings](https://arxiv.org/abs/2405.17399)

## Kontrollbedingungen

Je 103.055 Parameter, normales Ausgabeformat, Kontextlimit 16, Seed 42, dieselben 4.040 Aufgaben in derselben Batch-Reihenfolge, Batch 64, AdamW, Lernrate 0,001, Weight Decay 0,01, Gradient Clipping 1,0, vier CPU-Threads und 20 Epochen mit 1.280 Updates pro Arm. Wir zählen echte Eingabe- und überwachte Ziel-Tokens. Wir protokollieren die längste Trainingseingabe, die Anzahl zusätzlicher Skalaradditionen als Aufwand im Trainings-Forward und gemessene Update-Zeit. Die Laufzeit ist implementations- und lastabhängig.

## Diagnoseplan

Der Hauptvergleich nutzt Epoche 20. Vorab festgelegte Diagnosepunkte sind Epoche 0, 5, 10, 15 und 20. Bewertet werden die bisherigen ID- und OOD-Daten sowie die bereits verwendete Gegenprobe mit denselben ID-Operanden auf drei Stellen gefüllt. Es werden ausschließlich die bisherigen Datensplits geöffnet.

- Exact Match verlangt Greedy-Generierung, mathematisch korrekte kanonische Antwort und EOS innerhalb von fünf neuen Tokens. Train und Validation Loss zählen nur Antwortziffern und EOS. Vorzeitiges EOS zählt Abschluss vor der erforderlichen Ziffernzahl. Ausgabelänge zählt die tatsächlichen emittierten Tokens vor EOS oder, falls EOS fehlt, bis zum Limit.
- Ziffern werden rechtsbündig an ihrem Stellenwert mit der Sollsumme verglichen. Fehlende Stellen und syntaktisch ungültige oder nicht abgeschlossene Antworten zählen als Fehler. Berichtet werden Einer, Zehner, Hunderter, Tausender, Genauigkeit nach Zahl der Überträge und korrekte Ziffern an Positionen mit tatsächlich eingehendem Übertrag. Das Fehlermaß zeigt Ausgabequalität an diesen Stellen.
- **Shortcut-Diagnose.** Erst nach Epoche 20 drehen wir im Stellenwertarm die Zuordnung der Codes innerhalb jedes Operanden um. Token-IDs, absolute Positionen, Kontext, Satzlänge und Modellgewichte bleiben dabei gleich. Diese Inferenzprobe zeigt Empfindlichkeit gegenüber der Zuordnung der Zusatzcodes. Sie ist eine Verteilungsänderung beim Test und identifiziert keinen internen Rechenalgorithmus. Die aufgefüllte ID-Probe verändert zugleich Länge und führende Nullen.

Ein gepaarter Seed erlaubt Aussagen über diesen Lauf. Die diagnostischen Ausgaben steuern weder die Wahl von Epochen noch Modellupdates. Die reservierten Abschlusstestdateien bleiben geschlossen.
