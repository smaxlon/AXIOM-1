# AXIOM-1 · Protokoll vor Experiment B

## Ein Faktor: Reihenfolge der Zielziffern

Zwei neue Modelle mit den ursprünglichen absoluten Positions-Embeddings starten mit exakt denselben Gewichten aus Seed 42. Dem Kontrollarm wird beispielsweise `120<eos>` als Ziel gegeben. Im zweiten Arm ist das Ziel `021<eos>`. Prompt, Zahl der Tokens, Vokabular und Architektur bleiben gleich. Die Umkehr erfolgt nur auf der Ziffernfolge. Null am Anfang des umgekehrten Targets ist erlaubt. EOS bleibt das Ende. Bei der Prüfung wird eine generierte Folge in die übliche Richtung gebracht und mit dem unabhängigen Prüfer gewertet. Eine Ausgabe ohne EOS zählt als Fehler.

Die Einerstelle wird bei Addition zuerst berechnet. Beim umgekehrten Ziel liegen die bereits generierten niederwertigen Ziffern beim nächsten Schritt im kausalen Kontext. Es werden keine Überträge oder zusätzlicher Rechenschritte vorgegeben. Die Umstellung kann trotzdem auch andere Lernschwierigkeiten ändern, insbesondere die Statistik der nächsten Ziffer. [Lee et al., Teaching Arithmetic to Small Transformers](https://arxiv.org/abs/2307.03381)

## Bedingungen und Messpunkte

20 Epochen mit denselben 4.040 Aufgaben, Batch 64, AdamW, Lernrate 0,001, Weight Decay 0,01, Clipping 1,0, vier CPU-Threads und 1.280 Updates je Arm. Beide Arme sehen die Aufgaben in derselben Shuffle-Reihenfolge. Beide haben 103.055 Parameter. Train und Validation Loss sind über Antwort- und EOS-Tokens gemittelt. Die Zielreihenfolge ist Teil der jeweiligen Faktorisierung des Loss.

Der primäre Vergleich ist Epoche 20 gegen Epoche 20. Epoche 0, 5, 10, 15 und 20 sind vorab festgelegte Diagnosepunkte für die alten 505 ID- und 505 OOD-Aufgaben. Zusätzlich werden dieselben ID-Werte mit auf drei Stellen aufgefüllten Operanden diagnostiziert. Diese Gegenprobe ändert Eingabelänge und führende Nullen gemeinsam. Es gibt keine Modell- oder Hyperparameterauswahl anhand dieser Diagnosen. Die reservierten Abschlusstestdateien werden nicht geöffnet.

- Exact Match verlangt Greedy-Ausgabe mit EOS, höchstens fünf generierte Tokens und mathematisch korrekte kanonische Antwort. Das Modell sieht beim Generieren nur den Prompt und eigene vergangene Tokens.
- Sofortiges EOS ist EOS als erster Ausgabeschritt. Vorzeitiges EOS zählt alle Fälle mit EOS vor der erforderlichen Ziffernanzahl, auch wenn zusätzlich ein Syntaxfehler auftritt. Ausgabelänge zählt emittierte Tokens bis vor EOS. Bei fehlendem EOS zählt die gesamte emittierte Folge.
- Exact Match und EOS werden nach Anzahl tatsächlich nötiger spaltenweiser Überträge verglichen. Eine Ziffer an einer Übertragsstelle ist ein Treffer, wenn die normalisierte, mit EOS beendete Antwort an genau diesem Stellenwert die richtige Ziffer enthält. Fehlende Stellen und syntaktisch ungültige Ausgaben zählen als falsch. Wir berichten die Nenner. Ein Treffer weist für sich genommen keine interne Berechnung eines Übertrags nach.
- Die erste emittierte Ziffer ist im Kontrollarm die höchstwertige Ziffer, im zweiten Arm die Einerstelle. Diese Trefferquoten haben unterschiedliche Ziele. Für einen direkten Vergleich der Einer- oder Übertragsstellen dient die normalisierte Ausgabe.

Dies ist der erste gepaarte Seed. Ein beobachteter Effekt gilt zunächst für diese Daten, Modellgröße und Optimierungskonfiguration. Die früheren Checkpoints, Diagnoseprotokolle, Dashboards und Berichte bleiben als separate Artefakte erhalten.
