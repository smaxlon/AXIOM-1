# AXIOM-1

**ENSAR AI LABS · Understand. Build. Train. Evaluate. Verify.**

## Meilenstein 1 · Daten, Tokenizer und Verifikation

Lokal genutzte Umgebung: Windows 11 Pro, Ryzen 5 2600 (6 Kerne, 12 Threads), rund 16 GiB RAM, Radeon RX 580 (8 GiB VRAM laut Treiber), rund 5,2 GiB freier Platz auf C: bei der Erstprüfung. Python 3.11.9 (64 Bit) und Git 2.55.0 sind vorhanden. Für Datenerzeugung und Datenlabor genügt die Python-Standardbibliothek. Die Architektur läuft mit PyTorch 2.14.1 (CPU) in einer lokalen virtuellen Umgebung.

```powershell
python -B -m unittest -v test_axiom
python -B dataset.py --seed 42 --out data
python -B build_lab.py
```

Öffne danach `lab.html` für die interaktive Laboransicht. Sie zeigt die Prüfergebnisse der Datenerzeugung und Tokenfolgen aus den gespeicherten Beispielen. Das Manifest enthält Seed, Zeilenzahlen und SHA-256-Prüfsummen. Behalte für bytegenaue Reproduktion Python 3.11.9 als Referenz.

| Split | Operanden | Anzahl | Zweck |
|---|---|---:|---|
| Train | 0–99 | 4.040 | Gewichte anpassen |
| Validierung | 0–99 | 505 | Entwicklung und Auswahl |
| Test ID | 0–99 | 505 | Neue Paare aus demselben Zahlenbereich |
| Test OOD | 100–999 | 505 | Transfer auf zwei dreistellige Operanden |

Der Generator speichert jedes Paar in der Reihenfolge `a ≤ b`. So können `8+97` und `97+8` nie auf verschiedene Splits verteilt werden. Der OOD-Split zieht gleichverteilt aus Paaren verschiedener dreistelliger Operanden und entfernt Duplikate. Dadurch fehlen dort gleiche Operanden, die in den anderen Splits vorkommen können. Für spätere Vergleiche berichten wir auch Ergebnisse nach Zahl der Überträge und Antwortlänge. Die Formate sind synthetisch und testen einen eng begrenzten Teil mathematischer Fähigkeiten.

### Drei Stellen zum Mitlesen

1. In `dataset.py` berechnet Python mit `left + right` die Sollantwort. Der unabhängige Prüfer in `verifier.py` rechnet spaltenweise. Bei 97 + 8 liefert `divmod(7 + 8, 10)` erst den Übertrag 1 und die Ergebnisziffer 5. Die nächste Spalte verarbeitet 9 + 0 + 1 und erzeugt einen weiteren Übertrag.
2. In `tokenizer.py` wird jede Ziffer und jedes Rechenzeichen auf eine feste ID abgebildet. `<bos>` markiert den Anfang und `<eos>` das Ende. Bei der späteren Generierung endet die Eingabe direkt nach `=`.
3. In `test_axiom.py` prüfen wir unter anderem, dass die Splits paarweise disjunkt sind, Bytefolgen und Hashes reproduzierbar bleiben und der Prüfer falsche Antworten verwirft.

## Meilenstein 2 · Embeddings und Decoder-Architektur

Öffne `architecture.html` aus dem Datenlabor. Die Architekturansicht enthält Forward-Daten eines **untrainierten** Modells mit Modell-Seed 42. Sie zeigt echte Gewichte und Ausgaben für vier Prompts aus Training und Validierung. Die Browserinteraktion wählt zwischen diesen berechneten Ansichten. Das Ausführen der Python-Datei erzeugt eine neue Momentaufnahme.

Zur Reproduktion aus dem Projektordner mit einer neuen lokalen Umgebung:

```powershell
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
.venv\Scripts\python.exe -B -m unittest -v
.venv\Scripts\python.exe -B build_architecture.py
.venv\Scripts\python.exe -B build_lab.py
```

In diesem Workspace liegt die bereits eingerichtete Python-Umgebung unter `../../work/axiom-venv/Scripts/python.exe`. Die Tests prüfen unter anderem das gespeicherte Dataset, die Zielverschiebung, gültige und normierte Ausgaben, Maskierung und gleiche Präfix-Vorhersagen trotz veränderter Folgetokens.

### Was im Decoder passiert

1. **Token- und Positions-Embeddings.** Für ein Token mit ID (i) an Position (t) addieren wir Zeile (i) aus der Tokenmatrix und Zeile (t) aus der Positionsmatrix. Beide haben 64 Merkmale. Dieselbe Ziffer erhält an zwei Positionen denselben Tokenvektor und unterschiedliche Positionsvektoren. Bei einem Prompt mit sieben Token hat die eingebettete Eingabe die Form `[1, 7, 64]` für Batch, Zeit und Merkmale.
2. **Causal Multi-Head Self-Attention.** Drei lineare Projektionen erzeugen Query, Key und Value. Pro Kopf ergibt das `[Batch, Köpfe, Zeit, Merkmale pro Kopf]`, mit vier Köpfen und je 16 Merkmalen. Das Skalarprodukt aus einem Query und einem Key misst die Übereinstimmung. Wir teilen durch die Wurzel aus 16, setzen Scores für zukünftige Positionen auf minus unendlich und wenden Softmax über die Key-Positionen an. Anschließend bildet jeder Kopf die gewichtete Summe seiner Values. Die vier Ausgaben werden zusammengefügt und linear projiziert.
3. **LayerNorm, Feedforward und Residuals.** LayerNorm normalisiert pro Token über seine Merkmale. Der Feedforward-Teil verarbeitet jedes Token separat mit den Breiten 64 → 256 → 64 und GELU. Jeder Block addiert zuerst den Attention-Beitrag und dann den Feedforward-Beitrag zum jeweiligen Eingang. Diese Residualpfade erhalten einen direkten Weg durch den Block, den die beiden Teilnetze ergänzen können.
4. **Output.** Eine abschließende LayerNorm und eine lineare Projektion liefern pro Position 15 Logits. Softmax wandelt diese relativen Scores in eine Verteilung über die 15 Token um. An der Position des Gleichheitszeichens ist die nächste Ziel-ID die erste Antwortziffer. Bei `3+8=11` folgen auf die zweite `1` das End-Token und damit das Signal, die Ausgabe zu beenden.

Die Modellkonfiguration nutzt eine gelernte Positionstabelle mit 16 Einträgen. Die späteren OOD-Experimente müssen berücksichtigen, ob bestimmte Positionen während des Trainings überhaupt vorkamen. Die aktuelle Kreuzentropie dient der Diagnose des Forward Passes. Es gab keinen Optimizer-Schritt.

## Meilenstein 3 · Training und Optimierung

Der erste abgeschlossene Lauf ist im [Trainingsbericht](TRAINING-REPORT.md) dokumentiert. Die [interaktive Aufzeichnung](training.html) funktioniert auch nach dem Beenden des lokalen Servers.

`train.py` trainiert lokal mit AdamW. Voreinstellungen sind Batchgröße 64, Lernrate 0,001, 20 Epochen, Seed 42, vier CPU-Threads, Weight Decay 0,01 und globale Gradient-Clipping-Schwelle 1,0. Der Trainer prüft vorab alle Datendateien auf integren Inhalt und disjunkte Operandenpaare. Für Forward Passes verwendet er ausschließlich Training und Validierung. Die Loss-Maskierung wird auf allen Zeilen dieser beiden Splits kontrolliert.

Mit der virtuellen Umgebung aus Meilenstein 2 lässt sich ein künftiger Lauf in einem neuen Ordner reproduzieren. Öffne den Monitor im Browser unter [127.0.0.1:8765](http://127.0.0.1:8765/).

```powershell
# Erste Konsole: Monitor starten
.venv\Scripts\python.exe -B serve_training.py --run runs/reproduction

# Zweite Konsole: Test, Kurzcheck und regulärer Lauf
.venv\Scripts\python.exe -B -m unittest -v
.venv\Scripts\python.exe -B -u train.py --run runs/smoke --smoke
.venv\Scripts\python.exe -B -u train.py --run runs/reproduction --batch-size 64 --lr 0.001 --epochs 20 --seed 42
```

In diesem Workspace ist die vorhandene Python-Umgebung weiterhin `../../work/axiom-venv/Scripts/python.exe`. Der reguläre Lauf schreibt seine Messwerte zeilenweise in `events.jsonl`. `last.pt` enthält den finalen Modell- und Optimizer-Zustand. `best.pt` wird nach exakter Validierungsgenauigkeit ausgewählt, bei Gleichstand nach kleinerem Validierungs-Loss. Die Checkpoints speichern dazu die Architektur, Konfiguration, Daten-Hashes und Zufallszustände. Für einen Offline-Export verwende `serve_training.py --run runs/reproduction --export training.html`.

### Ein Optimierungsschritt

1. **Forward Pass.** `model(inputs)` berechnet die Logits für jedes Eingabetoken und alle 15 Vokabulartokens. In einem Batch ist die Form `[Batch, Zeit, 15]`.
2. **Loss.** Die Kreuzentropie nimmt für jede überwachte Position den negativen Logarithmus der Wahrscheinlichkeit des korrekten nächsten Tokens. Die Summe wird durch die Zahl der überwachten Tokens geteilt. Das Trainingssignal beginnt an der Eingabeposition von `=` und endet bei der Vorhersage von `<eos>`. [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
3. **Backpropagation.** `loss.backward()` berechnet per Kettenregel für jeden Parameter die Ableitung des Loss. Ein Gradient zeigt, wie empfindlich der Loss auf eine kleine Änderung dieses Parameters reagiert. Gradient Clipping skaliert den gesamten Gradientenvektor herunter, wenn seine L2-Norm über 1,0 liegt.
4. **Update.** `optimizer.step()` aktualisiert die Gewichte anhand der geglätteten Gradienten und ihrer Quadrate. AdamW wendet zusätzlich einen getrennten Weight Decay an. Vor der nächsten Batch räumt `zero_grad()` die alten Gradienten weg. [PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)

**Zwei Validierungsmetriken.** Für den Loss erhält das Modell während der Bewertung die vorangegangenen korrekten Antworttokens. Beim Exact Match startet es nur mit der Aufgabe, wählt jeweils das wahrscheinlichste Token und hängt seine eigene Ausgabe an. Gezählt wird eine vom unabhängigen Prüfer akzeptierte Summe mit generiertem Schluss-Token innerhalb von fünf neuen Tokens. Trainings-Loss pro Epoche ist ein nach überwachten Tokens gewichteter Mittelwert der Batch-Losses während der Updates. Validierungs-Loss wird mit dem Modellzustand am Ende der Epoche gemessen.

## Meilenstein 4 · Wissenschaftliche Evaluation

Der [Benchmark-Explorer](benchmark.html) vergleicht den anhand der Validierung eingefrorenen Checkpoint mit derselben untrainierten Initialisierung auf 505 ID- und 505 OOD-Aufgaben. Es wurden ausschließlich Inferenz und schreibgeschützte Modellprüfungen ausgeführt. Messprotokoll, Fehleranalyse und Reproduktionsbefehle stehen im [Benchmark-Bericht](BENCHMARK-REPORT.md).

## Forschungsplan

**Hypothese.** Ein kleiner Decoder-Transformer lernt mit überwachten Übertragsschritten, dreistellige Summen zuverlässiger zu erzeugen als mit reinen Endergebnissen. Zuerst klären wir, ob das gewählte Setup Addition innerhalb des Trainingszahlenbereichs lernt.

| Etappe | Ergebnis | Prüfung |
|---|---|---|
| 1 · Fundament | Generator, eigener Zeichentokenizer, separater Prüfer | Disjunkte Paare, deterministische Dateien, Fehlerfälle |
| 2 · Decoder-Architektur | Eigener kausaler Decoder in PyTorch, zufällige Initialisierung; Architekturansicht mit Tensorformen, Embeddings und Next-Token-Verteilungen | Zielverschiebung, Forward Pass, Kausalmaske und Präfix-Invarianz |
| 3 · Erster Lernlauf und Messinstrumente | Lokale Trainingsansicht mit Loss, exakter Validierungsgenauigkeit, Schrittfortschritt, gemessener CPU-/RAM-Last und Attention pro Kopf; Playground mit Checkpoint und Parametern für neue Läufe | Kleine Batch auswendig lernen, CPU-Zeit messen, Metriken aus demselben Lauf abgleichen; Hardwarewerte nur bei verfügbarer Telemetrie |
| 4 · Kontrollierte Experimente | Baselines, Ablationen und eingefrorene Testauswertung | Je Konfiguration mindestens drei gemeinsame Initialisierungsseeds; Einzelwerte, Mittelwert und Standardabweichung je Split |
| 5 · Skalierung und Veröffentlichung | Bei tragbarem Zeit- und Speicherbedarf 5–20 Mio. Parameter; Gewichte, GitHub-Repository, Benchmarks und englisches Paper | CPU-Profil und Bedarf vorab aus kleinen Läufen schätzen; Konfiguration, Daten-Hashes und Checkpoints dokumentieren |

### Messprotokoll

- **Metrik.** Das Modell erzeugt die Antwort aus dem Prompt ohne vorgegebene Lösungsziffern. Exact Match zählt eine Antwort nur, wenn der unabhängige Prüfer sie akzeptiert und die Generierung mit EOS endet. Reporte Treffer und Nenner getrennt für Validierung, ID und OOD. Beim Training erfassen wir mittlere Kreuzentropie auf Antworttokens inklusive EOS und ohne Padding. Token-Accuracy ist eine zusätzliche Diagnose.
- **Baselines.** Häufigste Trainingsantwort, Lookup nach kanonischem Paar und exakte spaltenweise Addition. Beim Lookup werden unbekannte Paare als ungelöst gewertet. Der symbolische Rechner dient als Referenz für die Aufgabe.
- **Ablationen.** Endergebnis gegen verifizierbare Übertragsschritte, später Positionskodierung als eigener Faktor. Halte Aufgaben, Architektur und Seeds innerhalb jedes Vergleichs konstant. Gleiche Optimierungsschritte und Beispiele ab und dokumentiere die verarbeiteten Tokens. Reporte bei unterschiedlicher Ziellänge ergänzend einen Vergleich mit vergleichbarem Tokenbudget.
- **Testdisziplin.** Wähle Hyperparameter anhand der Validierung und friere sie vor dem Test ein. Führe für OOD-Entwicklung bei Bedarf einen separaten Entwicklungssplit ein. Erfasse Seed, PyTorch-Version, Gerät, Daten-Hashes, Trainingskonfiguration und Checkpoint pro Lauf.
- **Folgeaufgaben.** Prüfe zuerst unterschiedliche Übertragsketten und Operandenlängen separat. Danach folgen mehrstellige Multiplikation und Aufgaben mit mehreren Operationen, jeweils mit eigenem Prüfer und vorab definiertem Transferkriterium. Eine Attention-Heatmap zeigt, welche Token ein Kopf gewichtet. Für Aussagen über gelernte Verfahren brauchen wir zusätzlich kontrollierte Eingriffe und Fehlermuster.

### Ausgangsliteratur

- Vaswani et al. führen den Transformer und die skalierte Dot-Product Attention ein. [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Lee et al. untersuchen arithmetisches Training kleiner Transformer aus zufälliger Initialisierung, inklusive Aufgabenformat und Zwischenschritten. [Teaching Arithmetic to Small Transformers](https://arxiv.org/abs/2307.03381)
- Jelassi et al. untersuchen den Einfluss von Positionsrepräsentationen auf die Längengeneralisierung bei Addition und Multiplikation. [Length Generalization in Arithmetic Transformers](https://arxiv.org/abs/2306.15400)
- Power et al. zeigen an kleinen algorithmischen Datensätzen, dass Generalisierung zeitlich deutlich nach dem Fit auf Trainingsdaten auftreten kann. [Grokking](https://arxiv.org/abs/2201.02177)

Die erste Studie ist als nachvollziehbares Lern- und Reproduktionsexperiment angelegt.
