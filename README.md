# CNN-Labor: Katze, Hund oder Vogel?

## Starten
1. Python 3 installieren (nur die Standardbibliothek wird gebraucht).
2. Windows: Doppelklick auf `start.bat`. Mac/Linux: `./start.command` oder `python3 server.py`.
3. Der Browser öffnet `http://localhost:8000`.

Der Ordner `dataset/` (600 Trainings- und 150 Testbilder) und `model.json` (vortrainiertes Netz) liegen bei.

## In der Präsentation
- Reiter 03 "Erkennung": Testbild hineinziehen (oder Strg/Cmd+V) und die 7 animierten Schritte ansehen.
- Reiter 02 "Training": live trainieren (ca. 5 s pro Epoche, 12 Epochen reichen). "Vortrainiertes laden" stellt das fertige Modell wieder her.
- Tasten: Pfeile wechseln den Schritt, Leertaste pausiert.

## Mehr Bilder erzeugen (auf einem stärkeren Rechner)
    pip install pillow
    python gen_dataset.py --train 1500 --test 300 --size 128 --seed 7
Der Server findet neue Bilder automatisch.

## Dateien
- cnn.js: das CNN (Faltung, Pooling, Backpropagation, Adam), ohne Bibliotheken
- app.js, index.html, styles.css: die Website
- gen_dataset.py: Bildgenerator im Stil der Präsentation
