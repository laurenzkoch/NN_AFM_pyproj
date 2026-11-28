# Arbeitsablauf: Simulation, Optimierung und Training

Stand: 17.11.2026

## 1. Voraussetzungen

Alle Befehle werden aus dem Projektverzeichnis mit aktiviertem
Conda-Environment `Env_NN_AFM` ausgeführt.

MotorCAD muss auf jedem Simulationsgerät installiert und lizenziert sein.
Die konfigurierten Pfade zu MotorCAD und zur Basisdatei müssen auf dem
jeweiligen Gerät gültig sein.

Die Startdateien unter `src/executable_files` können über ihre Einstellungen
direkt in PyCharm konfiguriert werden. CLI-Argumente überschreiben die
entsprechenden Einstellungen.

## 2. Verteilte Simulation

### Aufgabenverteilung

Der Hauptrechner erzeugt Geometrien und Betriebspunkte, verteilt Aufträge
an die konfigurierten Worker und schreibt zurückgelieferte Ergebnisse
in die Ergebnis-CSV.

Worker können auf dem Hauptrechner und auf weiteren Rechnern laufen.
Die Anzahl der MotorCAD-Instanzen wird auf jedem Gerät separat festgelegt.

Auf Hauptrechner und Workern muss derselbe Wert für die Umgebungsvariable
`NN_AFM_WORKER_TOKEN` gesetzt sein.

### Worker starten

Beispiel auf dem Hauptrechner:

```powershell
python -m src.executable_files.main_sim_worker `
    --port 8001 `
    --workers 4 `
    --database "data/distributed_worker/main_worker.sqlite3"
```

Beispiel auf einem weiteren Rechner:

```powershell
python -m src.executable_files.main_sim_worker `
    --port 8000 `
    --workers 4 `
    --database "data/distributed_worker/connection_test.sqlite3"
```

Die Datenbankpfade beziehen sich jeweils auf das lokale Gerät.
Zwei gleichzeitig gestartete Worker-Server dürfen nicht dieselbe lokale
Worker-Datenbank verwenden.

### Konfiguration prüfen

Die folgende Netzwerkadresse ist ein Beispiel und muss zum Worker passen:

```powershell
python -m src.executable_files.main_mcad_sim `
    --worker-url "http://127.0.0.1:8001" `
    --worker-url "http://10.152.132.71:8000" `
    --check-workers
```

Die Prüfung kontrolliert die Worker-Konfiguration, ohne eine Simulation
einzureichen. Vier konfigurierte Slots auf jedem der beiden Geräte ergeben
insgesamt acht Simulationsslots.

### Simulation starten

```powershell
python -m src.executable_files.main_mcad_sim `
    --worker-url "http://127.0.0.1:8001" `
    --worker-url "http://10.152.132.71:8000"
```

Für den direkten PyCharm-Start werden die Einstellungen in
`src/executable_files/main_mcad_sim.py` verwendet.

### Ergebnisverarbeitung und Instanzrecycling

Ergebnisse werden nach der Verarbeitung einzeln in die CSV geschrieben.
Es wird keine anwachsende Liste sämtlicher Simulationsergebnisse im
Arbeitsspeicher gesammelt.

Bereits vorhandene Ergebnisse können aus kompatiblen Ergebnisdateien
übernommen werden. Voraussetzung ist die Übereinstimmung der geprüften
Simulationsmetadaten.

Jede MotorCAD-Instanz zählt ihre bearbeiteten Lastpunkte selbst.
Nach 500 Lastpunkten erfolgt vor der nächsten Aufgabe ein Neustart.
Referenzläufe und aus CSV übernommene Ergebnisse erhöhen diesen
Lastpunktzähler nicht.

Geometriebatches steuern den Instanzneustart nicht mehr.

Ein Benutzerabbruch wird über die Pipeline an die Ausführung weitergegeben.
Bei Netzwerkausführung wird die Beendigung des Laufs auf den Worker-Servern
angefordert. Die Controller-Lease überwacht zusätzlich den Kontakt zum
Hauptrechner.

Wenn ein Worker einen erforderlichen Neustart meldet, muss sein Server vor
dem nächsten Lauf neu gestartet werden.

## 3. Daten für Optimierung und Training

### Verzeichnis und Dateiauswahl

Die Quelldateien liegen direkt in:

```text
data/Training_data/
```

Jede CSV benötigt ihre zugehörige Metadatendatei:

```text
<Dateiname>.csv.meta.json
```

Eine oder mehrere CSV-Dateien werden ausdrücklich als Trainingsquellen
angegeben. Alle übrigen direkt im Verzeichnis liegenden CSV-Dateien werden
als Testquellen ausgewählt.

Unterverzeichnisse werden nicht automatisch durchsucht.

### Prüfung und Zusammenführung

Alle ausgewählten Dateien müssen kompatible Metadaten besitzen.
Fehlende, ungültige oder inkompatible Metadaten führen zum Abbruch mit
Angabe der betroffenen Datei.

Die angegebenen Trainingsdateien werden auf Maschinenebene zusammengeführt.
Die übrigen CSV-Dateien im Ordner `data/Training_data` werden als Testquellen
geladen. In beiden Gruppen muss mindestens eine verwendbare Maschine bleiben.

Eine vollständige Maschine mit `BMean_AirGap = 0` an allen Rasterpunkten
wird beim Laden verworfen. Die Quelldatei bleibt unverändert. Eine CSV
erscheint in den verwendeten Quellen, sobald sie mindestens eine Maschine
beiträgt. Doppelte Maschinen innerhalb einer Gruppe und Überschneidungen
zwischen Training und Test führen zu einem Fehler.

Jede Quelldatei muss vollständige Kennfelder für die verwendeten Maschinen
bereitstellen. Teilkennfelder verschiedener Dateien werden nicht zu einem
vollständigen Maschinenkennfeld zusammengesetzt.

### Normalisierung

Die Ausgangsskalierung wird ausschließlich auf dem Trainingsanteil bestimmt.
Testdaten werden mit denselben Werten skaliert.

Bei Verwendung bereits trainierter Autoencoder werden die Daten auf deren
gespeicherte Ausgangsskalierung umgestellt. Diese ist Bestandteil der
festen CNN-Sammlung und muss zum Decoder passen.

## 4. Architektur optimieren

Beispiel mit zwei Trainingsdateien:

```powershell
python -m src.executable_files.main_optimize `
    --csv "training_01.csv" "training_02.csv" `
    --network-type MLP `
    --trials 100 `
    --workers 4 `
    --max_layer 5 `
    --max_neuron 500 `
    --unit_step 10
```[config_logging.py](../src/config/config_logging.py)

Die Dateinamen sind durch vorhandene Trainingsdateien zu ersetzen.

`--trials` gilt pro Worker und Ausgabekanal.
Bei 100 Trials und vier Workern beträgt das Zielbudget 400 Trials je Kanal.

Die Architektursuche verwendet Optuna mit TPE. Das Zielbudget zählt Trials.
Mehrere Trials können dieselbe Architektur testen.

Training und Optimierung verwenden MSE auf den normalisierten Zielwerten.
Der MSE auf den externen Testdaten steuert Early Stopping und die Rangfolge
der Optuna-Trials. Die im Report ausgewiesenen Testwerte stammen damit aus
dem Datensatz, der auch zur Modellauswahl dient.

Der Report enthält R², MAE in physikalischen Einheiten und MARE in Prozent.
Für MARE wird der Betrag des physikalischen Referenzwerts im Nenner auf
mindestens `1e-4` begrenzt. Für Report, Einzelplots und Trainingsdatenanalyse
muss Arial installiert sein. Die Anwendung prüft die Schrift vor dem Start,
wenn der Lauf Reports erzeugt.

Bereits abgeschlossene Trials einer kompatiblen gespeicherten Study werden
auf das Zielbudget angerechnet. Vollständig bearbeitete Kanäle müssen nicht
erneut optimiert werden.

Die Fortsetzung setzt eine kompatible gespeicherte Experimentkonfiguration
und einen verfügbaren Study-Speicher voraus.

Für ein Kombimodell wird zusätzlich eine trainierte CNN-Sammlung über
`--autoencoders` angegeben.

Nach erfolgreicher Optimierung und finalem Training werden das trainierte
Modell, die Auswertung und die Raw-Architektur gespeichert.

### Referenzmodell (punktweise) optimieren

Setze in `src/executable_files/main_optimize.py` innerhalb von
`SETTINGS = OptimizationSettings(...)`:

```python
network_type = ("MLP",)
autoencoders = (None,)
point_batch_size = (1024,)
```

Alternativ aktiviert `--point-batch-size 1024` den Punktmodus auf der
Kommandozeile. Die effektive Einstellung für `autoencoders` muss `None` sein.
Mit `point_batch_size=None` wird das bisherige Referenzmodell in Kennfeldform
trainiert, sofern keine Autoencoder ausgewählt sind.

Das Punktmodell verwendet je Ausgangskanal ein MLP mit 17 Eingängen:

1. Normierte Luftspaltlänge und normierter Statorinnendurchmesser.
2. Zwölf Lambdawerte in der Reihenfolge `lambda_1` bis `lambda_12`.
3. Normierte Drehzahl `n / n_base`, q-Stromdichte und d-Stromdichte.

Die Stromdichten werden in A/mm² übergeben. Jedes MLP sagt einen einzelnen
normierten Zielwert voraus. Die Daten werden nach Maschinen aufgeteilt.
Erst danach werden die Kennfeldpunkte je Split in Batches verarbeitet.

Die Punktvariante verwendet eigene Optuna-Studies. Die Batchgröße gehört zur
Study-Konfiguration. Für Metriken und Reports werden die Vorhersagen auf dem
Auswertungsraster wieder zu Kennfeldern zusammengesetzt.

## 5. Raw-Modelle

### Reines MLP-Modell

`RawModel.json` enthält die ausgewählte Architektur.
MLP-Gewichte und gelernte Normalisierungswerte sind darin nicht gespeichert.

Beim späteren Training werden neue MLP-Gewichte initialisiert und
Skalierungswerte aus den neuen Trainingsdaten bestimmt.

Beim punktweisen Raw-Modell lautet `model_kind` `"pointwise_surrogate"`.
Jeder MLP-Eintrag enthält 17 Eingänge und `output_dims: [1]`. Beim Laden
erkennt `main_train.py` die Variante aus der Raw-Datei. Die Batchgröße
für dieses Standalone-Training beträgt standardmäßig 1024 Punkte.

### Reine Autoencoder-Architektur

Die Raw-Datei beschreibt die CNN-Architekturen.
Beim späteren Training werden neue Autoencoder erzeugt und trainiert.

### Kombimodell

Das Kombi-Raw-Modell besteht aus:

- `RawModel.json`
- `RawAutoencoders_<Kennung>.pt`

Die JSON-Datei enthält die MLP-Architekturen und einen Dateinamen samt Hash
für den zugehörigen CNN-Checkpoint.

Der Checkpoint enthält die bei der Optimierung verwendeten trainierten
Autoencoder einschließlich Achsen, Skalierung und Datenherkunft.

Beide Dateien müssen gemeinsam verschoben werden.

Beim erneuten Kombi-Training werden ausschließlich die MLPs neu initialisiert
und trainiert. Die Autoencoder bleiben eingefroren.
Testmaschinen dürfen nicht bereits zur CNN-Vortrainierung oder deren
Modellauswahl verwendet worden sein.

## 6. Raw-Modell eigenständig trainieren

```powershell
python -m src.executable_files.main_train `
    --raw-model "Reference_model_pointwise/DEIN_LAUF/RawModel.json" ` `
    --csv "training_01.csv" "training_02.csv" `
    --epochs 2000 `
    --patience 50 `
    --learning-rate 0.001 `
    --weight-decay 0.0 `
    --seed 42
```

Modellpfad und Dateinamen müssen durch vorhandene Dateien ersetzt werden.

Alternativ können in `main_train.py` die Konstanten `RAW_MODEL_PATH` und
`TRAINING_CSVS` sowie die Trainingseinstellungen gesetzt werden.

Eine über CLI angegebene Trainingsdateiliste ersetzt die Liste aus den
Einstellungen.

Mit `--no-reports` entfallen Plots und PDF-Bericht.
Modell und `evaluation.pt` werden weiterhin gespeichert.

## 7. Fortschritt, Restzeit und Logging

Simulation, Optimierung und eigenständiges Training verwenden die
Pipeline-Oberfläche mit Abbruchmöglichkeit.

Die Restzeit basiert auf bereits abgearbeiteter Arbeit.
Beim eigenständigen Training dienen abgeschlossene Kanäle als Arbeitseinheit.
Vor dem ersten abgeschlossenen Kanal liegt noch keine belastbare Schätzung vor.

Unterschiedliche Netzgrößen und Early Stopping können die tatsächliche
Dauer je Kanal verändern.

INFO-Meldungen erscheinen in der Konsole.
Die Logdatei enthält zusätzlich DEBUG-Meldungen.
Trainingszwischenstände werden zeitlich begrenzt protokolliert.

## 8. Ausgabekanäle

Die neuronalen Netze verwenden:

1. `ShaftTorque`
2. `SystemEfficiency`
3. `BMean_AirGap`
4. `ConductorLoss`
5. `StatorIronLoss_Total`
6. `RotorIronLoss_Total`

`MagnetLoss` bleibt eine Simulations- und CSV-Ausgabe.
Es ist kein Ausgang des Surrogate-Modells.

Modelle mit einer abweichenden gespeicherten Kanalstruktur werden nicht
automatisch auf die aktuelle Struktur umgedeutet.