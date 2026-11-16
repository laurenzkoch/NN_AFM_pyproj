# NN_AFM

MotorCAD-Simulation, Architektur­optimierung und Training neuronaler
Surrogate-Modelle für elektrische Maschinen.

Das Projekt erzeugt Geometrien und Betriebspunkte, berechnet Kennfelder
mit MotorCAD und verwendet die Ergebnisse für kanalweise neuronale Modelle.
Simulationen können lokal oder verteilt auf mehreren Geräten ausgeführt werden.

Stand dieser Dokumentation: 17.11.2026.

## 1. Funktionsumfang

- Lokale und verteilte MotorCAD-Simulation.
- Individuell einstellbare Workerzahl je Gerät.
- Wiederverwendung kompatibler Simulationsergebnisse.
- Einzelnes Schreiben abgeschlossener Ergebnisse in CSV-Dateien.
- Neustart jeder MotorCAD-Instanz nach 500 bearbeiteten Lastpunkten.
- Architektur­optimierung mit Optuna und Fortsetzung kompatibler Studies.
- Gemeinsame Verwendung mehrerer Trainingsdateien.
- Automatische Auswahl der übrigen CSV-Dateien als Testdaten.
- Export von trainierten Modellen und wiederverwendbaren Raw-Modellen.
- Eigenständiges Training gespeicherter Raw-Modelle.
- GUI mit Fortschritt, geschätzter Restzeit und Abbruchmöglichkeit.
- Logging von Simulation, Optimierung und Training.

## 2. Modellvarianten

| Variante | Aufgabe |
|---|---|
| Direktes MLP-Modell | Geometriemerkmale auf Ausgangskennfelder abbilden |
| CNN-Autoencoder | Kennfelder kanalweise komprimieren und rekonstruieren |
| Kombimodell | Geometriemerkmale mit MLPs auf latente Darstellungen abbilden und mit festen CNN-Decodern rekonstruieren |

Die Modelle werden kanalweise aufgebaut.

### NN-Ausgabekanäle

Das Surrogate-Modell besitzt sechs Ausgabekanäle:

1. `ShaftTorque`
2. `SystemEfficiency`
3. `BMean_AirGap`
4. `ConductorLoss`
5. `StatorIronLoss_Total`
6. `RotorIronLoss_Total`

`MagnetLoss` bleibt eine Simulationsausgabe und eine Spalte der CSV-Dateien.
Es ist kein Ausgang des Surrogate-Modells.

Gespeicherte Modelle mit einer abweichenden Kanalstruktur werden nicht
automatisch in die aktuelle Struktur umgewandelt.

## 3. Voraussetzungen und Installation

Der Projektstand verwendet Python 3.14.
Die Abhängigkeiten und Versionen sind in folgenden Dateien beschrieben:

- [environment.yml](environment.yml)
- [requirements.txt](requirements.txt)
- [requirements-dev.txt](requirements-dev.txt)

MotorCAD und gegebenenfalls eduVPN müssen separat installiert sein.
Auf jedem Simulationsgerät müssen gültige MotorCAD-Pfade und eine verfügbare
Lizenz vorhanden sein.

### Umgebung erstellen

```powershell
conda env create -f environment.yml
conda activate Env_NN_AFM
```

Bei bereits vorhandener Umgebung:

```powershell
conda activate Env_NN_AFM
```

Entwicklungsabhängigkeiten installieren:

```powershell
python -m pip install -r requirements-dev.txt -c requirements.txt
```

`scipy-stubs` stellt zusätzliche Typinformationen für die Entwicklungsumgebung
bereit.

Alle folgenden Befehle werden aus dem Projektverzeichnis ausgeführt.

## 4. Konfiguration und Einstiegspunkte

| Datei | Verantwortung |
|---|---|
| `src/config/config_paths.py` | Projekt-, Daten-, MotorCAD- und weitere Programmpfade |
| `src/config/config_mcad_parameters.py` | Simulationsparameter und CSV-Schema |
| `src/config/config_nn_parameters.py` | NN-Ausgabekanäle |
| `src/config/simulation_settings.py` | Einstellungen für den Simulationsstart |
| `src/config/optimization_settings.py` | Einstellungen für die Architektur­optimierung |
| `src/config/training_settings.py` | Gemeinsame Trainingsparameter und Raw-Trainingseinstellungen |

Die Main-Dateien enthalten übersichtliche Einstellungen für den direkten
Start in PyCharm. CLI-Argumente überschreiben die entsprechenden Einstellungen.

| Aufgabe | Startdatei |
|---|---|
| Simulation | `src/executable_files/main_mcad_sim.py` |
| Simulationsworker | `src/executable_files/main_sim_worker.py` |
| Architektur optimieren | `src/executable_files/main_optimize.py` |
| Raw-Modell trainieren | `src/executable_files/main_train.py` |

Für das Raw-Training werden in `main_train.py` insbesondere
`RAW_MODEL_PATH` und `TRAINING_CSVS` gesetzt.

## 5. Simulation

### Lokale Ausführung

Für lokale Simulationen werden in den Simulationseinstellungen
`worker_urls=()` und die gewünschte Anzahl `local_workers` gesetzt.

Der Start erfolgt über `main_mcad_sim.py` in PyCharm oder:

```powershell
python -m src.executable_files.main_mcad_sim
```

### Verteilte Ausführung

Der Hauptrechner erzeugt Geometrien und Betriebspunkte, verteilt Aufträge
an die Worker und schreibt zurückgelieferte Ergebnisse in die Ergebnis-CSV.

Worker können auf dem Hauptrechner und auf weiteren Rechnern laufen.
Ihre Anzahl wird auf jedem Gerät separat festgelegt.

Der Hauptrechner muss die HTTP-Endpunkte der Worker erreichen können.
Auf Hauptrechner und Workern muss derselbe Token über die Umgebungsvariable
`NN_AFM_WORKER_TOKEN` konfiguriert sein.

Beispiel für vier Worker auf dem Hauptrechner:

```powershell
python -m src.executable_files.main_sim_worker `
    --port 8001 `
    --workers 4 `
    --database "data/distributed_worker/main_worker.sqlite3"
```

Beispiel für vier Worker auf einem weiteren Gerät:

```powershell
python -m src.executable_files.main_sim_worker `
    --port 8000 `
    --workers 4 `
    --database "data/distributed_worker/connection_test.sqlite3"
```

Die Datenbankpfade beziehen sich jeweils auf das lokale Gerät.
Zwei gleichzeitig gestartete Worker-Server dürfen nicht dieselbe lokale
Worker-Datenbank verwenden.

### Worker prüfen

Die Netzwerkadresse im folgenden Beispiel muss zum tatsächlichen Worker passen:

```powershell
python -m src.executable_files.main_mcad_sim `
    --worker-url "http://127.0.0.1:8001" `
    --worker-url "http://10.152.132.71:8000" `
    --check-workers
```

Die Konfigurationsprüfung reicht keine Simulation ein.

### Netzwerksimulation starten

```powershell
python -m src.executable_files.main_mcad_sim `
    --worker-url "http://127.0.0.1:8001" `
    --worker-url "http://10.152.132.71:8000"
```

### Ergebnisverarbeitung und Neustart

Abgeschlossene Ergebniszeilen werden einzeln verarbeitet und in die CSV
geschrieben. Es wird keine anwachsende Liste sämtlicher Simulationsergebnisse
im Arbeitsspeicher gesammelt.

Jede MotorCAD-Instanz zählt ihre bearbeiteten Lastpunkte selbst.
Nach 500 Lastpunkten erfolgt vor der nächsten Aufgabe ein Neustart.

Referenzläufe und aus CSV übernommene Ergebnisse erhöhen diesen
Lastpunktzähler nicht. Geometriebatches steuern den Neustart nicht mehr.

Ein Kennfeld mit `MAP_SIZE = (5, 5, 5)` enthält weiterhin 125 Betriebspunkte.
Die Kennfeldgröße ist unabhängig vom Neustartgrenzwert einer Instanz.

Bereits vorhandene Ergebnisse werden nur aus kompatiblen Ergebnisdateien
übernommen. Dabei werden die Simulationsmetadaten geprüft.

### Abbruch

Ein Benutzerabbruch wird über die Pipeline an die Ausführung weitergegeben.
Bei Netzwerkausführung wird die Beendigung des Laufs auf den Worker-Servern
angefordert.

Die Controller-Lease überwacht zusätzlich den Kontakt zum Hauptrechner.
Meldet ein Worker einen erforderlichen Neustart, muss sein Server vor dem
nächsten Lauf neu gestartet werden.

## 6. Trainings- und Testdaten

Die Quelldateien liegen direkt in:

```text
data/Training_data/
```

Zu jeder CSV gehört eine Metadatendatei:

```text
<Dateiname>.csv.meta.json
```

CSV und Metadatendatei müssen gemeinsam bereitgestellt werden.

### Dateiauswahl

Eine oder mehrere CSV-Dateien werden ausdrücklich als Trainingsquellen
ausgewählt. Alle übrigen direkt im Verzeichnis liegenden CSV-Dateien werden
als Testquellen vorgesehen.

Unterverzeichnisse werden nicht automatisch durchsucht.

Die gemeinsame Dateiauswahl befindet sich in:

```text
src/modules/neuronal_networks/data/sources.py
```

### Prüfungen und Zusammenführung

Alle verwendeten Dateien müssen kompatible Metadaten besitzen.
Fehlende, ungültige oder inkompatible Metadaten führen zum Abbruch mit
Angabe der betroffenen Datei.

Die Trainingsquellen werden vor dem Validierungssplit zusammengeführt.
Danach erfolgt eine deterministische Aufteilung auf Maschinenebene:

- Validierung: `int(Anzahl_Maschinen * 0.2)`
- Training: die verbleibenden Maschinen

Insgesamt sind mindestens fünf vollständige Trainingsmaschinen erforderlich.

Die Testquellen werden separat zusammengeführt.

Mehrfach vorhandene Maschinen innerhalb einer Gruppe und Überschneidungen
zwischen Training, Validierung und Test werden abgelehnt.

Teilkennfelder verschiedener Dateien werden nicht zu einem vollständigen
Maschinenkennfeld zusammengesetzt. Für die verwendeten Maschinen werden
vollständige Kennfelder auf dem Referenzraster benötigt.

### Normalisierung

Die Ausgangsskalierung wird ausschließlich aus dem Trainingsanteil bestimmt.
Validierungs- und Testdaten werden mit denselben Werten skaliert.

Bei Verwendung bereits trainierter Autoencoder werden die Daten auf deren
gespeicherte Ausgangsskalierung umgestellt. Die CNN-Sammlung bringt dafür
Achsen, Skalierungswerte und Datenherkunft mit.

## 7. Architektur­optimierung

Beispiel für ein direktes MLP-Modell mit zwei Trainingsdateien:

```powershell
python -m src.executable_files.main_optimize `
    --csv "training_01.csv" "training_02.csv" `
    --network-type MLP `
    --trials 100 `
    --workers 4 `
    --max_layer 5 `
    --max_neuron 500 `
    --unit_step 10
```

Die Dateinamen sind durch vorhandene Dateien zu ersetzen.

Für eine CNN-Autoencoder-Optimierung wird `--network-type CNN` verwendet.
Für ein Kombimodell wird eine MLP-Optimierung mit einer bereits trainierten
CNN-Sammlung über `--autoencoders` gestartet.

### Trial-Budget und Fortsetzung

`--trials` gilt pro Worker und Ausgabekanal.

Bei 100 Trials und vier Workern beträgt das Zielbudget 400 Trials je Kanal.

Bereits abgeschlossene Trials einer kompatiblen gespeicherten Study werden
auf das Zielbudget angerechnet. Vollständig bearbeitete Kanäle müssen nicht
erneut optimiert werden.

Die Fortsetzung setzt eine kompatible gespeicherte Experimentkonfiguration
und einen verfügbaren Study-Speicher voraus.

Nach erfolgreicher Optimierung und finalem Training werden das trainierte
Modell, die Auswertung und die Raw-Architektur gespeichert.

## 8. Raw-Modelle und eigenständiges Training

### Direktes MLP-Raw-Modell

`RawModel.json` enthält die ausgewählte Architektur.
MLP-Gewichte und gelernte Normalisierungswerte sind darin nicht gespeichert.

Beim späteren Training werden neue MLP-Gewichte initialisiert.
Die Skalierung wird aus den neuen Trainingsdaten bestimmt.

### Reine Autoencoder-Architektur

Die Raw-Datei beschreibt die CNN-Architekturen.
Beim späteren Training werden neue Autoencoder erzeugt und trainiert.

### Kombi-Raw-Modell

Das Kombi-Raw-Modell besteht aus zwei zusammengehörigen Dateien:

```text
RawModel.json
RawAutoencoders_<Kennung>.pt
```

Die JSON-Datei enthält die MLP-Architekturen und einen Dateinamen samt Hash
für den zugehörigen CNN-Checkpoint.

Der Checkpoint enthält die bei der Optimierung verwendeten trainierten
Autoencoder einschließlich Achsen, Skalierung und Datenherkunft.

Beide Dateien müssen gemeinsam verschoben werden.

Beim erneuten Kombi-Training werden ausschließlich die MLPs neu initialisiert
und trainiert. Die Autoencoder bleiben eingefroren.

Testmaschinen dürfen nicht bereits zur CNN-Vortrainierung oder deren
Modellauswahl verwendet worden sein.

### Training starten

```powershell
python -m src.executable_files.main_train `
    --raw-model "data/trained_nn/Combi_model/DEIN_LAUF/RawModel.json" `
    --csv "training_01.csv" "training_02.csv" `
    --epochs 2000 `
    --patience 50 `
    --learning-rate 0.001 `
    --weight-decay 0.0 `
    --seed 42
```

Modellpfad und Dateinamen müssen durch vorhandene Dateien ersetzt werden.

Eine über CLI angegebene Trainingsdateiliste ersetzt die Liste aus den
Einstellungen. Mehrere `--csv`-Angaben sind ebenfalls möglich.

Mit `--no-reports` entfallen Plots und PDF-Bericht.
Modell und `evaluation.pt` werden weiterhin gespeichert.

## 9. Ergebnisse und Logging

| Speicherort | Inhalt |
|---|---|
| `data/MCAD_Results/` | Simulations-CSV-Dateien mit Metadaten |
| `data/Training_data/` | Trainings- und Testquellen |
| `data/trained_nn/Reference_model/` | Direkte MLP-Surrogate |
| `data/trained_nn/Combi_model/` | Kombinierte MLP-/CNN-Surrogate |
| `data/trained_nn/AutoencoderCollections/` | Trainierte CNN-Sammlungen |
| `data/distributed_worker/` | Persistente Worker-Auftragszustände |
| `logs/` | Laufbezogene Logdateien |

Jeder gespeicherte Modelllauf erhält einen eigenen Ergebnisordner.

`evaluation.pt` enthält Vorhersagen, Referenzwerte, Maschinen-IDs und
Bewertungskennzahlen für die vorhandenen Datensätze.

Die Architektur­optimierung erzeugt zusätzlich den Raw-Export.
Das eigenständige Training speichert das daraus trainierte Modell und
dessen Auswertung.

INFO-Meldungen erscheinen in der Konsole.
Die Logdatei enthält zusätzlich DEBUG-Meldungen.
Trainingszwischenstände werden zeitlich begrenzt protokolliert.

Die GUI zeigt Fortschritt, vergangene Zeit und eine geschätzte Restzeit.
Beim eigenständigen Training dienen abgeschlossene Kanäle als Arbeitseinheit.
Vor dem ersten abgeschlossenen Kanal liegt noch keine belastbare Schätzung vor.

Unterschiedliche Netzgrößen und Early Stopping können die Dauer je Kanal
verändern.

## 10. Modulstruktur

| Package | Verantwortung |
|---|---|
| `src/modules/application` | CLI-Abläufe und Ergebnisexport |
| `src/modules/data_management` | CSV, Metadaten, Hashes und Rasterabgleich |
| `src/modules/neuronal_networks/data` | Dateiauswahl, Tensoraufbau, Normalisierung und Aufteilung |
| `src/modules/neuronal_networks/models` | Modellklassen und Architekturbeschreibungen |
| `src/modules/neuronal_networks/optimization` | Optuna, Trial-Budgets und Study-Fortsetzung |
| `src/modules/neuronal_networks/training` | Kanaltraining und Trainingspipelines |
| `src/modules/neuronal_networks/model_data_io` | Trainierte Modelle und Raw-Modelle speichern und laden |
| `src/modules/neuronal_networks/evaluation` | Bewertungskennzahlen und Auswertungsexport |
| `src/modules/simulation/execution` | Ausführungsschnittstellen und lokale Simulation |
| `src/modules/simulation/distributed/client` | Netzwerkzugriff des Hauptrechners |
| `src/modules/simulation/distributed/server` | Worker-Server und Auftragsverwaltung |
| `src/modules/simulation/results` | Ergebnisverarbeitung und Wiederverwendung |
| `src/modules/integrations/motorcad` | MotorCAD-Anbindung und Instanzverwaltung |
| `src/modules/runtime` | Ereignisse, Abbruch, Prozesse und Zeitabschätzung |
| `src/modules/gui` | Benutzeroberfläche |

## 11. Qualitätsprüfung

Numerische Threads vor dem Testlauf begrenzen:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
```

Ruff und Formatierung prüfen:

```powershell
python -m ruff check src tests --select E4,E7,E9,F,I
python -m ruff format --check src tests
```

Vollständigen Testlauf starten:

```powershell
python -m pytest -q -W error
```

`-W error` behandelt Python-Warnungen als Fehler.

CLI-Einstiegspunkte prüfen:

```powershell
python -m src.executable_files.main_train --help
python -m src.executable_files.main_optimize --help
```

### Bestätigter Prüfstand

Der zuletzt gemeldete vollständige Windows-Testlauf bestand mit:

```text
255 passed
```

Ruff-Prüfung und Formatprüfung waren erfolgreich.
Laut anschließender Inspektion bestehen keine normalen Warnungen mehr.
Weak Warnings wurden nicht als Bereinigungsziel behandelt.

Die automatischen Tests verwenden eine SDK-Testgrenze und starten weder
MotorCAD noch ein echtes GUI-Fenster. Kleine neuronale Trainingsläufe werden
mit synthetischen Daten tatsächlich ausgeführt.

Reale MotorCAD-Läufe, VPN-Verbindungen und systematische Laufzeit- und
Arbeitsspeichermessungen müssen gesondert geprüft werden.

## 12. Weiterführende Dokumentation

- [Arbeitsablauf](docs/WORKFLOW_DE.md)
- [Dateien und Speicherorte](docs/DATEIEN_UND_SPEICHERORTE.md)
- [Tests](docs/TESTS_DE.md)