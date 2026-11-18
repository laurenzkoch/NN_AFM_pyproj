# NN_AFM

NN_AFM erzeugt mit Ansys Motor-CAD elektromechanische Kennfelder für
Axialflussmaschinen. Aus den Simulationsergebnissen lassen sich neuronale
Ersatzmodelle trainieren, mit Optuna optimieren und auf unabhängigen Maschinen
bewerten. Die Simulation kann lokal oder über Worker auf mehreren Rechnern
laufen.

## 1. Modellvarianten

| Modell und Berichtstitel | Eingang | Ausgang je Kanal | Ordner unter `data/trained_nn/` |
|---|---|---|---|
| **Referenzmodell (Kennfeld)** | 14 Geometriegrößen | Vollständiges Kennfeld | `Reference_model` |
| **Referenzmodell (punktweise)** | 14 Geometriegrößen und 3 Betriebsgrößen | Ein Wert pro Betriebspunkt | `Reference_model_pointwise` |
| **Kombimodell** | 14 Geometriegrößen | MLP-Ausgabe im latenten Raum, anschließend Kennfeld über einen festen CNN-Decoder | `Combi_model` |
| **Autoencodercollection** | Simuliertes Kennfeld | Rekonstruiertes Kennfeld | `AutoencoderCollections` |

Die 14 Geometriegrößen sind die normierte Luftspaltlänge, der normierte
Statorinnendurchmesser und zwölf Lambdawerte. Das punktweise Referenzmodell
verwendet zusätzlich die normierte Drehzahl \(n/n_\mathrm{base}\) sowie
die q- und d-Stromdichte in A/mm². Es nutzt ein eigenes MLP je Kanal.
Der Eingang jedes MLP hat 17 Werte und der Ausgang ist skalar.
Für Auswertung und Berichte werden die einzelnen Vorhersagen auf dem
Auswertungsraster wieder zu Kennfeldern zusammengesetzt.

Die neuronalen Netze verwenden sechs Ausgangskanäle:

| CSV-Spalte | Ausgangsgröße |
|---|---|
| `ShaftTorque` | Drehmoment |
| `SystemEfficiency` | Systemwirkungsgrad |
| `BMean_AirGap` | Mittlere Luftspaltflussdichte |
| `ConductorLoss` | Wicklungsverluste |
| `StatorIronLoss_Total` | Statoreisenverluste |
| `RotorIronLoss_Total` | Rotoreisenverluste |

`MagnetLoss` bleibt Bestandteil der Simulations-CSV. Die Spalte wird
nicht als Ausgangskanal der neuronalen Netze verwendet.

## 2. Umgebung einrichten

Im Projektstamm ausführen:

```powershell
conda env create -f environment.yml
conda activate Env_NN_AFM
```

Auf Rechnern, die Simulationen ausführen, wird zusätzlich eine
funktionsfähige Ansys-Motor-CAD-Installation mit Lizenz benötigt.
Die Pfade zur Motor-CAD-EXE und zur `.mot`-Basisdatei stehen in
`src/config/config_paths.py`. Prüfe sie auf dem Hauptrechner und auf
jedem Rechner, der als Simulationsworker eingesetzt wird.

Für den Start aus PyCharm wähle den Interpreter aus `Env_NN_AFM`, setze
das Arbeitsverzeichnis auf den Projektstamm und stelle sicher, dass der
Projektstamm im Python-Suchpfad liegt. Für Optimierung und Training
lassen sich die Vorgaben direkt im jeweiligen Startskript bearbeiten.

| Aufgabe | Startskript | Konfiguration |
|---|---|---|
| Simulation | `src/executable_files/main_mcad_sim.py` | `SimulationSettings(...)` im Startskript |
| Netzwerk-Worker | `src/executable_files/main_sim_worker.py` | CLI-Argumente für Host, Port, Workerzahl und Datenbank |
| Architektur optimieren | `src/executable_files/main_optimize.py` | `OptimizationSettings(...)` und `TrainingSettings(...)` im Startskript |
| Raw-Modell trainieren | `src/executable_files/main_train.py` | `RAW_MODEL_PATH`, `TRAINING_CSVS` und `TrainingSettings(...)` |
| Berichte neu erzeugen | `src/executable_files/main_plot_results.py` | `MODEL_FOLDER` im Startskript |

## 3. Simulation ausführen

### Lokal

```powershell
python -m src.executable_files.main_mcad_sim --local --workers 4
```

Die gewünschte Anzahl lokaler Prozesse kann auch über `local_workers`
in `SimulationSettings(...)` festgelegt werden. Für einen lokalen
Direktstart aus PyCharm setze `worker_urls=()`.

Der Hauptprozess erzeugt Geometrien und Betriebspunkte, gibt Aufträge an
die Simulationsprozesse und schreibt Ergebnisse in die CSV. Motor-CAD-
Instanzen werden nach 500 bearbeiteten Lastpunkten pro Instanz vor dem
nächsten Lastauftrag neu gestartet.

### Über Netzwerk-Worker

Der Hauptrechner verbindet sich per HTTP oder HTTPS mit den konfigurierten
Worker-Adressen. Er verteilt die Aufträge und fragt deren Ergebnisse ab.
Auch der Hauptrechner kann einen eigenen Worker betreiben.

Setze `NN_AFM_WORKER_TOKEN` in der Umgebung des Hauptprozesses und aller
Worker auf denselben vorhandenen Wert mit mindestens 32 Zeichen.
Bei einem Start aus PyCharm setze die Variable in der jeweiligen
Run-Konfiguration. Ein in einer separaten PowerShell gesetzter Wert wird
von einer bereits gestarteten PyCharm-Instanz nicht automatisch übernommen.

Beispiel für einen Worker auf dem Hauptrechner:

```powershell
python -m src.executable_files.main_sim_worker `
    --host 127.0.0.1 `
    --port 8001 `
    --workers 4 `
    --database "data/distributed_worker/main_worker.sqlite3"
```

Beispiel für einen Worker auf einem zweiten Rechner:

```powershell
python -m src.executable_files.main_sim_worker `
    --port 8000 `
    --workers 4 `
    --database "data/distributed_worker/remote_worker.sqlite3"
```

`--workers` legt die Zahl der Simulationsprozesse **auf dem jeweiligen
Rechner** fest. Jeder gleichzeitig laufende Worker-Server auf demselben
Rechner braucht eine eigene Datenbankdatei. Die Worker müssen für den
Hauptrechner erreichbar sein und dieselbe kompatible Simulationskonfiguration
verwenden.

Ersetze `WORKER-HOST` durch den erreichbaren Hostnamen oder die IP-Adresse
des zweiten Rechners. Prüfe beide Worker vom Hauptrechner aus:

```powershell
python -m src.executable_files.main_mcad_sim `
    --worker-url "http://127.0.0.1:8001" `
    --worker-url "http://WORKER-HOST:8000" `
    --check-workers
```

Für den Start der Simulation verwende denselben Aufruf ohne
`--check-workers`. Für den Start über PyCharm kannst du beide URLs
in `worker_urls` eintragen. Die Anzahl der Simulationsplätze wird
von den Worker-Servern gemeldet.

Der Hauptrechner hält den Netzwerklauf über regelmäßige Heartbeats aktiv.
Beim Abbruch fordert er die Worker zum Beenden des Laufs auf. Prüfe
nach einem verteilten Abbruch die Worker-Logs und den Status der
Motor-CAD-Prozesse. Ein Worker kann danach einen Neustart verlangen.

## 4. Daten für Training und Test vorbereiten

1. Lege die gewünschten CSV-Dateien mit ihren zugehörigen `.csv.meta.json`-
   Dateien in `data/Training_data/` ab.
2. Gib die **Dateinamen** der Trainingsquellen an, ohne den Verzeichnispfad.
   Bei mehreren Dateien werden deren Maschinen zusammengeführt.
3. Das Projekt teilt die zusammengeführten Trainingsquellen nach Maschinen
   in Training und Validierung auf. Die Validierung erhält 20 % der
   Maschinen, abgerundet auf ganze Maschinen.
4. Die übrigen CSV-Dateien im Verzeichnis sind Kandidaten für den
   unabhängigen Test. Die Prüfung berücksichtigt die Kompatibilität der
   Metadaten und mögliche Überschneidungen zwischen Datensplits.

Die Datenaufbereitung erwartet vollständige Kennfelder auf einem kompatiblen
Raster. Beim punktweisen Modell erfolgt die Umwandlung in Betriebspunkte
erst nach der Aufteilung nach Maschinen. Die Punkte einer Maschine liegen
damit im selben Datensplit.

Die Zielskalierung für ein neu trainiertes Modell wird anhand der
Trainingsdaten bestimmt. Beim Kombimodell richtet sich die Aufbereitung
nach der gespeicherten Skalierung der festen Autoencoder. Bei der
Kombi-Optimierung werden Testdateien ausgeschlossen, wenn sie Maschinen
enthalten, die bereits beim Training oder bei der Validierung der
verwendeten Autoencoder eingesetzt wurden. Das Log nennt die ausgeschlossenen
Dateien. Bleibt keine unabhängige Testquelle übrig, entfällt der Testsplit.

## 5. Architektur mit Optuna optimieren

In `main_optimize.py` lassen sich Modellvariante, Datenquellen, Suchraum
und Budget unter `SETTINGS = OptimizationSettings(...)` einstellen.

| Variante | `network_type` | `point_batch_size` | `autoencoders` |
|---|---|---|---|
| Referenzmodell (Kennfeld) | `"MLP"` | `None` | `None` |
| Referenzmodell (punktweise) | `"MLP"` | Positive Zahl, z. B. `1024` | `None` |
| Kombimodell | `"MLP"` | `None` | Pfad zur trainierten `AutoencoderCollection.pt` |
| Autoencodercollection | `"CNN"` | `None` | `None` |

Für das Kombimodell gibst du die `.pt`-Datei der Autoencoder-Sammlung an.
Deren Gewichte bleiben bei der MLP-Optimierung und beim finalen Training
eingefroren.

Beispiel für das punktweise Referenzmodell mit zwei Trainingsdateien:

```powershell
python -m src.executable_files.main_optimize `
    --csv "training_01.csv" "training_02.csv" `
    --network-type MLP `
    --point-batch-size 1024 `
    --trials 100 `
    --workers 4 `
    --max_layer 5 `
    --max_neuron 500 `
    --unit_step 10
```

Die Beispieldateinamen müssen durch vorhandene Dateien ersetzt werden.
Für diesen Aufruf muss die effektive Einstellung für `autoencoders`
`None` sein.

`--trials` gilt **pro Worker und Ausgangskanal**. Bei 100 Trials und vier
Workern beträgt das Budget 400 Trials je Kanal. Optuna verwendet TPE.
Mehrere Trials können dieselbe Architektur testen.

Bereits abgeschlossene Trials einer kompatiblen Study werden auf das Budget
angerechnet. Die Wiederaufnahme hängt unter anderem von Daten, Modellvariante,
Trainingskonfiguration und ausgewählten Quellcode-Hashes ab. Nach dem Abschluss
der Suche werden die ausgewählten Architekturen final trainiert.

### Loss-Funktion wählen

Die Einstellung steht in `TrainingSettings(...)`:

```python
loss_function="mse"
```

Alternativ:

```python
loss_function="relative_squared"
```

`mse` ist der Standard. `relative_squared` berechnet den mittleren
quadrierten relativen Fehler. Der Nenner ist der Betrag des physikalischen
Referenzwerts mit einem festen Mindestwert von `1e-6` in der Einheit des
jeweiligen Ausgangskanals.

Beide Startskripte für Optimierung und Training akzeptieren
`--loss-function relative_squared` beziehungsweise `--loss-function mse`.
Der gewählte Validierungs-Loss steuert das Early Stopping und bei der
Optimierung die Rangfolge der Trials. Die Auswertung enthält weiterhin
Vergleichsmetriken wie R² und den MAE in physikalischen Einheiten.

## 6. Ein Raw-Modell eigenständig trainieren

Nach erfolgreicher Optimierung enthält `RawModel.json` die ausgewählte
Architektur. Bei den Referenzmodellen und der Autoencodercollection werden
die zu trainierenden Gewichte beim späteren Start neu initialisiert.

Ein Kombi-Raw-Modell enthält zusätzlich eine Datei `RawAutoencoders_*.pt`.
Diese hält die bei der Optimierung verwendeten trainierten Autoencoder
fest. Wenn du das Raw-Modell verschiebst, halte die JSON-Datei und den
zugehörigen CNN-Checkpoint im selben Ordner.

Beispiel für ein punktweises Raw-Modell:

```powershell
python -m src.executable_files.main_train `
    --raw-model "Reference_model_pointwise/DEIN_LAUF/RawModel.json" `
    --csv "training_01.csv" "training_02.csv" `
    --epochs 2000 `
    --patience 50 `
    --loss-function mse
```

Relative Raw-Modellpfade werden unter `data/trained_nn/` aufgelöst.
Absolute Pfade sind ebenfalls möglich. Für einen direkten Start aus
PyCharm setze `RAW_MODEL_PATH` und `TRAINING_CSVS` in `main_train.py`.
Die Modellvariante wird aus der Raw-Datei erkannt.

Mit `--no-reports` entfallen die Diagramme und der PDF-Bericht. Das
trainierte Modell und `evaluation.pt` werden weiterhin gespeichert.

## 7. Ergebnisse finden

| Artefakt | Speicherort |
|---|---|
| Motor-CAD-Ergebnisse und Metadaten | `data/MCAD_Results/` |
| CSV-Eingaben für Training und Test | `data/Training_data/` |
| Optuna-Journals | `data/optimization/<Study-ID>/study.journal` |
| Trainings- und Auswertungsartefakte | `data/trained_nn/<Modellordner>/<Lauf>/` |
| Einzelplots und PDF-Bericht | `result_plots/` im Modelllauf |
| Anwendungslogs | `logs/` |

Ein Modelllauf enthält je nach Startweg und Variante:

- `SurrogateModel.pt` oder `AutoencoderCollection.pt` mit trainierten Gewichten.
- `RawModel.json` nach der Optimierung. Beim Kombimodell kommt
  `RawAutoencoders_*.pt` hinzu.
- `evaluation.pt` mit Referenzen, Vorhersagen oder Rekonstruktionen und
  Metriken für die vorhandenen Datensplits.
- `result_plots/prediction_report.pdf` sowie Einzelplots, wenn der
  Berichtsexport ausgeführt wurde.

Um die Berichte eines vorhandenen Modelllaufs neu zu erzeugen, setze in
`main_plot_results.py` beispielsweise:

```python
MODEL_FOLDER = "Reference_model_pointwise/DEIN_LAUF"
```

Der Pfad ist relativ zu `data/trained_nn/`. Verwende den Laufordner,
der die Modelldatei und die dazugehörige `evaluation.pt` enthält.

## 8. Quellcode prüfen und Tests ausführen

Im Projektstamm:

```powershell
python -m ruff check . --fix
python -m ruff format .
python -m ruff format --check .
python -m pytest -q -W error
```

Die Tests verwenden synthetische Daten und prüfen unter anderem
Datenaufbereitung, Modelltraining, Checkpoint-Roundtrips, Optuna-Worker,
Abbruch und Simulationssteuerung. Die manuelle Prüfung echter
Motor-CAD-Läufe und der grafischen Oberfläche erfolgt separat.

Der bestätigte Windows-Prüflauf vom **18.11.2026** umfasste
**264 bestandene Tests**. Ruff meldete keine Verstöße und bestätigte
die Formatierung aller 198 geprüften Dateien.

## 9. Weiterführende Dokumentation

- [Arbeitsablauf für Simulation, Optimierung und Training](docs/WORKFLOW_DE.md)
- [Dateiformate, Artefakte und Speicherorte](docs/DATEIEN_UND_SPEICHERORTE.md)
- [Automatische Tests und Prüfnachweise](docs/TESTS_DE.md)