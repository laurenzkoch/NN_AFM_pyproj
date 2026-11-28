# Automatische Tests und Prüfnachweise

Die Tests prüfen die Datenaufbereitung, Simulationssteuerung, Modellarchitekturen,
das Training, die Optuna-Optimierung und den Export. Sie verwenden synthetische
CSV-Dateien und Tensoren. Motor-CAD und die grafische Oberfläche werden an den
jeweiligen Testgrenzen ersetzt oder gesperrt.

Der bestätigte Prüflauf vom **18.11.2026** umfasst **264 bestandene Tests**.
Die konkreten Befehle und Ergebnisse stehen in
[Abschnitt 8](#8-prüfnachweis-führen).

- [README](../README.md)
- [Workflow für Simulation, Optimierung und Training](WORKFLOW_DE.md)
- [Dateiformate und Speicherorte](DATEIEN_UND_SPEICHERORTE.md)

## 1. Ausführung

Die Befehle im Projektstamm ausführen:

```powershell
conda activate Env_NN_AFM
Set-Location "D:\Python_Projects\NN_AFM_pyproj"

python -m pytest -q -W error
```

`-q` reduziert die Ausgabe. `-W error` behandelt Python-Warnungen während
des Testlaufs als Fehler. `pytest.ini` legt `tests` als Suchverzeichnis fest
und aktiviert die Prüfung auf registrierte Marker.

Nur Testfälle sammeln:

```powershell
python -m pytest --collect-only -q
```

Beim Sammeln werden `conftest.py` und die Testmodule bereits importiert.
Parametrisierte Tests erscheinen als mehrere Testfälle. Die Laufzeit und
die Anzahl der Testfälle hängen vom Quellstand und der Umgebung ab.

Falls beim Start mehrerer CPU-Worker OpenBLAS-Speicherfehler auftreten,
können die numerischen Bibliotheken für diese PowerShell-Sitzung auf je
einen Thread begrenzt werden:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"

python -m pytest -q -W error
```

## 2. Testmatrix

Die Tabelle gruppiert die wichtigsten Prüfungen. Die vollständige Liste
der Testfälle liefert `pytest --collect-only`.

| Bereich                                | Testdateien unter `tests/`                                                                                                                                                                    | Prüfinhalte                                                                                                                                               |
|----------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------|
| CSV und Metadaten                      | `test_metadata.py`, `test_metadata_migration.py`, `test_optimization_sources.py`                                                                                                              | Metadaten und Fingerprints, Migration, Auswahl und Zusammenführung von Trainingsdateien, Kompatibilität der Datenquellen                                  |
| Geometrie und Kennfeld                 | `test_lambda_geometry.py`, `test_machine_generator.py`, `test_axis_alignment.py`, `test_reference_csv.py`, `test_reference_run.py`                                                            | Geometrieumrechnung, Rasterzuordnung, Drehzahlreferenz und Kennfeldaufbereitung                                                                           |
| Daten und Metriken                     | `test_data_and_metrics.py`                                                                                                                                                                    | Trennung der Maschinen, Zielskalierung anhand der Trainingsdaten sowie MSE und R²                                                                         |
| Referenzmodell (Kennfeld)              | `test_models.py`                                                                                                                                                                              | Kanalmodelle, Training, Checkpoint laden und speichern, Vorhersage und Auswertung                                                                         |
| Referenzmodell (punktweise)            | `test_pointwise_reference.py`                                                                                                                                                                 | Zuordnung von Betriebspunkten zu Zielwerten, gewichteter Validierungs-Loss, getrennte Studies und erneutes Laden von Checkpoint und Raw-Modell            |
| Autoencodercollection und Kombimodell  | `test_autoencoder_collection.py`, `test_raw_models.py`                                                                                                                                        | CNN-Rekonstruktion, eingefrorene CNN-Gewichte beim MLP-Training sowie Herkunft und Speicherung der verwendeten Autoencoder                                |
| Training aus Raw-Modellen              | `test_standalone_training.py`                                                                                                                                                                 | CSV-Auswahl, Training aus gespeicherter Architektur, Fortschritt und Export mit ersetzter Benutzeroberfläche                                              |
| Optimierung und Wiederaufnahme         | `test_optuna_worker.py`, `test_trial_budget.py`, `test_study_resume.py`                                                                                                                       | Worker und Journals, verbleibendes Trial-Budget und Vergleich gespeicherter Experimentkonfigurationen                                                     |
| Simulation und Ergebniscache           | `test_simulation_control.py`, `test_simulation_reference.py`, `test_result_cache.py`, `test_mcad_error_handling.py`, `test_mcad_recycling.py`                                                 | Referenz- und Lastaufträge, Ergebniswiederverwendung, Fehlerbehandlung und Recycling nach 500 Lastpunkten pro Instanz                                     |
| Verteilte Ausführung                   | `test_network_capacity.py`, `test_simulation_run_id.py`, `test_run_session.py`, `test_run_lease.py`, `test_run_cancellation.py`, `test_worker_watchdog.py`, `test_controller_cancellation.py` | Kapazität, Zuordnung von Tasks zu Läufen, Heartbeat, Watchdog und Abbruch                                                                                 |
| Prozessschutz, Fortschritt und Logging | `test_worker_job.py`, `test_cancellation.py`, `test_pipeline_ui.py`, `test_progress_timing.py`, `test_logging.py`                                                                             | Prozessbereinigung, Abbruchsignale, Schnittstelle zur GUI, Restzeitschätzung und Worker-Logs                                                              |

### Auswertungsexport

`test_models.py`, `test_autoencoder_collection.py` und
`test_pointwise_reference.py` prüfen die modellbezogene Auswertung. Dazu gehören
die vorhandenen Datensplits, die Bindung an die Modelldatei und die Rückrechnung
der Vorhersagen in physikalische Einheiten.

Beim punktweisen Referenzmodell wird zusätzlich geprüft, ob ein analytisch
vorgegebenes Signal beim Export an der richtigen Kennfeldachse erscheint.
Die exportierten Kennfelder haben dieselbe Achsenreihenfolge wie die
Motor-CAD-Referenzdaten. Details zu `evaluation.pt` stehen in der
[Dateireferenz](DATEIEN_UND_SPEICHERORTE.md).

## 3. Gezielte Testläufe

```powershell
# Punktmodell und Loss-Funktionen
python -m pytest -q -W error tests/test_pointwise_reference.py tests/test_training_losses.py

# Training aus Raw-Modellen
python -m pytest -q -W error tests/test_raw_models.py tests/test_standalone_training.py

# Optuna-Worker und Wiederaufnahme
python -m pytest -q -W error tests/test_optuna_worker.py tests/test_trial_budget.py tests/test_study_resume.py

# Beim ersten Fehler stoppen und Details anzeigen
python -m pytest -x -vv
```

| Marker       | Bedeutung                                                                         |
|--------------|-----------------------------------------------------------------------------------|
| `training`   | Kleine CPU-Trainings mit synthetischen Daten, einschließlich kurzer Optuna-Trials |
| `subprocess` | Markierte Tests mit einem echten Python-Unterprozess                              |

```powershell
python -m pytest -m training -q
python -m pytest -m subprocess -q
```

Die Marker dienen der Auswahl. Prozessstarts sind auch in Tests möglich, die
über andere Marker oder eine plattformspezifische Auswahl erfasst werden.
Der Windows-Prozessschutztest wird auf anderen Betriebssystemen übersprungen.

## 4. Testisolation und Ressourcen

`tests/conftest.py` stellt die Fixtures bereit und schützt die Testsitzung
vor versehentlichen Starts von Motor-CAD und Tk. Tests mit Dateiausgabe
verwenden temporäre Verzeichnisse. Die Standalone-Trainingstests leiten
Daten-, Modell- und Logpfade in die Testumgebung um.

Einige Tests starten echte Python-Prozesse für Training, Logging oder
Prozessschutz. Fehler beim Import numerischer Bibliotheken, bei DLLs oder
beim Prozessstart sollten getrennt von fachlichen Testfehlern untersucht werden.

Die Skripte unter `tests/manual/` werden bewusst separat gestartet.
Darunter sind Prüfungen, die eine echte Motor-CAD-Installation oder
erreichbare Netzwerk-Worker voraussetzen.

## 5. Quellcodeprüfung mit Ruff

Zum Anwenden der sicheren automatischen Korrekturen und der Formatierung:

```powershell
python -m ruff check . --fix
python -m ruff format .
```

Zum anschließenden Prüfen:

```powershell
python -m ruff check .
python -m ruff format --check .
python -m pytest -q -W error
```

Der Punkt verwendet den gesamten Projektstamm als Eingabe. Ruff berücksichtigt
die Projektkonfiguration und deren Ausschlüsse. Absichtlich breite
Exception-Behandlung ist an einzelnen Stellen mit `# noqa: BLE001`
gekennzeichnet. Dort werden Fehler an Futures übergeben, als Taskfehler
gespeichert oder für die Bereinigung mehrerer Prozesse gesammelt.

Die Optuna-Experimentkonfiguration enthält Hashes ausgewählter
Quellcodedateien. Änderungen an diesen Dateien, einschließlich reiner
Formatierung, können die Wiederaufnahme einer älteren Study verhindern.

## 6. Aussagegrenzen

Die Tests belegen das erwartete Verhalten der geprüften Fälle. Sie messen
keine Modellgüte auf realen, unabhängigen Maschinen und keine Laufzeit oder
Speichernutzung unter Produktionslast.

Insbesondere erfordern die tatsächliche Motor-CAD-Ausführung, das Verhalten
über mehrere Rechner und die visuelle Darstellung der GUI eigene Prüfläufe.
Für das punktweise Referenzmodell liegt ein manuell erzeugter PDF-Bericht
mit der erwarteten Modellüberschrift vor. Dieser Bericht dokumentiert
den Export dieses Laufs.

## 7. Manuelle Integrationsprüfungen

Für Änderungen an Simulation, Training oder Export sind je nach Umfang
folgende Prüfläufe sinnvoll:

1. Eine kleine lokale Simulation mit gültiger Motor-CAD-Lizenz starten
   und CSV sowie Sidecar prüfen.
2. Eine verteilte Simulation mit lokalen und entfernten Workern ausführen.
   Die Aufgabenverteilung, private Modelldateien und die Ergebnisübernahme
   durch den Hauptrechner kontrollieren.
3. Eine Instanz über mehr als 500 Lastpunkte verwenden und den Neustart
   dieser Instanz im Log prüfen. Beim kontrollierten Abbruch prüfen, ob
   die beteiligten Motor-CAD-Instanzen schließen.
4. Einen kurzen Optimierungslauf mit einem Trial pro Kanal ausführen.
   Anschließend Checkpoint, `RawModel.json`, `evaluation.pt` und
   PDF-Bericht prüfen.
5. Ein punktweises `RawModel.json` mit `main_train.py` laden und neu
   trainieren. Der Export soll unter
   `data/trained_nn/Reference_model_pointwise/` liegen.
6. Im Report Training in Blau und Test in Orange, MAE und MARE sowie den Mindestnenner 1e-4 prüfen. Beide PDFs müssen im Modellordner unter result_plots liegen.

## 8. Prüfnachweis führen

### Bestätigter Prüflauf vom 18.11.2026

Der Lauf wurde unter Windows in der Umgebung `Env_NN_AFM` ausgeführt.

| Aufruf                            | Ergebnis                                          |
|-----------------------------------|---------------------------------------------------|
| `python -m ruff format .`         | 6 Dateien neu formatiert, 192 Dateien unverändert |
| `python -m ruff check . --fix`    | Alle Checks bestanden                             |
| `python -m ruff format --check .` | 198 Dateien bereits formatiert                    |
| `python -m pytest -q -W error`    | **264 Tests bestanden in 13,37 s**                |

Für weitere Prüfläufe Datum, Commit oder Quellstand, Betriebssystem,
Python-Umgebung, exakte Befehle und Ergebnisse festhalten. Bei manuellen
Integrationsprüfungen zusätzlich die verwendeten Daten, die Worker-Zahl
sowie die zugehörigen Logs und Ausgabeordner angeben.

Optional lässt sich das Testergebnis als JUnit-XML speichern:

```powershell
New-Item -ItemType Directory -Force .\test-results | Out-Null
python -m pytest -q -W error --junitxml=.\test-results\pytest.xml
```