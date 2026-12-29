# ManKas — Version 1.0.0

**Prepare raw data for machine learning — clean, validate, visualise and export.**

ManKas is a desktop data-preparation application designed to take datasets from raw input to machine-learning-ready outputs. It combines data inspection, cleaning, preprocessing, quality checks, visualisation and algorithm exploration in one guided workflow.

> **Application version:** `1.0.0`  
> **Repository:** [Keshava-369/ManKes](https://github.com/Keshava-369/ManKes)  
> **Application branding:** ManKas (the repository slug is ManKes).

## Features

- **Dataset loading:** work with common tabular formats including CSV, TSV, TXT, Excel, ODS, JSON, JSON Lines, XML, SQLite, Parquet, Feather, GZ and ZIP.
- **Data cleaning and preprocessing:** inspect and prepare data through a guided pipeline.
- **Data quality checks:** review missing or unusual values, duplicates, conflicting rows, doubtful labels, class balance and train/test drift.
- **Visualisation:** inspect dataset properties and preparation results with charts.
- **Algorithm exploration:** browse machine-learning algorithms and review task-appropriate options.
- **Exportable outputs:** export prepared datasets, training scripts/notebooks, preprocessing recipes, change logs and HTML quality reports.
- **Media workflows:** project modules also include image, audio and video dataset preparation.
- **Optional AI assistance:** configure your own compatible provider/API key (BYOK); AI assistance is optional.

The workflow is organised as:

`Data → Algorithm → Filter → AI repair → Preprocess → Recheck → Visualise → Suggest & export`

## Download

Windows installers and other packaged builds should be published under [GitHub Releases](https://github.com/Keshava-369/ManKes/releases).

The source repository is available now. A release installer is not included in the Git repository; check the Releases page for published builds.

## Run from source

### Requirements

- Python 3.10–3.12 (see build scripts for the supported range).
- Git.
- The dependencies listed in `requirements.txt`.

### Setup

```bash
git clone https://github.com/Keshava-369/ManKes.git
cd ManKes
python -m venv .venv
```

Activate the virtual environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies and start the application:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

For additional algorithm libraries, see `requirements-algorithms.txt` and `requirements-torch.txt`. GPU acceleration depends on compatible hardware, drivers and installed packages.

## Build

Build scripts are provided for Windows, macOS and Linux:

| Platform | Build command |
|---|---|
| Windows | `build.bat` |
| Windows (lite) | `build.bat lite` |
| Windows (DirectML) | `build.bat directml` |
| macOS / Linux | `./build.sh` |
| macOS / Linux (lite) | `./build.sh lite` |

Build on the operating system you intend to package for. Read the script comments and `tools/build.py` before selecting GPU-specific options.

## Project structure

```text
ManKes/
├── algorithms/              # Algorithm registry and implementations
├── app/
│   ├── ai/                   # Optional AI planning/client integration
│   ├── engine/               # Data cleaning, preparation and quality engine
│   └── web/                  # Application interface, styles and assets
├── tests/                    # Automated tests and test-data helpers
├── tools/                    # Build tooling
├── .github/workflows/        # GitHub Actions workflows
├── main.py                   # Application entry point
├── build.bat                 # Windows build script
├── build.sh                  # macOS/Linux build script
├── requirements.txt
├── requirements-algorithms.txt
├── requirements-directml.txt
└── requirements-torch.txt
```

## Version

The application version is maintained in:

```python
# app/__init__.py
__version__ = "1.0.0"
```

The repository also contains a `VERSION` file with the current release number.

## Tests and project notes

The repository includes tests for the engine, algorithms, device selection, UI and cancellation workflows. Some tests require optional packages or external tools. Install the relevant dependencies before running them.

Examples:

```bash
python tests/test_engine.py
python tests/test_v3.py
python tests/test_algorithms.py
python tests/test_device.py
```

See these project notes for implementation and testing details:

- [Change notes](CHANGES.md)
- [Algorithm test results](ALGORITHM_TESTS.md)
- [Real-data test results](REAL_DATA_RESULTS.md)

A passing quality score does not prove that data is true, representative, unbiased or suitable for every model. Review audit outputs and flagged rows before training. GPU backends and optional libraries may not have been tested on every hardware configuration.

## Privacy

ManKas is designed to run locally. Optional AI integrations can send information to the provider configured by the user. Review the provider and privacy settings before enabling AI, and do not submit confidential data unless you are authorised to do so.

## Contributing

Contributions, bug reports and suggestions are welcome.

1. Fork the repository.
2. Create a branch for your change.
3. Make a focused change and add/update tests where appropriate.
4. Run the relevant tests.
5. Open a pull request with a clear description and test notes.

Do not commit API keys, credentials, private datasets, temporary files or generated build folders.

## License and attribution

This repository uses the **MIT License**. See [LICENSE](LICENSE) for the complete terms.

The source was originally published in [dadimanohar/mankas](https://github.com/dadimanohar/mankas) under the MIT License. The original MIT copyright and permission notice is retained in this repository. This repository is a separately maintained copy; see the upstream project for its original history.

---

**ManKas 1.0.0 — Better data preparation for better machine learning.**
