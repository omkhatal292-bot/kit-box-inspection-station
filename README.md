# Kit Box Inspection Station — Source Preview

Python source for a camera-based kit inspection station with desktop and web entry points, YOLO training, live model evaluation, inspection result handling, and label/lamp integration.

**This is an incomplete source release, not a runnable application.** The uploaded files import modules and assets that were not supplied. Installing packages alone will not resolve these missing project files.

## Included

- station.py: desktop station and inspection orchestration
- web_station.py: HTTP dashboard server integration
- train.py: YOLO dataset checks and training
- test_training.py: interactive live camera evaluation (not a unit test)
- config.example.json: sanitized demonstration configuration
- Windows launch/install scripts and supplied requirements

## Missing dependencies

| Folder | Required contents |
|---|---|
| core/ | config, camera, detector, inspector, box_type, printer, barcode, settings_window, storage, tower_lamp, trigger |
| web/ | dashboard HTML, scripts, styling; original logo not supplied |
| recipes/ | inspection recipes with quantities, model class maps and pocket positions |
| models/ | authorized trained weights matching the recipes |
| tools/ | find_camera.py and other referenced utility scripts |
| dataset/ | authorized annotations and images for training |
| arduino/ | firmware if using the original tower-lamp integration |

Do not substitute unrelated models or fabricated recipes and expect meaningful inspection results.

## Confidentiality changes

Removed the engineer password, company branding, site paths, network addresses, original product identifiers, learned variant signatures, saved focus file and original production notes/results. Product identifiers in source are consistently anonymized as KIT_A and KIT_B. The example config uses loopback addresses and disables image storage.

The original README contained installation-specific quantities, measurements and performance claims; it has been replaced. No original logos, images, records or model binaries are included.

Engineering access in the supplied desktop code now requires a nonempty ENGINEER_PASSWORD environment variable. There is no configured fallback password. This is a local UI gate, not HTTP authentication. The missing core/settings modules cannot be reviewed yet.

## Completing the project

1. Restore and separately sanitize the missing source folders.
2. Review recipes/model class mappings to match the anonymized names, or keep original deployment identifiers private.
3. Install dependencies in a virtual environment. The supplied INSTALL.bat targets a particular CUDA build; its GPU compatibility has not been verified. Requirements are not a reproducible lockfile.
4. Copy config.example.json to config.json and configure your own camera and peripherals locally.
5. Set ENGINEER_PASSWORD in the environment before running. Keep it out of repository files and shared terminal captures.
6. Run RUN_STATION.bat for the web entry point, or RUN_STATION_CLASSIC.bat for desktop, only after restoring dependencies.

The public config uses localhost, file-mode printing, no automatic print, disabled tower lamp and no image storage. Hardware calibration must be supplied and validated locally.

## Training

With an authorized YOLO-format dataset and dependencies installed:

```text
python train.py --data dataset/data.yaml --check
python train.py --data dataset/data.yaml
```

Training creates local artifacts and absolute-path metadata excluded by .gitignore. The script derives recipe information from annotations; validate it against your intended inspection criteria.

## Validation

This package has Python syntax, JSON parsing and targeted confidentiality scans. Full imports, training, model accuracy, camera operation, printing and alarm outputs have not been tested. The historical performance figures were not retained as verified results.

## Publishing

Suggested repository: kit-box-inspection-station.
Upload the extracted contents with .gitignore and config.example.json. Keep config.json, datasets, learned recipes, weights and inspection records private unless separately reviewed for publication.

No project license is assigned. Confirm publication rights and third-party software/model terms before redistribution.
