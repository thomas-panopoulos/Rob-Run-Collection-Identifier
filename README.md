# ROB RUN Collection Identifier

A local screenshot scanner for **ROB RUN**. It watches your Steam screenshots, identifies inventory items in storage and the bag, and shows which collection recipes those items contribute to.

## Features

- Automatically watches the Steam screenshot folder for new F12 screenshots.
- Detects inventory grids and identifies items using locally cached item icons.
- Shows matching collections and highlights the detected items in the screenshot.
- Supports dragging in an image or selecting one manually.
- Optional Auto-Recycle moves analyzed Steam screenshots to the Windows Recycle Bin.
- Runs locally in your browser; the web server binds to `127.0.0.1`.

## Requirements

- Windows 10 or 11.
- Python 3.10 or newer (64-bit recommended).
- ROB RUN and Steam, if you want automatic screenshot monitoring.

## Setup

Open PowerShell in the repository directory, then:

```powershell
cd robrun-collection

# Create and activate a virtual environment
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install Python dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Download the item catalog and icon cache (required before first launch)
python sync_images.py
```

If PowerShell blocks virtual-environment activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

The first icon sync needs an internet connection. The catalog and icons are stored under `robrun-collection/cache/metaforge-rob-run/`; this cache is local and ignored by Git. Later syncs reuse cached data and only revalidate it periodically. To force a refresh:

```powershell
python sync_images.py --force
```

## Run the app

From the `robrun-collection` directory, with the virtual environment active:

```powershell
python app.py
```

The app starts at [http://127.0.0.1:8765](http://127.0.0.1:8765) and normally opens your browser automatically. Keep the terminal window open while using it. Press **Ctrl+C** in that window to stop the server.

### Using the scanner

1. Launch ROB RUN through Steam.
2. Leave the scanner running.
3. Press **F12** in-game to take a Steam screenshot. The scanner should detect the new screenshot and analyze it automatically.
4. Use **Steam Folder…** if your Steam screenshot folder was not detected or you want to choose a different folder.
5. Use **Open Image** or drag an image into the preview to scan a screenshot manually.
6. Use **Re-scan** to analyze the latest screenshot again.

### Auto-Recycle

Auto-Recycle is off by default. When enabled, screenshots that are successfully analyzed by the automatic Steam-folder watcher are moved to the Windows Recycle Bin. It does not apply to images opened manually. Disable it if you want to keep every screenshot.

## Configuration

You can pass options when starting the app:

```powershell
# Use a specific Steam screenshot folder
python app.py --folder "C:\path\to\Steam\userdata\<user-id>\760\remote\<app-id>\screenshots"

# Use a different local port
python app.py --port 8766

# Start without automatically opening a browser
python app.py --no-browser
```

You can combine these options. The app binds to localhost only; it is not intended to be exposed to your network.

Inference uses a shared CPU thread pool. Set `ROB_RUN_WORKERS` before launching to cap its size (for example, `$env:ROB_RUN_WORKERS = "4"` in PowerShell). Set it to `1` to run matching sequentially. The default uses the available CPU count, capped at 16 workers.

## Build a standalone Windows executable

First complete the setup above, including `python sync_images.py`, so the item cache exists. Then run:

```powershell
.\build.bat
```

The script creates `dist\RobRunCollections.exe`. Run the executable from the `dist` directory or move it together with its bundled data as a single file. The catalog and cached icons are included in the build.

## Troubleshooting

- **"No usable item templates were found. Run sync_images.py first."** Run `python sync_images.py` from `robrun-collection`, then restart the app.
- **No Steam screenshot folder found:** Click **Steam Folder…** and select the folder containing the game's Steam screenshots. You can still scan images manually with **Open Image**.
- **The first sync fails:** Check your internet connection and try `python sync_images.py --force` later. The sync utility uses the public item catalog and icon endpoints; an API key is optional.
- **Python or pip is not recognized:** Install Python 3.10+ and ensure the Python launcher is available, then reopen PowerShell.
- **Port already in use:** Start with another port, for example `python app.py --port 8766`.

## Tests

From `robrun-collection`, with dependencies installed:

```powershell
python -m unittest discover -s tests -v
```

## Data sources

The item catalog and icon cache are synchronized from the public ROB RUN item data endpoints provided by [MetaForge](https://metaforge.app/rob-run). Collection recipes are maintained locally in `data/collections.json` using the published collection list. Game updates may change item names, icons, sizes, or recipes, so refresh the cache and review the recipe data after major patches.

This project is an independent implementation. ROB RUN and its game assets remain the property of their respective rights holders.
