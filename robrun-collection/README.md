# ROB RUN Collection Helper — image cache prototype

This prototype synchronizes item metadata and icon images from MetaForge into a local cache for later offline image matching.

## Data source and attribution

- Catalog API: `https://metaforge.app/api/rob-run/items`
- Icon URL pattern: `https://static.metaforge.app/rob-run/items/{icon}.webp`
- The API's `icon` value is used as the filename identifier; item slugs and names are not used to construct file paths.
- MetaForge requires clients to cache API responses, identify their project with a User-Agent, and provide visible attribution to `metaforge.app`. The eventual app UI must show that credit, not only this developer README.
- MetaForge notes that game assets belong to their respective rights holders. Confirm permission for local caching and redistribution before shipping these image files with a public build. This prototype does not bundle or commit the downloaded cache.

## Run

Use Python 3.10 or later. Image synchronization uses only the standard library. The classifier requires OpenCV and threadpoolctl; install dependencies from `requirements.txt`.

```text
python sync_images.py
```

The first run downloads the API catalog and each unique icon in it. The default cache is `cache/metaforge-rob-run/`; it contains `catalog.json`, `manifest.json`, and `items/*.webp`. The cache is ignored by Git.

Subsequent runs:

- Reuse the catalog for 24 hours, then revalidate it with ETag/Last-Modified headers when available.
- Check cached images at most once per 7 days unless a new icon appears or `--force` is used.
- Use conditional image requests when cached validators are available. `304 Not Modified` keeps the local image untouched.
- Hash downloaded WebP bytes and replace an image atomically only if its content changed.

To revalidate now, run `python sync_images.py --force`. To choose another cache directory, use `python sync_images.py --cache-dir /path/to/cache`.

If using a MetaForge API key, either set `METAFORGE_API_KEY` in the environment or put the key alone on one line in a local `api.txt` beside `sync_images.py`. The `api.txt` file is Git-ignored; on Linux/macOS, restrict it to your user with `chmod 600 api.txt`. Environment-variable configuration takes precedence. The script reads but never creates, prints, or logs the key. Treat a key shared in chat as exposed and rotate it. The anonymous API limit documented by MetaForge is 20 requests per minute; this script makes one catalog request per refresh and serially checks image files.

## Inventory matching prototype

`classifier.py` is the first recognition pass. It compares transparent cached item icons against candidate rectangles inside a **known 6-column × 9-row inventory grid**, using the item footprint from the catalog. It works offline after the cache is populated and reports confidence plus close-match ambiguity. It does not yet locate the inventory grid automatically, detect an unknown UI scale, or recognize non-item/empty slots with certainty. The grid rectangle must currently be supplied as pixel coordinates (`X,Y,WIDTH,HEIGHT`) in the screenshot.

The matcher normalizes the known grid once, then performs batched masked grayscale correlation on candidate cells. Prepared feature banks are cached for repeated screenshots, and BLAS threads are limited to avoid oversubscription. In a local warm-run benchmark, classification took about 25–30 ms per 6×9 screenshot; feature preparation happens once when loading the catalog. Compared with the earlier 5.9-second prototype scan, that's over 200× faster in the measured run (the benchmark images differed in size, so treat this as an indicative comparison, not a universal guarantee). It is independently implemented, not copied from the reference detector. Recognition accuracy still needs validation across actual screenshots and UI scales; the speed optimization does not establish correctness.

The classifier CLI accepts a screenshot and a manually selected grid rectangle, then prints JSON matches. Synthetic tests exercise matching without requiring the cached dataset; real screenshots are not included.

`highlight_collections.py` writes a PNG copy with cyan boxes around recognized collection ingredients. It deliberately omits ambiguous or low-confidence matches (default minimum confidence 0.93), so an empty overlay means the matcher did not find any candidates it trusts. Recipe slugs are stored in `data/collections.json`, transcribed from the [MetaForge collections page](https://metaforge.app/rob-run/collections); update that local data after patches.

## Safety boundaries

- Network destinations are pinned to `metaforge.app` and `static.metaforge.app` over HTTPS; cross-host redirects are rejected.
- Item icon names are validated before URL and filename construction.
- Catalog and image responses have fixed maximum sizes; image data must have a WebP container signature.
- Cache writes use temporary files and atomic replacement. A failed or invalid response leaves the prior image intact.
- The script does not read screenshots, access the game process, or modify source files outside the selected cache directory.
- Old cached icons are retained rather than deleted automatically.

This is the image synchronization layer only; it does not yet include screenshot analysis or a graphical interface.
