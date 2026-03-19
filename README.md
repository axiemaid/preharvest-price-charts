# Pre-Harvest Price Charts

Per-plant sparkline price history overlaid on seedling camera captures. Reads price data from [preharvest-price-predictor](../preharvest-price-predictor/) and raw images from [seedling-tracker](../seedling-tracker/).

## How It Works

1. Reads `price_log.csv` from the price predictor
2. Filters out nighttime captures (0 crop value)
3. For each daytime capture, draws a sparkline chart in every grid cell showing that plant's price history up to that point
4. All charts use the same Y-axis scale (global max) for easy comparison at a glance

## Usage

```bash
# Prerequisites: run these first
cd ../seedling-tracker && python3 analyze.py
cd ../preharvest-price-predictor && python3 predict.py

# Generate charts
cd ../preharvest-price-charts
python3 chart.py              # latest only
python3 chart.py --all        # all captures
python3 chart.py --reprocess  # redo everything
```

Output: `output/{timestamp}_chart.jpg`

## Config

| Key | Default | Description |
|-----|---------|-------------|
| `seedling_tracker_dir` | `../seedling-tracker` | Path to tracker |
| `price_predictor_dir` | `../preharvest-price-predictor` | Path to predictor |
| `chart_line_color` | `[0, 255, 0]` | BGR sparkline color |
| `chart_bg_alpha` | `0.6` | Chart background darkness (0-1) |
| `skip_zero_crops` | `true` | Skip nighttime (zero value) captures |
