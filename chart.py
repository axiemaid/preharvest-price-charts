#!/usr/bin/env python3
"""
Pre-Harvest Price Charts
========================

Overlays per-plant sparkline price history on each grid cell.
Reads price_log.csv from preharvest-price-predictor and raw images
from seedling-tracker.

Usage:
    python3 chart.py                          # Chart latest capture
    python3 chart.py --all                    # Chart all captures
    python3 chart.py --reprocess              # Redo all
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

# ==================== CONFIG ====================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(SCRIPT_DIR, "config.json")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
STATE_FILE = os.path.join(OUTPUT_DIR, ".state.json")


def load_config():
    with open(CONFIG_FILE) as f:
        return json.load(f)


def ensure_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"processed": []}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


# ==================== DATA LOADING ====================

def load_price_history(csv_path, skip_zero=True):
    """
    Load price_log.csv into per-plant time series.

    Returns:
        timestamps: sorted list of timestamp strings (daytime only if skip_zero)
        history: {cell_id: [price_sats, ...]} aligned with timestamps
    """
    # First pass: group by timestamp
    by_ts = defaultdict(dict)  # {ts: {cell_id: price}}
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = row["timestamp"]
            cid = int(row["cell_id"])
            price = int(row["price_sats"])
            by_ts[ts][cid] = price

    # Filter out zero-crop timestamps (lights off)
    timestamps = []
    for ts in sorted(by_ts.keys()):
        total = sum(by_ts[ts].values())
        if skip_zero and total == 0:
            continue
        timestamps.append(ts)

    # Build per-cell series
    all_ids = set()
    for ts in timestamps:
        all_ids.update(by_ts[ts].keys())

    history = {}
    for cid in sorted(all_ids):
        history[cid] = [by_ts[ts].get(cid, 0) for ts in timestamps]

    return timestamps, history


def get_grid_params(config):
    """Import grid params from seedling tracker's analyze.py."""
    tracker_dir = os.path.normpath(
        os.path.join(SCRIPT_DIR, config["seedling_tracker_dir"])
    )
    analyze_path = os.path.join(tracker_dir, "analyze.py")

    grid_rows, grid_cols = 4, 6
    col_bounds = None
    row_bounds = None

    with open(analyze_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("GRID_ROWS"):
                grid_rows = int(line.split("=")[1].strip())
            elif line.startswith("GRID_COLS"):
                grid_cols = int(line.split("=")[1].strip())
            elif line.startswith("CUSTOM_COL_BOUNDS") and "None" not in line:
                col_bounds = json.loads(line.split("=", 1)[1].strip())
            elif line.startswith("CUSTOM_ROW_BOUNDS") and "None" not in line:
                row_bounds = json.loads(line.split("=", 1)[1].strip())

    return grid_rows, grid_cols, col_bounds, row_bounds


def compute_bounds(img_h, img_w, grid_rows, grid_cols, col_bounds, row_bounds):
    if col_bounds is None:
        col_bounds = [round(c * img_w / grid_cols) for c in range(grid_cols + 1)]
    if row_bounds is None:
        row_bounds = [round(r * img_h / grid_rows) for r in range(grid_rows + 1)]
    return col_bounds, row_bounds


def find_image(ts_str, images_dir):
    for ext in [".jpg", ".jpeg", ".png"]:
        path = os.path.join(images_dir, ts_str + ext)
        if os.path.exists(path):
            return path
    ts_short = ts_str[:16]
    for f in os.listdir(images_dir):
        if f.startswith(ts_short) and f.lower().endswith((".jpg", ".jpeg", ".png")):
            return os.path.join(images_dir, f)
    return None


def segment_green(img):
    """HSV green segmentation + specular highlight recovery."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([25, 30, 100]), np.array([80, 255, 255]))
    # Recover specular highlights adjacent to green pixels
    highlight_mask = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 40, 255]))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    green_zone = cv2.dilate(mask, dilate_kernel, iterations=2)
    recovered = cv2.bitwise_and(highlight_mask, green_zone)
    mask = cv2.bitwise_or(mask, recovered)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


# ==================== DRAWING ====================

def _pick_y_interval(global_max):
    """Choose a nice round interval for Y-axis ticks."""
    if global_max <= 0:
        return 10000
    # Aim for 3-5 ticks
    raw = global_max / 4
    # Round to nearest nice number
    for nice in [5000, 10000, 25000, 50000, 100000, 250000, 500000]:
        if raw <= nice:
            return nice
    return 100000


def draw_sparkline(img, x1, y1, x2, y2, values, total_points, global_max, config):
    """
    Draw a sparkline chart with scale markers in a cell region.

    Args:
        img: image to draw on (modified in place)
        x1, y1, x2, y2: cell bounds
        values: list of price values up to current timestamp
        total_points: total number of timestamps (for fixed X-axis)
        global_max: max price across all cells for uniform Y scale
        config: chart config
    """
    if global_max <= 0:
        return

    cw = x2 - x1
    ch = y2 - y1

    # Chart area with padding
    pad_left = 30  # room for Y-axis labels
    pad_right = 6
    pad_top = 22   # room for price label
    pad_bot = 18   # room for plant number

    cx1 = x1 + pad_left
    cy1 = y1 + pad_top
    cx2 = x2 - pad_right
    cy2 = y2 - pad_bot

    chart_w = cx2 - cx1
    chart_h = cy2 - cy1

    if chart_w < 10 or chart_h < 10:
        return

    # Dark semi-transparent background
    bg_alpha = config.get("chart_bg_alpha", 0.6)
    overlay = img.copy()
    cv2.rectangle(overlay, (x1 + 1, y1 + 1), (x2 - 1, y2 - 1), (0, 0, 0), -1)
    cv2.addWeighted(overlay, bg_alpha, img, 1 - bg_alpha, 0, img)

    tick_color = (60, 60, 60)
    label_color = (140, 140, 140)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.25
    line_color = tuple(config.get("chart_line_color", [0, 255, 0]))

    # --- Y-axis ticks ---
    y_interval = _pick_y_interval(global_max)
    y_val = 0
    while y_val <= global_max:
        py = cy2 - int((y_val / global_max) * chart_h)
        py = max(cy1, min(cy2, py))
        # Horizontal grid line
        cv2.line(img, (cx1, py), (cx2, py), tick_color, 1)
        # Label
        if y_val >= 1000:
            label = f"{y_val // 1000}k"
        else:
            label = str(y_val)
        cv2.putText(img, label, (x1 + 2, py + 3), font, font_scale, label_color, 1)
        y_val += y_interval

    # --- X-axis: fixed width for total_points ---
    # Vertical tick every N points (aim for ~3-5 ticks)
    if total_points > 1:
        x_tick_interval = max(1, total_points // 4)
        for i in range(0, total_points, x_tick_interval):
            px = cx1 + int(i * chart_w / (total_points - 1))
            cv2.line(img, (px, cy1), (px, cy2), tick_color, 1)

    # --- Chart border ---
    cv2.rectangle(img, (cx1, cy1), (cx2, cy2), tick_color, 1)

    # --- Data line ---
    if not values:
        return

    points = []
    n_total = max(total_points, 1)
    for i, v in enumerate(values):
        if n_total > 1:
            px = cx1 + int(i * chart_w / (n_total - 1))
        else:
            px = (cx1 + cx2) // 2
        py = cy2 - int((v / global_max) * chart_h)
        py = max(cy1, min(cy2, py))
        points.append((px, py))

    if len(points) == 1:
        cv2.circle(img, points[0], 3, line_color, -1)
    else:
        for i in range(len(points) - 1):
            cv2.line(img, points[i], points[i + 1], line_color, 2, cv2.LINE_AA)
        cv2.circle(img, points[-1], 3, line_color, -1)


def draw_chart_overlay(img, mask, col_bounds, row_bounds, grid_rows, grid_cols,
                       timestamps, history, ts_idx, config):
    """
    Draw full chart overlay on image.

    Args:
        img: raw BGR image
        mask: green pixel mask
        col_bounds, row_bounds: grid boundaries
        grid_rows, grid_cols: grid dimensions
        timestamps: list of daytime timestamps
        history: {cell_id: [prices...]}
        ts_idx: index into timestamps for "current" frame
        config: chart config
    """
    out = img.copy()
    h, w = out.shape[:2]

    # Green overlay
    overlay = np.zeros_like(out)
    overlay[mask > 0] = (0, 220, 0)
    out = cv2.addWeighted(out, 0.7, overlay, 0.3, 0)

    # Global max across ALL history for uniform scale
    global_max = 0
    for cid, prices in history.items():
        if prices:
            global_max = max(global_max, max(prices))

    # Draw sparklines per cell
    for r in range(grid_rows):
        for c in range(grid_cols):
            cid = r * grid_cols + c + 1
            x1 = col_bounds[c]
            x2 = col_bounds[c + 1]
            y1 = row_bounds[r]
            y2 = row_bounds[r + 1]

            # Values up to current timestamp
            cell_prices = history.get(cid, [])
            values = cell_prices[:ts_idx + 1]

            draw_sparkline(out, x1, y1, x2, y2, values, len(timestamps), global_max, config)

            # Current price
            current_price = values[-1] if values else 0

            # Plant number — bottom-left
            cv2.putText(out, f"#{cid}",
                        (x1 + 6, y2 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            # Price — upper-right
            price_str = _format_sats(current_price)
            text_size = cv2.getTextSize(price_str, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
            tx = x2 - text_size[0] - 6
            ty = y1 + 18
            color = (0, 255, 255) if current_price > 0 else (100, 100, 100)
            cv2.putText(out, price_str,
                        (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # Grid lines (on top of charts)
    for x in col_bounds:
        cv2.line(out, (x, 0), (x, h), (80, 80, 80), 1)
    for y in row_bounds:
        cv2.line(out, (0, y), (w, y), (80, 80, 80), 1)

    # Summary bar
    total = sum(history.get(cid, [0] * (ts_idx + 1))[ts_idx]
                for cid in range(1, grid_rows * grid_cols + 1)
                if ts_idx < len(history.get(cid, [])))
    ts_str = timestamps[ts_idx] if ts_idx < len(timestamps) else "?"
    cv2.rectangle(out, (0, 0), (w, 28), (0, 0, 0), -1)
    cv2.putText(out, f"Crop value: {_format_sats(total)} | {ts_str}",
                (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    return out


def _format_sats(sats):
    if sats >= 1000:
        return f"{sats:,} sats"
    return f"{sats} sats"


# ==================== MAIN ====================

def process_timestamp(ts_idx, timestamps, history, config, images_dir, grid_params):
    grid_rows, grid_cols, custom_cols, custom_rows = grid_params
    ts_str = timestamps[ts_idx]

    img_path = find_image(ts_str, images_dir)
    if img_path is None:
        print(f"  {ts_str} | SKIP — no image")
        return False

    img = cv2.imread(img_path)
    if img is None:
        print(f"  {ts_str} | SKIP — can't load")
        return False

    h, w = img.shape[:2]
    col_bounds, row_bounds = compute_bounds(h, w, grid_rows, grid_cols, custom_cols, custom_rows)
    mask = segment_green(img)

    out = draw_chart_overlay(img, mask, col_bounds, row_bounds, grid_rows, grid_cols,
                             timestamps, history, ts_idx, config)

    out_path = os.path.join(OUTPUT_DIR, f"{ts_str}_chart.jpg")
    cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 90])

    print(f"  {ts_str} | {ts_idx + 1}/{len(timestamps)} data points")
    return True


def main():
    parser = argparse.ArgumentParser(description="Pre-Harvest Price Charts")
    parser.add_argument("--all", action="store_true", help="Chart all captures")
    parser.add_argument("--reprocess", action="store_true", help="Redo all")
    args = parser.parse_args()

    config = load_config()
    ensure_dirs()

    predictor_dir = os.path.normpath(
        os.path.join(SCRIPT_DIR, config["price_predictor_dir"])
    )
    tracker_dir = os.path.normpath(
        os.path.join(SCRIPT_DIR, config["seedling_tracker_dir"])
    )

    price_csv = os.path.join(predictor_dir, "output", "price_log.csv")
    images_dir = os.path.join(tracker_dir, "images")

    if not os.path.exists(price_csv):
        print(f"ERROR: No price data at {price_csv}")
        print("Run preharvest-price-predictor predict.py first.")
        sys.exit(1)

    skip_zero = config.get("skip_zero_crops", True)
    timestamps, history = load_price_history(price_csv, skip_zero=skip_zero)
    grid_params = get_grid_params(config)

    if not timestamps:
        print("No daytime captures with price data.")
        return

    state = load_state()
    if args.reprocess:
        state = {"processed": []}

    if args.all or args.reprocess:
        to_process = list(range(len(timestamps)))
    else:
        # Only new timestamps
        to_process = [i for i, ts in enumerate(timestamps)
                      if ts not in state["processed"]]

    if not to_process:
        print("Nothing new. Use --all or --reprocess.")
        return

    print(f"Charting {len(to_process)} capture(s) ({len(timestamps)} total data points)...\n")

    for idx in to_process:
        ok = process_timestamp(idx, timestamps, history, config, images_dir, grid_params)
        if ok:
            state["processed"].append(timestamps[idx])

    save_state(state)
    print(f"\nDone. Output in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
