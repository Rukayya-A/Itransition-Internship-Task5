import os
import io
import tempfile

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")  # ensure non-GUI backend for server environments
import matplotlib.pyplot as plt
from flask import Flask, jsonify, send_file, request
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch

app = Flask(__name__)

# -----------------------------
# Load data
# -----------------------------
def load_output(csv_url: str) -> pd.DataFrame:
    df = pd.read_csv(csv_url)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

    meta_cols = ["Date", "Weekday", "DOW factor", "Trend", "Total"]
    mine_cols = [c for c in df.columns if c not in meta_cols]

    return df, mine_cols

# -----------------------------
# Core statistics
# -----------------------------
def core_stats(series: pd.Series):
    clean = series.dropna()
    return {
        "mean": float(clean.mean()),
        "std": float(clean.std(ddof=1)),
        "median": float(clean.median()),
        "iqr": float(clean.quantile(0.75) - clean.quantile(0.25)),
        "q1": float(clean.quantile(0.25)),
        "q3": float(clean.quantile(0.75)),
        "count": int(clean.size)
    }

# -----------------------------
# Anomaly detectors
# -----------------------------
def iqr_outliers(series: pd.Series, k: float = 1.5):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - k*iqr, q3 + k*iqr
    return (series < lower) | (series > upper)

def zscore_outliers(series: pd.Series, z: float = 3.0):
    mu, sd = series.mean(), series.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return pd.Series(False, index=series.index)
    zscores = (series - mu) / sd
    return zscores.abs() > z

def ma_percent_outliers(series: pd.Series, window: int = 3, pct: float = 30.0):
    ma = series.rolling(window=window, min_periods=1).mean()
    delta_pct = ((series - ma).abs() / ma.replace(0, np.nan)) * 100
    return delta_pct > pct

def grubbs_outliers(series: pd.Series, alpha: float = 0.05, max_iter: int = 5):
    s = series.dropna().copy()
    out_idx = []
    for _ in range(max_iter):
        n = len(s)
        if n < 3:
            break
        mu, sd = s.mean(), s.std(ddof=1)
        if sd == 0 or np.isnan(sd):
            break
        diffs = (s - mu).abs()
        idx_max = diffs.idxmax()
        G = diffs.max() / sd
        t = stats.t.ppf(1 - alpha/(2*n), n-2)
        critical = ((n - 1) / np.sqrt(n)) * np.sqrt(t**2 / (n - 2 + t**2))
        if G > critical:
            out_idx.append(idx_max)
            s = s.drop(idx_max)
        else:
            break
    return series.index.isin(out_idx)

# -----------------------------
# Analysis function
# -----------------------------
def analyze_output(output_df: pd.DataFrame, mine_cols: list,
                   iqr_k: float = 1.5, z: float = 3.0,
                   ma_window: int = 3, ma_pct: float = 30.0,
                   grubbs_alpha: float = 0.05, grubbs_iter: int = 5):
    results = {}
    series_map = {m: output_df[m] for m in mine_cols}
    series_map["Total"] = output_df["Total"]

    for name, s in series_map.items():
        stats_ = core_stats(s)
        flags = {
            "iqr": iqr_outliers(s, k=iqr_k),
            "zscore": zscore_outliers(s, z=z),
            "ma_pct": ma_percent_outliers(s, window=ma_window, pct=ma_pct),
            "grubbs": grubbs_outliers(s, alpha=grubbs_alpha, max_iter=grubbs_iter)
        }
        any_outlier = flags["iqr"] | flags["zscore"] | flags["ma_pct"] | flags["grubbs"]
        results[name] = {
            "stats": stats_,
            "flags": {k: v.astype(bool).tolist() for k, v in flags.items()},
            "any_outlier": any_outlier.astype(bool).tolist()
        }
    return results

# -----------------------------
# Flask endpoints
# -----------------------------
CSV_URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vSOyujtR71_0bOQst4BXoyjJLhxo1bkYPcffqm4BqCGmYv5kuoAG-cfw5I6Q4qQxROyfPqu7Vxq0hQL/pub?gid=1455885683&single=true&output=csv"

@app.route("/analyze")
def analyze_endpoint():
    # Query params with defaults
    iqr_k = float(request.args.get("iqr_k", 1.5))
    z = float(request.args.get("z", 3.0))
    ma_window = int(request.args.get("ma_window", 3))
    ma_pct = float(request.args.get("ma_pct", 30.0))
    grubbs_alpha = float(request.args.get("grubbs_alpha", 0.05))
    grubbs_iter = int(request.args.get("grubbs_iter", 5))
    start_date = request.args.get("start_date")
    end_date = request.args.get("end_date")

    output_df, mine_cols = load_output(CSV_URL)

    # Optional date filtering
    if start_date:
        output_df = output_df[output_df["Date"] >= pd.to_datetime(start_date)]
    if end_date:
        output_df = output_df[output_df["Date"] <= pd.to_datetime(end_date)]

    # Analyze with provided parameters
    results = analyze_output(
        output_df, mine_cols,
        iqr_k=iqr_k, z=z,
        ma_window=ma_window, ma_pct=ma_pct,
        grubbs_alpha=grubbs_alpha, grubbs_iter=grubbs_iter
    )

    return jsonify({
        "dates": output_df["Date"].dt.strftime("%Y-%m-%d").tolist(),
        "raw": output_df[mine_cols + ["Total"]].to_dict(orient="list"),
        "results": results,
        "mines": mine_cols + ["Total"],
        "params": {
            "iqr_k": iqr_k, "z": z,
            "ma_window": ma_window, "ma_pct": ma_pct,
            "grubbs_alpha": grubbs_alpha, "grubbs_iter": grubbs_iter,
            "start_date": start_date, "end_date": end_date
        }
    })


def add_page_number(cnv, doc):
    cnv.setFont("Helvetica", 9)
    cnv.drawRightString(7.5 * inch, 0.5 * inch, f"Page {cnv.getPageNumber()}")


@app.route("/report")
def report_endpoint():
    # Parameters
    iqr_k = float(request.args.get("iqr_k", 1.5))
    z = float(request.args.get("z", 3.0))
    ma_window = int(request.args.get("ma_window", 3))
    ma_pct = float(request.args.get("ma_pct", 30.0))
    grubbs_alpha = float(request.args.get("grubbs_alpha", 0.05))
    grubbs_iter = int(request.args.get("grubbs_iter", 5))
    start_date = request.args.get("start_date")
    end_date = request.args.get("end_date")
    chart_type = request.args.get("chartType", "line")       # "line" | "bar" | "stacked"
    trend_degree = int(request.args.get("trendDegree", 1))   # 1..4

    output_df, mine_cols = load_output(CSV_URL)

    # Date filtering
    if start_date:
        output_df = output_df[output_df["Date"] >= pd.to_datetime(start_date)]
    if end_date:
        output_df = output_df[output_df["Date"] <= pd.to_datetime(end_date)]

    # Guard: empty dataset
    if output_df.empty:
        # Return a minimal but valid PDF with a notice
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "report.pdf")
            doc = SimpleDocTemplate(pdf_path, pagesize=letter)
            styles = getSampleStyleSheet()
            story = [
                Paragraph("Mine Output Report", styles["Title"]),
                Spacer(1, 12),
                Paragraph("No data in the selected date range.", styles["Heading2"]),
            ]
            doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
            with open(pdf_path, "rb") as f:
                data = f.read()
            return send_file(io.BytesIO(data), mimetype="application/pdf", as_attachment=True, download_name="report.pdf")

    # Analysis
    results = analyze_output(
        output_df, mine_cols,
        iqr_k=iqr_k, z=z,
        ma_window=ma_window, ma_pct=ma_pct,
        grubbs_alpha=grubbs_alpha, grubbs_iter=grubbs_iter
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        dates = output_df["Date"]
        xnum = np.arange(len(dates))
        chart_map = {}

        # Build charts
        # Stacked chart (only once if selected)
        if chart_type == "stacked":
            fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=120)
            bottoms = np.zeros(len(dates))
            palette = plt.get_cmap("tab20")
            for i, m in enumerate(mine_cols):  # exclude "Total" to avoid double count
                vals = output_df[m].values
                ax.bar(dates, vals, bottom=bottoms, label=m, color=palette(i))
                bottoms += vals

            # Total trendline for context
            total_y = output_df["Total"].values
            if len(total_y) >= trend_degree + 1 and np.all(np.isfinite(total_y)):
                coeffs = np.polyfit(xnum, total_y, trend_degree)
                trend_y = np.polyval(coeffs, xnum)
                ax.plot(dates, trend_y, color="#2ca02c", linestyle="--", linewidth=1.6,
                        label=f"Total trend (deg {trend_degree})")

            ax.set_title("Stacked Output (All Mines)", fontsize=12)
            ax.set_xlabel("Date")
            ax.set_ylabel("Output")
            ax.grid(True, alpha=0.25)
            ax.legend(loc="best", fontsize=9, ncol=2)
            fig.autofmt_xdate()
            fig.tight_layout()

            stacked_path = os.path.join(tmpdir, "stacked_all.png")
            fig.savefig(stacked_path)
            plt.close(fig)
            chart_map["STACKED_ALL"] = stacked_path

        # Per-mine charts for line/bar; for stacked, still include per-mine simple line for context (optional)
        for mine in mine_cols + ["Total"]:
            y = output_df[mine].values
            outlier_mask = np.array(results[mine]["any_outlier"], dtype=bool)

            fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=120)

            if chart_type == "bar":
                ax.bar(dates, y, color="#1f77b4", label=mine)
                if outlier_mask.any():
                    ax.bar(dates[outlier_mask], y[outlier_mask], color="#d62728", label="Outliers")
            else:
                ax.plot(dates, y, color="#1f77b4", linewidth=1.8, label=mine)
                if outlier_mask.any():
                    ax.scatter(dates[outlier_mask], y[outlier_mask], color="#d62728", s=40, label="Outliers", zorder=3)

            # Polynomial trendline
            if len(y) >= trend_degree + 1 and np.all(np.isfinite(y)):
                coeffs = np.polyfit(xnum, y, trend_degree)
                trend_y = np.polyval(coeffs, xnum)
                ax.plot(dates, trend_y, color="#2ca02c", linestyle="--", linewidth=1.6,
                        label=f"Trendline (deg {trend_degree})")

            ax.set_title(f"{mine} Output", fontsize=12)
            ax.set_xlabel("Date")
            ax.set_ylabel("Output")
            ax.grid(True, alpha=0.25)
            ax.legend(loc="best", fontsize=9)
            fig.autofmt_xdate()
            fig.tight_layout()

            chart_path = os.path.join(tmpdir, f"{mine.replace(' ', '_')}.png")
            fig.savefig(chart_path)
            plt.close(fig)
            chart_map[mine] = chart_path

        # Build PDF
        pdf_path = os.path.join(tmpdir, "report.pdf")
        doc = SimpleDocTemplate(pdf_path, pagesize=letter)
        styles = getSampleStyleSheet()
        story = []

        # Cover page
        story.append(Paragraph("Mine Output Report", styles["Title"]))
        story.append(Spacer(1, 12))
        story.append(Paragraph(f"Date range: {start_date or 'All'} to {end_date or 'All'}", styles["Heading2"]))
        story.append(Spacer(1, 12))

        params_table = Table([
            ["IQR k", iqr_k],
            ["Z-score threshold", z],
            ["MA window", ma_window],
            ["MA % threshold", ma_pct],
            ["Grubbs alpha", grubbs_alpha],
            ["Grubbs iterations", grubbs_iter],
            ["Chart type", chart_type],
            ["Trendline degree", trend_degree],
        ])
        params_table.setStyle(TableStyle([
            ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#f0f0f0")),
            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
            ("ALIGN", (0,0), (-1,-1), "CENTER"),
        ]))
        story.append(params_table)
        story.append(Spacer(1, 20))

        # Per-mine sections with spikes/drops
        for mine in mine_cols + ["Total"]:
            stats_ = results[mine]["stats"]

            story.append(Paragraph(mine, styles["Heading2"]))
            stats_table = Table([
                ["Mean daily output", f"{stats_['mean']:.2f}"],
                ["Standard deviation", f"{stats_['std']:.2f}"],
                ["Median", f"{stats_['median']:.2f}"],
                ["Interquartile range", f"{stats_['iqr']:.2f}"],
            ])
            stats_table.setStyle(TableStyle([
                ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
                ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#f9f9f9")),
                ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
                ("ALIGN", (0,0), (-1,-1), "CENTER"),
            ]))
            story.append(stats_table)
            story.append(Spacer(1, 10))

            # Chart image: use stacked chart for Total if selected, else per-mine chart
            if chart_type == "stacked" and mine == "Total" and "STACKED_ALL" in chart_map:
                story.append(Image(chart_map["STACKED_ALL"], width=420, height=280))
            else:
                story.append(Image(chart_map[mine], width=420, height=280))
            story.append(Spacer(1, 10))

            # Spikes/drops classification using moving average baseline (fallback to median)
            spikes, drops = [], []
            ma_series = output_df[mine].rolling(window=ma_window, min_periods=1).mean()
            for idx, date_str in enumerate(output_df["Date"].dt.strftime("%Y-%m-%d")):
                if results[mine]["any_outlier"][idx]:
                    val = float(output_df[mine].iloc[idx])
                    baseline_raw = ma_series.iloc[idx]
                    baseline = float(baseline_raw) if np.isfinite(baseline_raw) else stats_["median"]
                    if val >= baseline:
                        spikes.append([date_str, f"{val:.2f}"])
                    else:
                        drops.append([date_str, f"{val:.2f}"])

            if spikes:
                story.append(Paragraph("Detected spikes", styles["Heading3"]))
                spike_table = Table([["Date", "Output"]] + spikes)
                spike_table.setStyle(TableStyle([
                    ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
                    ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#f0f0f0")),
                    ("ALIGN", (0,0), (-1,-1), "CENTER"),
                ]))
                story.append(spike_table)
                story.append(Spacer(1, 12))

            if drops:
                story.append(Paragraph("Detected drops", styles["Heading3"]))
                drop_table = Table([["Date", "Output"]] + drops)
                drop_table.setStyle(TableStyle([
                    ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
                    ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#f0f0f0")),
                    ("ALIGN", (0,0), (-1,-1), "CENTER"),
                ]))
                story.append(drop_table)
                story.append(Spacer(1, 12))

        # Build with page numbers
        doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)

        # Stream PDF
        with open(pdf_path, "rb") as f:
            data = f.read()
        return send_file(
            io.BytesIO(data),
            mimetype="application/pdf",
            as_attachment=True,
            download_name="report.pdf"
        )



# -----------------------------
# New dashboard route
# -----------------------------
@app.route("/")
def dashboard():
    return send_file("dashboard.html")

# -----------------------------
# Run server
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
