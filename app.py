"""
County Health Financing Analytics - Flask app
Upload a CSV/XLSX -> ML models run automatically -> query, chart, forecast and run what-if scenarios.
Run:  pip install -r requirements.txt  &&  python app.py   ->  http://127.0.0.1:5000
"""
import os
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import train_test_split, cross_val_predict, cross_val_score, StratifiedKFold
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(BASE, "data", "kenya_county_health_financing_synthetic.csv")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload limit

# ---- column conventions (edit these if your dataset uses other names) -----------------------------
TARGET_REG = "uhc_service_coverage_index"      # continuous outcome to model
TARGET_CLF = "budget_execution_risk"           # 0/1 flag (derived automatically if missing)
OUTCOME_COLS = ["fully_immunized_pct", "skilled_birth_attendance_pct", "anc4_coverage_pct",
                "hiv_art_coverage_pct", "under5_mortality_per_1000"]
CLF_LEAK_COLS = ["absorption_rate_pct", "development_absorption_pct", "pending_bills_pct_of_health_budget"]
CLUSTER_COLS = ["health_budget_per_capita_kes", "health_share_of_budget_pct", "absorption_rate_pct",
                "out_of_pocket_share_pct", "sha_enrolment_pct", "donor_funding_share_pct",
                "poverty_rate_pct", "doctors_per_100k", "uhc_service_coverage_index"]
LEVERS = ["health_share_of_budget_pct", "health_budget_per_capita_kes", "sha_enrolment_pct",
          "out_of_pocket_share_pct", "doctors_per_100k", "nurses_per_100k", "commodity_stockout_rate_pct",
          "dhis2_reporting_rate_pct", "donor_funding_share_pct", "own_source_revenue_kes_m"]

STATE = {"df": None, "filename": None, "results": {}, "reg": None, "ridge": None, "clf": None,
         "reg_feats": [], "clf_feats": []}


# ---- data preparation --------------------------------------------------------------------------
def prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in ("county", "fiscal_year") if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}. "
                         f"Your file needs at least 'county' and 'fiscal_year' (e.g. 2022/23).")
    df["county"] = df["county"].astype(str).str.strip()
    df["fiscal_year"] = df["fiscal_year"].astype(str).str.strip()
    df["year_num"] = df["fiscal_year"].str.extract(r"(\d{4})")[0].astype(float)
    if df["year_num"].isna().all():
        raise ValueError("Could not read years from 'fiscal_year'. Use formats like 2022/23 or 2023.")
    for c in df.columns:
        if c in ("county", "region", "fiscal_year"):
            continue
        if df[c].dtype == object:
            conv = pd.to_numeric(df[c], errors="coerce")
            if conv.notna().mean() > 0.9:
                df[c] = conv
    if TARGET_CLF not in df.columns and "absorption_rate_pct" in df.columns:
        risk = df["absorption_rate_pct"] < 75
        if "pending_bills_pct_of_health_budget" in df.columns:
            risk = risk | (df["pending_bills_pct_of_health_budget"] > 18)
        df[TARGET_CLF] = risk.astype(int)
    return df


def numeric_cols(df):
    return list(df.select_dtypes(include=np.number).columns)


def rnd(v, n=3):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), n)


def year_labels(df):
    return dict(zip(df["year_num"], df["fiscal_year"]))


# ---- model training ----------------------------------------------------------------------------
def train_all(df: pd.DataFrame):
    res, warnings = {}, []
    STATE.update({"reg": None, "ridge": None, "clf": None, "reg_feats": [], "clf_feats": []})
    df["predicted_uhc"] = np.nan
    df["uhc_residual"] = np.nan
    df["risk_prob"] = np.nan
    df["cluster"] = np.nan
    num = numeric_cols(df)
    skip_common = {"predicted_uhc", "uhc_residual", "risk_prob", "cluster", "efficiency_score"}

    # 1) Regression: what drives the UHC coverage index? (financing & input drivers only - no outcome leakage)
    if TARGET_REG in df.columns and df[TARGET_REG].notna().sum() >= 30:
        feats = [c for c in num if c not in set(OUTCOME_COLS) | skip_common | {TARGET_REG, TARGET_CLF}
                 and df[c].notna().any()]
        d = df[df[TARGET_REG].notna()]
        X, y = d[feats], d[TARGET_REG]
        rf = make_pipeline(SimpleImputer(strategy="median"),
                           RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1))
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
        rf.fit(Xtr, ytr)
        pred_te = rf.predict(Xte)
        oof = cross_val_predict(rf, X, y, cv=5)
        rf.fit(X, y)
        ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
        ridge.fit(X, y)
        df.loc[d.index, "predicted_uhc"] = oof
        df.loc[d.index, "uhc_residual"] = y - oof
        imp = sorted(zip(feats, rf[-1].feature_importances_), key=lambda t: -t[1])[:12]
        idx = np.random.default_rng(1).permutation(len(y))[:400]
        res["regression"] = {
            "target": TARGET_REG, "n": int(len(y)), "n_features": len(feats),
            "r2_holdout": rnd(r2_score(yte, pred_te)), "mae_holdout": rnd(mean_absolute_error(yte, pred_te)),
            "r2_cv": rnd(r2_score(y, oof)),
            "importance": [{"feature": f, "importance": rnd(v, 4)} for f, v in imp],
            "scatter": [{"x": rnd(y.values[i], 2), "y": rnd(oof[i], 2)} for i in idx],
        }
        STATE.update({"reg": rf, "ridge": ridge, "reg_feats": feats})
    else:
        warnings.append(f"Regression skipped: need numeric column '{TARGET_REG}' with at least 30 values.")

    # 2) Classification: which county-years are at risk of poor budget execution?
    if TARGET_CLF in df.columns and df[TARGET_CLF].notna().sum() >= 30:
        d = df[df[TARGET_CLF].notna()]
        y = d[TARGET_CLF].astype(int)
        if y.value_counts().min() >= 5:
            feats = [c for c in num if c not in set(CLF_LEAK_COLS) | skip_common | {TARGET_CLF}
                     and df[c].notna().any()]
            X = d[feats]
            clf = make_pipeline(SimpleImputer(strategy="median"),
                                RandomForestClassifier(n_estimators=250, min_samples_leaf=2,
                                                       class_weight="balanced", random_state=42, n_jobs=-1))
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            clf.fit(Xtr, ytr)
            proba = clf.predict_proba(Xte)[:, 1]
            skf = StratifiedKFold(5, shuffle=True, random_state=42)
            oof = cross_val_predict(clf, X, y, cv=skf, method="predict_proba")[:, 1]
            clf.fit(X, y)
            df.loc[d.index, "risk_prob"] = oof
            imp = sorted(zip(feats, clf[-1].feature_importances_), key=lambda t: -t[1])[:12]
            res["classification"] = {
                "target": TARGET_CLF, "n": int(len(y)), "positive_rate": rnd(y.mean()),
                "accuracy_holdout": rnd(accuracy_score(yte, proba > 0.5)),
                "auc_holdout": rnd(roc_auc_score(yte, proba)),
                "auc_cv": rnd(roc_auc_score(y, oof)),
                "importance": [{"feature": f, "importance": rnd(v, 4)} for f, v in imp],
            }
            STATE.update({"clf": clf, "clf_feats": feats})
        else:
            warnings.append("Classification skipped: each class needs at least 5 examples.")
    else:
        warnings.append(f"Classification skipped: no '{TARGET_CLF}' column and it could not be derived.")

    # 3) Clustering: county archetypes (county-level means -> KMeans -> PCA for plotting)
    cc = [c for c in CLUSTER_COLS if c in df.columns]
    by_c = df.groupby("county")[cc].mean() if len(cc) >= 2 else None
    if by_c is not None and len(by_c) >= 6:
        Z = StandardScaler().fit_transform(by_c.fillna(by_c.median()))
        k = min(4, len(by_c) - 1)
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        pcs = PCA(n_components=2, random_state=42).fit_transform(Z)
        lab = pd.Series(km.labels_, index=by_c.index)
        df["cluster"] = df["county"].map(lab)
        prof = by_c.assign(cluster=lab).groupby("cluster").mean().round(2)
        prof.insert(0, "n_counties", lab.value_counts().sort_index())
        res["clusters"] = {
            "k": int(k), "features": cc,
            "points": [{"x": rnd(pcs[i, 0]), "y": rnd(pcs[i, 1]), "county": by_c.index[i], "cluster": int(lab.iloc[i])}
                       for i in range(len(by_c))],
            "profiles": [{"cluster": int(i), **{c: rnd(v, 2) for c, v in r.items()}} for i, r in prof.iterrows()],
        }
    else:
        warnings.append("Clustering skipped: need at least 6 counties and 2 numeric indicator columns.")

    # 4) Ranked lists for the latest year
    latest = df[df["year_num"] == df["year_num"].max()]
    if "risk_prob" in latest and latest["risk_prob"].notna().any():
        cols = [c for c in ["county", "fiscal_year", "risk_prob", "absorption_rate_pct",
                            "pending_bills_pct_of_health_budget"] if c in latest]
        top = latest.sort_values("risk_prob", ascending=False)[cols].head(10)
        res["high_risk"] = top.round(3).replace({np.nan: None}).to_dict("records")
    if latest["uhc_residual"].notna().any():
        cols = [c for c in ["county", TARGET_REG, "predicted_uhc", "uhc_residual",
                            "health_budget_per_capita_kes"] if c in latest]
        srt = latest.sort_values("uhc_residual", ascending=False)[cols].round(2).replace({np.nan: None})
        res["over_performers"] = srt.head(8).to_dict("records")
        res["under_performers"] = srt.tail(8).iloc[::-1].to_dict("records")
    res["warnings"] = warnings
    return res


def load_df(raw: pd.DataFrame, filename: str):
    df = prep(raw)
    if len(df) < 30:
        raise ValueError("Dataset needs at least 30 rows for modelling.")
    STATE["results"] = train_all(df)
    STATE["df"], STATE["filename"] = df, filename


# ---- helpers ------------------------------------------------------------------------------------
def need_data():
    if STATE["df"] is None:
        raise ValueError("No dataset loaded. Upload a CSV or Excel file first.")
    return STATE["df"]


@app.errorhandler(ValueError)
def handle_value_error(e):
    return jsonify({"error": str(e)}), 400


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "File too large (max 25 MB)."}), 413


# ---- routes -------------------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def api_upload():
    f = request.files.get("file")
    if not f or not f.filename:
        raise ValueError("Choose a .csv or .xlsx file first.")
    name = f.filename.lower()
    try:
        raw = pd.read_excel(f) if name.endswith((".xlsx", ".xls")) else pd.read_csv(f)
    except Exception as e:
        raise ValueError(f"Could not read file: {e}")
    load_df(raw, f.filename)
    return jsonify({"ok": True, "filename": f.filename, "rows": len(STATE["df"])})


@app.route("/api/meta")
def api_meta():
    df = STATE["df"]
    if df is None:
        return jsonify({"loaded": False})
    ylab = year_labels(df)
    num = [c for c in numeric_cols(df) if c not in ("year_num", "cluster")]
    return jsonify({
        "loaded": True, "filename": STATE["filename"], "rows": len(df), "columns": list(df.columns),
        "numeric": num, "counties": sorted(df["county"].unique()),
        "regions": sorted(df["region"].dropna().unique()) if "region" in df else [],
        "years": [ylab[y] for y in sorted(ylab)],
        "levers": [c for c in LEVERS if c in STATE["reg_feats"]],
        "has_regression": STATE["reg"] is not None, "has_classification": STATE["clf"] is not None,
    })


@app.route("/api/query")
def api_query():
    df = need_data()
    a = request.args
    d = df
    if a.getlist("county"):
        d = d[d["county"].isin(a.getlist("county"))]
    if a.get("region") and "region" in d:
        d = d[d["region"] == a["region"]]
    ymap = {v: k for k, v in year_labels(df).items()}
    if a.get("year_from") in ymap:
        d = d[d["year_num"] >= ymap[a["year_from"]]]
    if a.get("year_to") in ymap:
        d = d[d["year_num"] <= ymap[a["year_to"]]]
    num = numeric_cols(df)
    fm = a.get("filter_metric")
    if fm in num:
        if a.get("filter_min", "") != "":
            d = d[d[fm] >= float(a["filter_min"])]
        if a.get("filter_max", "") != "":
            d = d[d[fm] <= float(a["filter_max"])]
    if a.get("risk_only") == "1" and "risk_prob" in d:
        d = d[d["risk_prob"] >= 0.5]
    mx = a.get("metric_x") if a.get("metric_x") in num else num[0]
    my = a.get("metric_y") if a.get("metric_y") in num else num[min(1, len(num) - 1)]
    if d.empty:
        return jsonify({"n": 0, "rows": [], "columns": [], "summary": {}, "trend": {}, "bar": {}, "scatter": []})

    ylab = year_labels(df)
    tr = d.groupby("year_num")[list(dict.fromkeys([mx, my]))].mean()
    trend = {"labels": [ylab[y] for y in tr.index], "x": [rnd(v) for v in tr[mx]],
             "y": [rnd(v) for v in tr[my]]}
    bar = d.groupby("county")[my].mean().dropna().sort_values(ascending=False).head(15)
    sc = d[["county", mx, my]].dropna().head(1000)
    corr = d[[mx, my]].corr().iloc[0, 1] if mx != my and len(d) > 2 else None
    summ = {m: {"mean": rnd(d[m].mean()), "median": rnd(d[m].median()), "min": rnd(d[m].min()),
                "max": rnd(d[m].max())} for m in dict.fromkeys([mx, my])}
    cols = list(dict.fromkeys([c for c in ["county", "region", "fiscal_year", mx, my, "risk_prob",
                                           "predicted_uhc", "uhc_residual", "cluster"] if c in d.columns]))
    rows = d.sort_values(["county", "year_num"])[cols].head(500).round(3)
    return jsonify({
        "n": int(len(d)), "mx": mx, "my": my, "corr": rnd(corr), "summary": summ, "trend": trend,
        "bar": {"labels": list(bar.index), "values": [rnd(v) for v in bar.values]},
        "scatter": [{"x": rnd(r[mx]), "y": rnd(r[my]), "county": r["county"]} for _, r in sc.iterrows()],
        "columns": cols, "rows": rows.astype(object).where(rows.notna(), None).to_dict("records"),
    })


@app.route("/api/models")
def api_models():
    need_data()
    return jsonify(STATE["results"])


@app.route("/api/forecast")
def api_forecast():
    df = need_data()
    county, metric = request.args.get("county", "ALL"), request.args.get("metric")
    horizon = min(max(int(request.args.get("horizon", 3)), 1), 8)
    if metric not in numeric_cols(df):
        raise ValueError("Choose a valid numeric metric.")
    d = df if county == "ALL" else df[df["county"] == county]
    s = d.groupby("year_num")[metric].mean().dropna()
    if len(s) < 3:
        raise ValueError("Need at least 3 years of data to forecast this series.")
    X = s.index.values.reshape(-1, 1)
    lr = LinearRegression().fit(X, s.values)
    sd = float(np.std(s.values - lr.predict(X), ddof=2)) if len(s) > 2 else 0.0
    fut = np.arange(s.index.max() + 1, s.index.max() + 1 + horizon)
    pred = lr.predict(fut.reshape(-1, 1))
    lab = lambda y: f"{int(y)}/{str(int(y) + 1)[-2:]}"
    ylab = year_labels(df)
    return jsonify({
        "metric": metric, "county": county, "slope_per_year": rnd(lr.coef_[0]),
        "history_labels": [ylab.get(y, lab(y)) for y in s.index], "history": [rnd(v) for v in s.values],
        "forecast_labels": [lab(y) for y in fut], "forecast": [rnd(v) for v in pred],
        "lower": [rnd(v - 1.96 * sd) for v in pred], "upper": [rnd(v + 1.96 * sd) for v in pred],
    })


@app.route("/api/whatif", methods=["POST"])
def api_whatif():
    df = need_data()
    if STATE["reg"] is None:
        raise ValueError("Regression model not available for this dataset.")
    body = request.get_json(force=True)
    d = df[df["county"] == body.get("county")].sort_values("year_num")
    if d.empty:
        raise ValueError("Unknown county.")
    row, changes = d.iloc[-1], body.get("changes", {})

    def run(feats, models):
        base = pd.DataFrame([row[feats].astype(float).values], columns=feats)
        sc = base.copy()
        for k, pct in changes.items():
            if k in sc.columns and pd.notna(sc.at[0, k]):
                v = sc.at[0, k] * (1 + float(pct) / 100)
                sc.at[0, k] = min(max(v, 0), 100) if k.endswith("_pct") else v
        return [(m.predict(base)[0], m.predict(sc)[0]) if not hasattr(m[-1], "predict_proba")
                else (m.predict_proba(base)[0, 1], m.predict_proba(sc)[0, 1]) for m in models]

    (rf_b, rf_s), (rd_b, rd_s) = run(STATE["reg_feats"], [STATE["reg"], STATE["ridge"]])
    out = {"county": body["county"], "fiscal_year": row["fiscal_year"],
           "baseline_uhc": rnd(rf_b, 2), "scenario_uhc_rf": rnd(rf_s, 2), "delta_uhc_rf": rnd(rf_s - rf_b, 2),
           "scenario_uhc_linear": rnd(rd_s, 2), "delta_uhc_linear": rnd(rd_s - rd_b, 2)}
    if STATE["clf"] is not None:
        (cb, cs), = run(STATE["clf_feats"], [STATE["clf"]])
        out.update({"baseline_risk": rnd(cb), "scenario_risk": rnd(cs)})
    return jsonify(out)


if os.path.exists(DEFAULT_CSV):
    load_df(pd.read_csv(DEFAULT_CSV), os.path.basename(DEFAULT_CSV))

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)