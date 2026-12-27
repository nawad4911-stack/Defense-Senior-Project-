"""NDM proof of concept: body-movement screening session -> report -> doctor review -> parent view.

Run:  python -m app.app     (then open http://127.0.0.1:5000)
POC limits: no login/OTP, no encryption at rest, a single local SQLite file. Child codes only (no real names).
"""
import io, json, os, sqlite3, time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from flask import Flask, abort, g, jsonify, redirect, render_template, request, url_for

from ml.body_movement import model as bm

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = bm.ARTIFACTS / "demo_sessions"
LEVELS = ["Normal", "Autism indicators", "Severe indicators"]
OBS_FIELDS = [("social_communication", "Social communication"), ("interaction", "Interaction with others"),
              ("sensory", "Sensory processing"), ("behavior", "Behaviour and routines")]
MAX_UPLOAD = 5 * 1024 * 1024

SCHEMA = """CREATE TABLE IF NOT EXISTS reports(
 id INTEGER PRIMARY KEY AUTOINCREMENT, child_code TEXT, created_at TEXT, source TEXT, p_asd REAL, risk_level TEXT,
 n_rows INTEGER, latency_ms REAL, observations TEXT, status TEXT, final_level TEXT, doctor_note TEXT, confirmed_at TEXT)"""


def create_app(db_path=None, bundle=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD
    app.config["DB_PATH"] = str(db_path or os.environ.get("NDM_DB", ROOT / "ndm_poc.sqlite3"))
    app.config["BUNDLE"] = bundle or bm.load_bundle()
    with sqlite3.connect(app.config["DB_PATH"]) as c: c.execute(SCHEMA)

    def db():
        if "db" not in g:
            g.db = sqlite3.connect(app.config["DB_PATH"]); g.db.row_factory = sqlite3.Row
        return g.db

    @app.teardown_appcontext
    def close(_):
        d = g.pop("db", None)
        if d: d.close()

    def demo_files():
        return sorted(p.name for p in DEMO_DIR.glob("session_*.csv"))

    def read_features():
        """Returns (dataframe, source) from the demo list or an uploaded CSV. Raises bm.InputError."""
        up = request.files.get("recording")
        if up and up.filename:
            if not up.filename.lower().endswith(".csv"):
                raise bm.InputError("Please upload a .csv file.")
            try:
                return pd.read_csv(io.BytesIO(up.read())), f"upload:{Path(up.filename).name}"
            except Exception:
                raise bm.InputError("The file could not be read as a CSV.")
        name = request.form.get("demo_session", "")
        if name not in demo_files():
            raise bm.InputError("Choose a recorded demo session or upload a CSV file.")
        return pd.read_csv(DEMO_DIR / name), f"demo:{name}"

    def create_report(child_code, observations):
        df, source = read_features()
        t0 = time.perf_counter()
        res = bm.screen_child(df, app.config["BUNDLE"])
        latency = round((time.perf_counter() - t0) * 1000, 1)
        cur = db().execute(
            "INSERT INTO reports(child_code,created_at,source,p_asd,risk_level,n_rows,latency_ms,observations,status) VALUES (?,?,?,?,?,?,?,?,?)",
            (child_code, datetime.now(timezone.utc).isoformat(timespec="seconds"), source, res["p_asd"], res["risk_level"],
             res["n_rows_used"], latency, json.dumps(observations, ensure_ascii=False), "pending"))
        db().commit()
        return cur.lastrowid

    def get_report(rid):
        r = db().execute("SELECT * FROM reports WHERE id=?", (rid,)).fetchone()
        if r is None: abort(404)
        d = dict(r); d["observations"] = json.loads(d["observations"] or "{}"); return d

    def manifest():
        f = bm.ARTIFACTS / "demo_manifest.json"
        return json.loads(f.read_text()) if f.exists() else {}

    # ---------------- pages ----------------
    @app.get("/")
    def index():
        return render_template("index.html", demo=demo_files(), obs_fields=OBS_FIELDS, error=None, form={})

    @app.post("/session")
    def session_submit():
        code = (request.form.get("child_code") or "").strip()[:40]
        obs = {k: (request.form.get(k) or "").strip()[:1000] for k, _ in OBS_FIELDS}
        try:
            if not code: raise bm.InputError("Enter a child code (not the real name).")
            rid = create_report(code, obs)
        except bm.InputError as e:
            return render_template("index.html", demo=demo_files(), obs_fields=OBS_FIELDS, error=str(e), form=request.form), 400
        return redirect(url_for("doctor_view", rid=rid))

    @app.get("/doctor/<int:rid>")
    def doctor_view(rid):
        r = get_report(rid)
        truth = manifest().get(r["source"].split(":", 1)[1]) if r["source"].startswith("demo:") else None
        return render_template("doctor.html", r=r, obs_fields=OBS_FIELDS, levels=LEVELS, disclaimer=bm.DISCLAIMER, truth=truth,
                               contrib=bm.NORMAL_MAX, sev=bm.SEVERE_MIN)

    @app.post("/doctor/<int:rid>/confirm")
    def doctor_confirm(rid):
        r = get_report(rid)
        level = request.form.get("final_level", r["risk_level"])
        if level not in LEVELS: abort(400)
        note = (request.form.get("doctor_note") or "").strip()[:2000]
        db().execute("UPDATE reports SET status='confirmed', final_level=?, doctor_note=?, confirmed_at=? WHERE id=?",
                     (level, note, datetime.now(timezone.utc).isoformat(timespec="seconds"), rid))
        db().commit()
        return redirect(url_for("parent_view", rid=rid))

    @app.get("/parent/<int:rid>")
    def parent_view(rid):
        r = get_report(rid)
        if r["status"] != "confirmed":
            return render_template("parent.html", r=r, summary=None), 200
        return render_template("parent.html", r=r, summary=bm.plain_summary(r["final_level"]))

    # ---------------- JSON API (used by tests / demo scripts) ----------------
    @app.post("/api/screen")
    def api_screen():
        try:
            rid = create_report((request.form.get("child_code") or "api").strip()[:40],
                                {k: (request.form.get(k) or "") for k, _ in OBS_FIELDS})
        except bm.InputError as e:
            return jsonify(error=str(e)), 400
        r = get_report(rid)
        return jsonify(id=rid, status=r["status"], p_asd=r["p_asd"], risk_level=r["risk_level"], latency_ms=r["latency_ms"],
                       disclaimer=bm.DISCLAIMER), 201

    @app.get("/api/report/<int:rid>")
    def api_report(rid):
        r = get_report(rid)
        if r["status"] != "confirmed":
            return jsonify(id=rid, status="pending", message="The report is waiting for the doctor's confirmation."), 200
        return jsonify(id=rid, status="confirmed", final_level=r["final_level"], doctor_note=r["doctor_note"],
                       summary=bm.plain_summary(r["final_level"])), 200

    @app.errorhandler(413)
    def too_big(_):
        return jsonify(error="File too large (max 5 MB)."), 413

    return app


if __name__ == "__main__":
    create_app().run(debug=False)
