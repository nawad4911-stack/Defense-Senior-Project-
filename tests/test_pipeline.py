import io, json
import pandas as pd, pytest
from app.app import create_app, DEMO_DIR
from ml.body_movement import model as bm


@pytest.fixture(scope="module")
def bundle():
    return bm.load_bundle()


@pytest.fixture()
def client(tmp_path, bundle):
    return create_app(db_path=tmp_path / "t.sqlite3", bundle=bundle).test_client()


def csv_bytes(df):
    return io.BytesIO(df.to_csv(index=False).encode())


# ---------- model module ----------
def test_screen_child_output(bundle):
    res = bm.screen_child(pd.read_csv(DEMO_DIR / "session_05.csv"), bundle)
    assert set(res) == {"model", "p_asd", "risk_level", "n_rows_used"}
    assert 0 <= res["p_asd"] <= 1 and res["risk_level"] in ("Normal", "Autism indicators", "Severe indicators")


def test_risk_level_bands():
    assert bm.risk_level(0.10) == "Normal" and bm.risk_level(0.50) == "Autism indicators" and bm.risk_level(0.90) == "Severe indicators"


def test_missing_columns_rejected(bundle):
    df = pd.read_csv(DEMO_DIR / "session_01.csv").drop(columns=bundle["features"][:5])
    with pytest.raises(bm.InputError, match="missing 5"):
        bm.screen_child(df, bundle)


def test_empty_and_mostly_missing_rejected(bundle):
    with pytest.raises(bm.InputError):
        bm.screen_child(pd.DataFrame(columns=bundle["features"]), bundle)
    df = pd.read_csv(DEMO_DIR / "session_01.csv").astype(float); df.iloc[:, :] = float("nan")
    with pytest.raises(bm.InputError):
        bm.screen_child(df, bundle)


def test_heldout_children_sanity(bundle):
    """The 12 demo sessions were never used in training. Demonstration check, not a performance estimate."""
    truth = json.loads((bm.ARTIFACTS / "demo_manifest.json").read_text())
    ok = 0
    for name, t in truth.items():
        res = bm.screen_child(pd.read_csv(DEMO_DIR / name), bundle)
        ok += (res["p_asd"] >= 0.5) == (t["true_label"] == "ASD")
    assert ok >= 9, f"only {ok}/12 held-out children classified correctly"


def test_response_time_under_limit(bundle):
    import time
    df = pd.read_csv(DEMO_DIR / "session_06.csv"); t0 = time.perf_counter(); bm.screen_child(df, bundle)
    assert time.perf_counter() - t0 < 2.0       # NFR13: page < 2 s (session analysis < 60 s)


# ---------- web app ----------
def test_home_page(client):
    r = client.get("/"); assert r.status_code == 200 and b"New screening session" in r.data


def test_full_flow_doctor_review_before_parent(client):
    r = client.post("/session", data={"child_code": "CH-9", "demo_session": "session_05.csv", "social_communication": "avoids eye contact"})
    assert r.status_code == 302 and r.headers["Location"].endswith("/doctor/1")
    doc = client.get("/doctor/1"); assert b"avoids eye contact" in doc.data and b"pending" in doc.data
    # the parent must NOT see a result before confirmation
    pend = client.get("/parent/1"); assert b"waiting for the doctor" in pend.data and b"Result confirmed" not in pend.data
    assert client.get("/api/report/1").get_json()["status"] == "pending"
    c = client.post("/doctor/1/confirm", data={"final_level": "Autism indicators", "doctor_note": "Refer for a full assessment."})
    assert c.status_code == 302
    ok = client.get("/parent/1"); assert b"Result confirmed" in ok.data and b"Refer for a full assessment." in ok.data and b"not a diagnosis" in ok.data
    assert client.get("/api/report/1").get_json()["final_level"] == "Autism indicators"


def test_upload_csv_and_errors(client, bundle):
    good = pd.read_csv(DEMO_DIR / "session_01.csv")
    r = client.post("/session", data={"child_code": "U1", "recording": (csv_bytes(good), "mine.csv")}, content_type="multipart/form-data")
    assert r.status_code == 302
    bad = good.drop(columns=bundle["features"][:3])
    r = client.post("/session", data={"child_code": "U2", "recording": (csv_bytes(bad), "bad.csv")}, content_type="multipart/form-data")
    assert r.status_code == 400 and b"missing 3" in r.data
    r = client.post("/session", data={"child_code": "U3", "recording": (io.BytesIO(b"x"), "bad.txt")}, content_type="multipart/form-data")
    assert r.status_code == 400 and b".csv" in r.data
    assert client.post("/session", data={"child_code": "", "demo_session": "session_01.csv"}).status_code == 400
    assert client.post("/session", data={"child_code": "X"}).status_code == 400          # nothing chosen


def test_api_screen_and_unknown_report(client):
    r = client.post("/api/screen", data={"child_code": "A1", "demo_session": "session_06.csv"})
    j = r.get_json(); assert r.status_code == 201 and j["status"] == "pending" and "p_asd" in j and j["latency_ms"] < 2000
    assert client.get("/doctor/999").status_code == 404 and client.get("/parent/999").status_code == 404
    assert client.post("/api/screen", data={"child_code": "A2", "demo_session": "nope.csv"}).status_code == 400
    assert client.post("/doctor/1/confirm", data={"final_level": "Hacked"}).status_code == 400


def test_path_traversal_in_demo_name_is_rejected(client):
    r = client.post("/session", data={"child_code": "T", "demo_session": "../../etc/passwd"}); assert r.status_code == 400
