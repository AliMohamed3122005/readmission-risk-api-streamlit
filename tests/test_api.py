"""Run:  pytest -q      (set DATA_CSV=path/to/cleaned_diabetes_data.csv for the full check)"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import predictor as P
from app.main import app

client = TestClient(app)
CSV = Path(os.environ.get("DATA_CSV", "data/cleaned_diabetes_data.csv"))


class FeatureScoreModel:
    """Deterministic test double whose score exposes the received lab count."""
    def __init__(self):
        self.rows = []

    def predict_proba(self, row):
        self.rows.append(row.copy())
        score = float(row.iloc[0]["num_lab_procedures"]) / 132
        return np.array([[1 - score, score]])


def row_to_payload(r: pd.Series) -> dict:
    """Rebuild the friendly API payload from one encoded training row."""
    pl = {c: int(r[c]) for c in ["age", "time_in_hospital", "num_lab_procedures", "num_procedures",
                                 "num_medications", "number_outpatient", "number_emergency",
                                 "number_inpatient", "number_diagnoses", "numchange", "change"]}
    pl["diabetes_med"] = int(r["diabetesMed"])
    for field, (prefix, allowed) in P.ONE_HOT.items():
        pl[field] = next(v for v in allowed if r[f"{prefix}{v}"] == 1)
    pl["medications"] = [m for m in P.MODEL_MEDICATIONS if r[m] == 1]
    return pl


def test_health_and_schema():
    assert client.get("/health").json() == {"status": "ok", "n_features": 26}
    schema = client.get("/schema").json()
    assert "discharge_disposition_id" in schema["dropdowns"]
    assert schema["optional_minimums"]["num_lab_procedures"] == 1
    assert schema["optional_minimums"]["number_diagnoses"] == 3
    assert client.get("/model-info").json()["thresholds"]["recall60"] == pytest.approx(0.4763, abs=1e-3)


def test_minimal_payload_works():
    r = client.post("/predict", json={"age": 8, "time_in_hospital": 6, "number_inpatient": 2,
                                      "discharge_disposition_id": 2})
    assert r.status_code == 200
    body = r.json()
    assert 0 < body["risk_score"] < 1 and body["threshold_name"] == "recall60"


def test_disabled_additional_details_use_minimum_baseline_and_keep_feature_order(monkeypatch):
    model = FeatureScoreModel()
    monkeypatch.setattr(P, "MODEL", model)
    response = client.post("/predict", json={
        "age": 8, "time_in_hospital": 6, "number_inpatient": 2,
        "discharge_disposition_id": 2, "include_additional_details": False,
    })
    assert response.status_code == 200
    row = model.rows[-1]
    assert row.columns.tolist() == P.FEATURES
    values = row.iloc[0]
    assert values["num_lab_procedures"] == 1
    assert values["num_procedures"] == 0
    assert values["num_medications"] == 1
    assert values["number_diagnoses"] == 3
    assert values["number_outpatient"] == 0
    assert values["number_emergency"] == 0
    assert values["numchange"] == 0
    assert values["change"] == 0
    assert values["diabetesMed"] == 0
    assert values["service_utilization"] == 2
    assert values["medications_per_hospital_day"] == pytest.approx(1 / 6)


def test_disabled_additional_values_cannot_change_score(monkeypatch):
    model = FeatureScoreModel()
    monkeypatch.setattr(P, "MODEL", model)
    base = {
        "age": 8, "time_in_hospital": 6, "number_inpatient": 2,
        "discharge_disposition_id": 2, "include_additional_details": False,
    }
    first = client.post("/predict", json=base)
    second = client.post("/predict", json={
        **base, "num_lab_procedures": 132, "num_procedures": 6,
        "number_outpatient": 42, "number_emergency": 42,
        "num_medications": 81, "number_diagnoses": 16, "numchange": 4,
        "change": 1, "diabetes_med": 1, "primary_diagnosis": "Respiratory",
        "medications": ["insulin", "repaglinide"],
    })
    assert first.status_code == second.status_code == 200
    assert first.json()["risk_score"] == second.json()["risk_score"]
    pd.testing.assert_frame_equal(model.rows[0], model.rows[1])


def test_enabled_additional_values_are_used(monkeypatch):
    model = FeatureScoreModel()
    monkeypatch.setattr(P, "MODEL", model)
    base = {
        "age": 8, "time_in_hospital": 6, "number_inpatient": 2,
        "discharge_disposition_id": 2, "include_additional_details": True,
    }
    low = client.post("/predict", json={**base, "num_lab_procedures": 1})
    high = client.post("/predict", json={**base, "num_lab_procedures": 132})
    assert low.status_code == high.status_code == 200
    assert low.json()["risk_score"] < high.json()["risk_score"]
    assert model.rows[0].iloc[0]["num_lab_procedures"] == 1
    assert model.rows[1].iloc[0]["num_lab_procedures"] == 132


def test_legacy_request_without_mode_keeps_existing_defaults(monkeypatch):
    model = FeatureScoreModel()
    monkeypatch.setattr(P, "MODEL", model)
    response = client.post("/predict", json={
        "age": 8, "time_in_hospital": 6, "number_inpatient": 2,
        "discharge_disposition_id": 2,
    })
    assert response.status_code == 200
    assert model.rows[-1].iloc[0]["num_lab_procedures"] == P.DEFAULTS["num_lab_procedures"]
    assert model.rows[-1].iloc[0]["number_diagnoses"] == P.DEFAULTS["number_diagnoses"]


def test_threshold_options():
    base = {"age": 8, "time_in_hospital": 6, "number_inpatient": 2, "discharge_disposition_id": 2}
    assert client.post("/predict", json={**base, "threshold": "max_f1"}).json()["threshold_used"] == pytest.approx(0.5701, abs=1e-3)
    assert client.post("/predict", json={**base, "threshold": 0.9}).json()["flagged"] is False


@pytest.mark.parametrize("bad", [
    {"age": 11}, {"time_in_hospital": 0}, {"discharge_disposition_id": 3},
    {"medications": ["aspirin"]}, {"threshold": 1.5}, {"primary_diagnosis": "Martian"},
])
def test_bad_input_rejected(bad):
    ok = {"age": 8, "time_in_hospital": 6, "number_inpatient": 2, "discharge_disposition_id": 2}
    assert client.post("/predict", json={**ok, **bad}).status_code == 422


def test_missing_required_field():
    assert client.post("/predict", json={"age": 8}).status_code == 422


@pytest.mark.skipif(not CSV.exists(), reason="set DATA_CSV to run the full equivalence check")
def test_api_matches_direct_model_on_real_rows():
    df = pd.read_csv(CSV).sample(300, random_state=1)
    for _, r in df.iterrows():
        direct = float(P.MODEL.predict_proba(r[P.FEATURES].to_frame().T.astype(float))[0, 1])
        via_api = client.post("/predict", json=row_to_payload(r)).json()["risk_score"]
        assert via_api == pytest.approx(direct, abs=1e-4)
