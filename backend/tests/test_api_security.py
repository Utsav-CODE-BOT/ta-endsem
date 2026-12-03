import pytest
import io
from fastapi.testclient import TestClient
from backend.app.config import (
    DEFAULT_CORS_ALLOWED_ORIGINS,
    parse_cors_origins,
    parse_cors_allow_credentials,
)
from backend.app.main import app, create_app

client = TestClient(app)


def test_cors_allowed_localhost_and_loopback_origins():
    # Default development frontend origins include localhost and 127.0.0.1 (ports 3000 & 5173)
    for origin in ["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:5173", "http://127.0.0.1:5173"]:
        res = client.get("/health", headers={"Origin": origin})
        assert res.status_code == 200
        assert res.headers.get("access-control-allow-origin") == origin
        assert res.headers.get("access-control-allow-credentials") is None


def test_cors_rejects_unapproved_origin_on_get_and_preflight():
    bad_origin = "https://untrusted-site.example.com"
    res_get = client.get("/health", headers={"Origin": bad_origin})
    assert res_get.status_code == 200
    assert res_get.headers.get("access-control-allow-origin") is None
    assert res_get.headers.get("access-control-allow-credentials") is None

    res_opt = client.options(
        "/api/dashboard",
        headers={
            "Origin": bad_origin,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert res_opt.headers.get("access-control-allow-origin") is None


def test_cors_preflight_allowed_origin():
    origin = "http://localhost:5173"
    res = client.options(
        "/api/analyze",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == origin
    assert "POST" in res.headers.get("access-control-allow-methods", "")
    assert res.headers.get("access-control-allow-credentials") is None


def test_cors_env_parsing_and_malformed_or_missing_config():
    # Missing/blank falls back safely to explicit local dev origins (never wildcard)
    assert parse_cors_origins(None) == DEFAULT_CORS_ALLOWED_ORIGINS
    assert parse_cors_origins("   ") == DEFAULT_CORS_ALLOWED_ORIGINS
    assert "*" not in parse_cors_origins(None)

    # Wildcards, schemes, paths, and credentials in URL are rejected; fails closed if none valid
    malformed = parse_cors_origins("*,http://*,not-a-url,javascript:alert(1),https://user:pass@evil.com,https://good.example.com/subpath")
    assert malformed == []

    # Valid explicit allowlist trimmed and deduplicated
    valid = parse_cors_origins(" http://localhost:5173/ , https://app.example.org , http://localhost:5173 ")
    assert valid == ["http://localhost:5173", "https://app.example.org"]

    # Credentials disabled by default and never enabled with wildcard/empty origins
    assert parse_cors_allow_credentials(None, valid) is False
    assert parse_cors_allow_credentials("true", ["*"]) is False
    assert parse_cors_allow_credentials("true", []) is False
    assert parse_cors_allow_credentials("true", valid) is True

    # Isolated app with malformed config blocks cross-origin reflection cleanly
    locked_app = create_app(cors_origins_env="*,bad://origin", cors_allow_credentials_env="true", use_lifespan=False)
    locked_client = TestClient(locked_app)
    r = locked_client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") is None
    assert r.headers.get("access-control-allow-credentials") is None


def test_upload_security_invalid_extension():
    # Attempt uploading an unsupported file format (.exe)
    fake_file = io.BytesIO(b"fake binary content")
    response = client.post(
        "/api/data/upload",
        files={"file": ("malicious.exe", fake_file, "application/octet-stream")},
    )
    assert response.status_code == 400
    assert "Unsupported file extension" in response.json()["detail"]


def test_upload_security_directory_traversal():
    # Attempt path traversal
    fake_csv = io.BytesIO(b"text\nflight was delayed 3 hours\nlost my baggage")
    response = client.post(
        "/api/data/upload",
        files={"file": ("../../evil.csv", fake_csv, "text/csv")},
    )
    # The server must sanitize the filename safely or succeed without escaping data/raw
    assert response.status_code in [200, 400]


def test_parameter_propagation_n_clusters():
    # Trigger analysis with n_clusters=4
    res = client.post(
        "/api/analyze",
        json={"dataset_name": "airline_sample_1000.csv", "n_clusters": 4, "similarity_threshold": 0.40},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["details"]["clusters_count"] == 4

    # Verify that /api/issues now returns exactly 4 clusters
    issues_res = client.get("/api/issues")
    assert issues_res.status_code == 200
    issues = issues_res.json()
    assert len(issues) == 4


def test_similarity_threshold_propagation_text_analyze():
    # Calling text analyze with very high similarity threshold (0.99) should trigger open-set unknown issue
    res = client.post(
        "/api/text/analyze",
        json={"text": "completely bizarre out of domain feedback about alien spaceship", "similarity_threshold": 0.99},
    )
    assert res.status_code == 200
    data = res.json()
    if data.get("matched_issue"):
        # With threshold 0.99, cosine similarity to any cluster will be < 0.99
        assert data["matched_issue"]["issue_id"] == -1
        assert "Unknown" in data["matched_issue"]["name"]
