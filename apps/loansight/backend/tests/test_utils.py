import pytest

pytestmark = pytest.mark.django_db


@pytest.mark.parametrize(
    "payload",
    [
        {"currency": "RUB"},
        {"model_id": 1},
        {"model": {"registered_name": "credit_lgbm", "version": "champion"}},
        {"overrides": {"AMT_CREDIT": 1}, "amt_credit": 2},
    ],
)
def test_reject_legacy_or_ambiguous_requests(auth_client, serving, payload):
    response = auth_client.post("/api/experiments/", {"sk_id_curr": 100001, **payload}, format="json")
    assert response.status_code == 400
