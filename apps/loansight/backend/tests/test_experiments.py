import pytest
from api.models import Experiment

pytestmark = pytest.mark.django_db


def test_results_immutable_and_deletable(auth_client, user, serving):
    response = auth_client.post("/api/experiments/", {"sk_id_curr": 100001}, format="json")
    experiment = Experiment.objects.get()
    with pytest.raises(ValueError, match="immutable"):
        experiment.save()
    assert auth_client.delete(f"/api/experiments/{response.data['id']}/").status_code == 204
    assert not Experiment.objects.exists()


def test_clear_only_local_workspace(api_client, user):
    Experiment.objects.create(user=user, sk_id_curr=1, results=[])
    Experiment.objects.create(user=None, sk_id_curr=2, results=[])
    assert api_client.delete("/api/experiments/clear/").status_code == 204
    assert list(Experiment.objects.values_list("sk_id_curr", flat=True)) == [1]


def test_guest_scores_and_reads_shared_history(api_client, serving):
    assert api_client.post("/api/experiments/", {}, format="json").status_code == 400
    response = api_client.post("/api/experiments/", {"sk_id_curr": 100001}, format="json")
    assert response.status_code == 201
    from rest_framework.test import APIClient
    fresh_client = APIClient()
    history = fresh_client.get("/api/experiments/")
    assert history.status_code == 200
    assert history.data[0]["id"] == response.data["id"]
    assert history.data[0]["sk_id_curr"] == 100001


def test_what_if_saves_baseline_and_experimental_threshold(api_client, serving):
    response = api_client.post(
        "/api/experiments/",
        {"sk_id_curr": 100001, "overrides": {"AMT_CREDIT": 123}, "threshold": 0.3},
        format="json",
    )
    assert response.status_code == 201, response.data
    result = response.data["results"][0]
    assert result["baseline"]["probability"] == 0.2
    assert result["baseline"]["overrides"] == {}
    assert result["threshold"] == 0.3
    assert result["risk_label"] == "Low"
    assert result["canonical_threshold"] == 0.15
    assert result["experimental_threshold"] == 0.3
    history = api_client.get(f"/api/experiments/{response.data['id']}/")
    assert history.data["results"][0] == result


def test_rejects_invalid_experimental_threshold(api_client, serving):
    response = api_client.post(
        "/api/experiments/", {"sk_id_curr": 100001, "threshold": 1.5}, format="json"
    )
    assert response.status_code == 400
    assert not Experiment.objects.exists()
