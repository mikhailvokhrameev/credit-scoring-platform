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


def test_clear_only_own_history(auth_client, user, second_user):
    Experiment.objects.create(user=user, sk_id_curr=1, results=[])
    other = Experiment.objects.create(user=second_user, sk_id_curr=2, results=[])
    assert auth_client.delete("/api/experiments/clear/").status_code == 204
    assert list(Experiment.objects.values_list("pk", flat=True)) == [other.pk]
