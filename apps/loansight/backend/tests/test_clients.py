import pytest

pytestmark = pytest.mark.django_db


def test_client_data_stays_in_serving(auth_client, serving):
    response = auth_client.get("/api/clients/features/100001/")
    assert response.data["application"]["NAME_INCOME_TYPE"] == "Working"
    assert serving[0][-1].url.path == "/v1/clients/100001"
