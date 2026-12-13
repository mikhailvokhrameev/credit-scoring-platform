import pytest

pytestmark = pytest.mark.django_db


def test_client_data_stays_in_serving(auth_client, serving):
    response = auth_client.get("/api/clients/features/100001/")
    assert response.data["application"]["NAME_INCOME_TYPE"] == "Working"
    assert serving[0][-1].url.path == "/v1/clients/100001"


def test_catalog_and_clients_ignore_expired_auth_cookie(api_client, serving):
    api_client.cookies['access_token'] = 'expired-or-invalid'
    for path in ('/api/models/', '/api/clients/presets/', '/api/clients/search/?q=100', '/api/clients/features/100001/'):
        assert api_client.get(path).status_code == 200
