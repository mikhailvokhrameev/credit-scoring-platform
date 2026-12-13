import pytest

pytestmark = pytest.mark.django_db


def test_catalog_has_exact_default(auth_client, serving):
    response = auth_client.get("/api/models/")
    assert response.data["default"] == {"registered_name": "credit_lgbm", "version": "3"}


def test_no_local_ml_schema():
    from django.apps import apps

    assert {m.__name__ for m in apps.get_app_config("api").get_models()} == {"User", "Experiment"}
