import os

os.environ.setdefault("SECRET_KEY", "test-secret-key-for-tests-only-not-for-production-32plus")
os.environ.setdefault("DEBUG", "True")

import pytest
from django.contrib.auth import get_user_model
from rest_framework.test import APIClient
from rest_framework_simplejwt.tokens import RefreshToken


User = get_user_model()


@pytest.fixture
def api_client():
    return APIClient()


@pytest.fixture
def user(db):
    return User.objects.create_user(
        username="testuser@example.com",
        email="testuser@example.com",
        password="StrongPass123!",
        first_name="Test",
        last_name="User",
    )


@pytest.fixture
def second_user(db):
    return User.objects.create_user(
        username="other@example.com",
        email="other@example.com",
        password="StrongPass123!",
    )


@pytest.fixture
def auth_client(api_client, user):
    """APIClient with JWT access cookie set."""
    refresh = RefreshToken.for_user(user)
    api_client.cookies["access_token"] = str(refresh.access_token)
    api_client.cookies["refresh_token"] = str(refresh)
    return api_client


from tests.test_serving import serving  # shared HTTP-contract fixture
