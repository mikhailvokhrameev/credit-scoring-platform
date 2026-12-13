import pytest
from unittest.mock import MagicMock, patch
from api.authentication import CookieJWTAuthentication


class TestCookieJWTAuthentication:
    def test_authenticate_from_cookie(self, user):
        from rest_framework_simplejwt.tokens import RefreshToken

        refresh = RefreshToken.for_user(user)
        access_token = str(refresh.access_token)

        request = MagicMock()
        request.COOKIES = {"access_token": access_token}

        auth = CookieJWTAuthentication()
        result = auth.authenticate(request)
        assert result is not None
        authenticated_user, token = result
        assert authenticated_user.pk == user.pk

    def test_authenticate_no_cookie_falls_back_to_header(self, user):
        from rest_framework_simplejwt.tokens import RefreshToken

        refresh = RefreshToken.for_user(user)
        access_token = str(refresh.access_token)

        request = MagicMock()
        request.COOKIES = {}
        request.META = {"HTTP_AUTHORIZATION": f"Bearer {access_token}"}
        # Properly simulate headers for DRF
        request.headers = {"Authorization": f"Bearer {access_token}"}

        auth = CookieJWTAuthentication()
        # Parent class authenticate() uses request.META, so we patch super()
        with patch.object(
            CookieJWTAuthentication.__bases__[0],
            "authenticate",
            return_value=("user", "token"),
        ) as mock_super:
            result = auth.authenticate(request)
            mock_super.assert_called_once_with(request)

    def test_authenticate_no_cookie_no_header(self, db):
        request = MagicMock()
        request.COOKIES = {}
        request.META = {}
        request.headers = {}

        auth = CookieJWTAuthentication()
        with patch.object(
            CookieJWTAuthentication.__bases__[0],
            "authenticate",
            return_value=None,
        ):
            result = auth.authenticate(request)
            assert result is None

    def test_authenticate_invalid_cookie(self, db):
        request = MagicMock()
        request.COOKIES = {"access_token": "invalid.token.here"}

        auth = CookieJWTAuthentication()
        from rest_framework_simplejwt.exceptions import InvalidToken

        with pytest.raises(InvalidToken):
            auth.authenticate(request)
