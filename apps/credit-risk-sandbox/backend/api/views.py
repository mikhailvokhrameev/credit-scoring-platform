from django.conf import settings
from django.contrib.auth import get_user_model
from rest_framework import generics, status, viewsets
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework_simplejwt.exceptions import InvalidToken, TokenError
from rest_framework_simplejwt.serializers import TokenRefreshSerializer
from rest_framework_simplejwt.tokens import RefreshToken
from rest_framework_simplejwt.views import TokenObtainPairView

from .models import Experiment
from .serializers import CompareSerializer, ExperimentSerializer, RegisterSerializer, ScoreSerializer, UserSerializer
from .serving_client import ServingClient
from .utils import score

User = get_user_model()


def _set_auth_cookies(response, access_token, refresh_token=None):
    """Sets JWT tokens as httpOnly cookies on the response"""
    secure = settings.JWT_AUTH_COOKIE_SECURE
    samesite = settings.JWT_AUTH_COOKIE_SAMESITE
    access_max_age = int(settings.SIMPLE_JWT["ACCESS_TOKEN_LIFETIME"].total_seconds())
    refresh_max_age = int(settings.SIMPLE_JWT["REFRESH_TOKEN_LIFETIME"].total_seconds())

    response.set_cookie(
        settings.JWT_AUTH_COOKIE,
        access_token,
        max_age=access_max_age,
        httponly=True,
        secure=secure,
        samesite=samesite,
        path="/",
    )
    if refresh_token:
        response.set_cookie(
            settings.JWT_AUTH_REFRESH_COOKIE,
            refresh_token,
            max_age=refresh_max_age,
            httponly=True,
            secure=secure,
            samesite=samesite,
            path="/",
        )


class CustomTokenObtainPairView(TokenObtainPairView):
    """Sets tokens as httpOnly cookies"""

    def post(self, request, *args, **kwargs):
        response = super().post(request, *args, **kwargs)
        if response.status_code == 200:
            _set_auth_cookies(response, response.data["access"], response.data["refresh"])
            response.data = {}
        return response


class CookieTokenRefreshView(APIView):
    """Reads refresh token from cookie, issues new tokens as cookies"""

    permission_classes = [AllowAny]

    def post(self, request):
        refresh_token = request.data.get("refresh") or request.COOKIES.get(settings.JWT_AUTH_REFRESH_COOKIE)
        if not refresh_token:
            return Response({"detail": "Refresh token not provided."}, status=status.HTTP_401_UNAUTHORIZED)

        serializer = TokenRefreshSerializer(data={"refresh": refresh_token})
        try:
            serializer.is_valid(raise_exception=True)
        except TokenError as e:
            raise InvalidToken(e.args[0])

        response = Response({})
        _set_auth_cookies(
            response,
            serializer.validated_data["access"],
            serializer.validated_data.get("refresh"),
        )
        return response


class LogoutView(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request):
        refresh_token = request.data.get("refresh") or request.COOKIES.get(settings.JWT_AUTH_REFRESH_COOKIE)
        if refresh_token:
            try:
                RefreshToken(refresh_token).blacklist()
            except TokenError:
                pass

        response = Response(status=status.HTTP_204_NO_CONTENT)
        response.delete_cookie(settings.JWT_AUTH_COOKIE)
        response.delete_cookie(settings.JWT_AUTH_REFRESH_COOKIE)
        return response


class RegisterView(generics.CreateAPIView):
    """
    API endpoint that allows new users to register.
    Accessible by anyone.
    """

    queryset = User.objects.all()
    permission_classes = [AllowAny]
    serializer_class = RegisterSerializer


class CurrentUserView(generics.RetrieveUpdateAPIView):
    """
    API endpoint to retrieve or update the profile details of the currently logged-in user.
    Requires authentication token.
    """

    serializer_class = UserSerializer
    permission_classes = [IsAuthenticated]

    def get_object(self):
        # Overriding to dynamically return the current user making the request
        return self.request.user


class ExperimentViewSet(viewsets.ModelViewSet):
    serializer_class = ExperimentSerializer
    permission_classes = [AllowAny]
    authentication_classes = []
    http_method_names = ["get", "post", "delete", "head", "options"]

    def get_queryset(self):
        return Experiment.objects.filter(user__isnull=True).order_by("-created_at")

    def create(self, request):
        serializer = ScoreSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        client_id, results = score(ServingClient(), data, [data.get("model")])
        experiment = Experiment.objects.create(user=None, sk_id_curr=client_id, results=results)
        return Response(ExperimentSerializer(experiment).data, status=201)


class ExperimentClearView(APIView):
    permission_classes = [AllowAny]
    authentication_classes = []

    def delete(self, request):
        Experiment.objects.filter(user__isnull=True).delete()
        return Response(status=204)


class CompareModelsView(APIView):
    permission_classes = [AllowAny]
    authentication_classes = []

    def post(self, request):
        serializer = CompareSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        client_id, results = score(ServingClient(), data, [data["model_a"], data["model_b"]])
        experiment = Experiment.objects.create(
            user=None, sk_id_curr=client_id, experiment_type="compare", results=results
        )
        return Response(ExperimentSerializer(experiment).data)


class MLModelListView(APIView):
    authentication_classes = []
    permission_classes = [AllowAny]

    def get(self, request):
        return Response(ServingClient().catalog())


class MLModelDetailView(APIView):
    pass


class MLModelClearView(APIView):
    pass


class ClientPresetsView(APIView):
    authentication_classes = []
    permission_classes = [AllowAny]

    def get(self, request):
        return Response(ServingClient().presets(request.query_params))


class ClientSearchView(APIView):
    authentication_classes = []
    permission_classes = [AllowAny]

    def get(self, request):
        return Response(ServingClient().search(request.query_params))


class ClientFeaturesView(APIView):
    authentication_classes = []
    permission_classes = [AllowAny]

    def get(self, request, sk_id_curr):
        return Response(ServingClient().client(sk_id_curr, request.query_params))
