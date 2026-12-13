from django.contrib.auth import get_user_model
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError as DjangoValidationError
from rest_framework import serializers

from .models import Experiment

User = get_user_model()  # Get current user model


class UserSerializer(serializers.ModelSerializer):  # Serializer for reading user data (GET requests)
    class Meta:
        model = User
        fields = ["id", "email", "first_name", "last_name", "sk_id_curr"]
        read_only_fields = ["id", "email"]


class RegisterSerializer(serializers.ModelSerializer):  # Serializer for user creation (POST /register)
    password = serializers.CharField(write_only=True, min_length=8)
    password2 = serializers.CharField(write_only=True)

    class Meta:
        model = User
        fields = ["email", "password", "password2", "first_name", "last_name"]

    def validate(self, data):
        if data["password"] != data["password2"]:
            raise serializers.ValidationError({"password": "Passwords do not match."})
        try:
            validate_password(data["password"])
        except DjangoValidationError as e:
            raise serializers.ValidationError({"password": list(e.messages)})
        return data

    def create(self, validated_data):  # Create user
        validated_data.pop("password2")
        user = User.objects.create_user(
            username=validated_data["email"],
            email=validated_data["email"],
            password=validated_data["password"],
            first_name=validated_data.get("first_name", ""),
            last_name=validated_data.get("last_name", ""),
        )
        return user


class ExperimentSerializer(serializers.ModelSerializer):
    class Meta:
        model = Experiment
        fields = ["id", "sk_id_curr", "experiment_type", "results", "created_at"]
        read_only_fields = fields


class ModelRefSerializer(serializers.Serializer):
    def to_internal_value(self, data):
        if not isinstance(data, dict) or set(data) != {"registered_name", "version"}:
            raise serializers.ValidationError("Supply only registered_name and exact version")
        return super().to_internal_value(data)

    registered_name = serializers.RegexField(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", max_length=200)
    version = serializers.RegexField(r"^[1-9][0-9]*$", max_length=30)


class ScoreSerializer(serializers.Serializer):
    sk_id_curr = serializers.IntegerField()
    snapshot_id = serializers.CharField(required=False, max_length=200)
    model = ModelRefSerializer(required=False)
    overrides = serializers.DictField(required=False, default=dict)
    categorical_overrides = serializers.DictField(required=False, default=dict)
    amt_income = serializers.FloatField(required=False, allow_null=True)
    amt_credit = serializers.FloatField(required=False, allow_null=True)
    threshold = serializers.FloatField(required=False, min_value=0, max_value=1)
    explain = serializers.BooleanField(default=True)

    def validate_threshold(self, value):
        import math

        if not math.isfinite(value):
            raise serializers.ValidationError("Threshold must be finite")
        return value

    def to_internal_value(self, data):
        unknown = set(data) - set(self.fields)
        if unknown:
            raise serializers.ValidationError({"detail": "Unknown fields: " + ", ".join(sorted(unknown))})
        return super().to_internal_value(data)


class CompareSerializer(ScoreSerializer):
    model_a = ModelRefSerializer()
    model_b = ModelRefSerializer()

    def validate(self, data):
        if data["model_a"] == data["model_b"]:
            raise serializers.ValidationError("Choose two different exact model versions")
        if "model" in data:
            raise serializers.ValidationError("Use model_a and model_b")
        return data
