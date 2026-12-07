from django.contrib.auth.models import AbstractUser
from django.db import models


class User(AbstractUser):
    username = models.CharField(max_length=150, unique=True)  # Login
    email = models.EmailField(unique=True)
    sk_id_curr = models.IntegerField(null=True, blank=True)

    USERNAME_FIELD = "email"
    REQUIRED_FIELDS = ["username"]

    def __str__(self):
        return self.email


class Experiment(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="experiments", null=True, blank=True)
    sk_id_curr = models.IntegerField()
    experiment_type = models.CharField(
        max_length=10, choices=[("single", "Single"), ("compare", "Compare")], default="single"
    )
    results = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)

    def save(self, *args, **kwargs):
        if not self._state.adding:
            raise ValueError("Calculated experiments are immutable")
        return super().save(*args, **kwargs)
