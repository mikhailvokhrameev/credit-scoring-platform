from django.conf import settings
from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):
    dependencies = [("api", "0009_delete_clientfeature_alter_experiment_options_and_more")]

    operations = [
        migrations.AlterField(
            model_name="experiment",
            name="user",
            field=models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.CASCADE, related_name="experiments", to=settings.AUTH_USER_MODEL),
        ),
    ]
