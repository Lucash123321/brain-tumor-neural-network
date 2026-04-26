import uuid
from pathlib import Path

from django.db import models


def upload_to(instance, filename: str) -> str:
    ext = Path(filename).suffix.lower() or '.jpg'
    return f'scans/{uuid.uuid4().hex}{ext}'


class AnalysisResult(models.Model):
    LABEL_TUMOR = 'tumor'
    LABEL_NORMAL = 'normal'

    image = models.ImageField(upload_to=upload_to, verbose_name='Снимок')
    original_name = models.CharField(max_length=255, verbose_name='Исходное имя файла')
    file_size = models.PositiveIntegerField(verbose_name='Размер файла, байт')
    label = models.CharField(max_length=32, verbose_name='Класс')
    confidence = models.FloatField(verbose_name='Уверенность')
    distribution = models.JSONField(default=dict, verbose_name='Распределение вероятностей')
    created_at = models.DateTimeField(auto_now_add=True, verbose_name='Время анализа')

    class Meta:
        ordering = ['-created_at']
        verbose_name = 'Результат анализа'
        verbose_name_plural = 'Результаты анализа'

    def __str__(self) -> str:
        return f'{self.original_name} → {self.label} ({self.confidence:.2%})'

    @property
    def is_tumor(self) -> bool:
        return self.label == self.LABEL_TUMOR

    @property
    def confidence_percent(self) -> float:
        return round(self.confidence * 100, 2)
