from pathlib import Path

from django.conf import settings
from django.shortcuts import get_object_or_404, redirect, render

from ml.predictor import predict
from .forms import ScanUploadForm
from .models import AnalysisResult


def _interpret(label: str, confidence: float) -> dict:
    is_tumor = label == AnalysisResult.LABEL_TUMOR
    if is_tumor and confidence >= 0.85:
        return {
            'level': 'danger',
            'title': 'ОПУХОЛЬ ОБНАРУЖЕНА',
            'message': 'Обнаружены признаки опухоли. Рекомендуется срочная консультация онколога.',
        }
    if is_tumor and confidence >= 0.60:
        return {
            'level': 'warning',
            'title': 'ВОЗМОЖНЫ ПРИЗНАКИ ПАТОЛОГИИ',
            'message': 'Возможны признаки патологии. Рекомендуется консультация специалиста.',
        }
    if is_tumor:
        return {
            'level': 'warning',
            'title': 'НЕОПРЕДЕЛЁННЫЙ РЕЗУЛЬТАТ',
            'message': 'Модель сомневается в результате. Рекомендуется консультация специалиста '
                       'и повторное исследование.',
        }
    return {
        'level': 'success',
        'title': 'ОПУХОЛЬ НЕ ОБНАРУЖЕНА',
        'message': 'Признаки опухоли не обнаружены. Рекомендуется регулярное профилактическое '
                   'обследование.',
    }


def index(request):
    if request.method == 'POST':
        form = ScanUploadForm(request.POST, request.FILES)
        if form.is_valid():
            image = form.cleaned_data['image']
            result = AnalysisResult(
                image=image,
                original_name=image.name,
                file_size=image.size,
                label='',
                confidence=0.0,
            )
            result.save()

            try:
                label, confidence, distribution = predict(
                    Path(result.image.path), Path(settings.ML_MODEL_PATH)
                )
            except FileNotFoundError as exc:
                form.add_error(None, str(exc))
                result.delete()
                return render(request, 'index.html', {'form': form})

            result.label = label
            result.confidence = confidence
            result.distribution = distribution
            result.save(update_fields=['label', 'confidence', 'distribution'])

            return redirect('result', pk=result.pk)
    else:
        form = ScanUploadForm()

    history = AnalysisResult.objects.all()[:10]
    return render(request, 'index.html', {'form': form, 'history': history})


def result(request, pk: int):
    obj = get_object_or_404(AnalysisResult, pk=pk)
    interpretation = _interpret(obj.label, obj.confidence)
    return render(request, 'result.html', {'r': obj, 'interpretation': interpretation})
