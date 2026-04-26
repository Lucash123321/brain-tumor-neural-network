from django import forms
from django.core.exceptions import ValidationError

ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png'}
ALLOWED_CONTENT_TYPES = {'image/jpeg', 'image/png'}
MAX_FILE_SIZE = 10 * 1024 * 1024
JPEG_MAGIC = b'\xff\xd8\xff'
PNG_MAGIC = b'\x89PNG\r\n\x1a\n'


class ScanUploadForm(forms.Form):
    image = forms.FileField(
        label='МРТ-снимок',
        widget=forms.ClearableFileInput(attrs={
            'class': 'form-control form-control-lg',
            'accept': 'image/jpeg,image/png',
        }),
    )

    def clean_image(self):
        f = self.cleaned_data['image']

        if f.size > MAX_FILE_SIZE:
            raise ValidationError(
                f'Файл слишком большой ({f.size / 1024 / 1024:.1f} МБ). '
                f'Максимум: {MAX_FILE_SIZE // 1024 // 1024} МБ.'
            )

        ext = ''
        if '.' in f.name:
            ext = '.' + f.name.rsplit('.', 1)[-1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValidationError('Допустимые форматы: JPEG, PNG.')

        if f.content_type and f.content_type not in ALLOWED_CONTENT_TYPES:
            raise ValidationError('Недопустимый MIME-тип файла.')

        head = f.read(8)
        f.seek(0)
        if not (head.startswith(JPEG_MAGIC) or head.startswith(PNG_MAGIC)):
            raise ValidationError('Файл не является корректным JPEG/PNG-изображением.')

        return f
