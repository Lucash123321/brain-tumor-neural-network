from django.contrib import admin

from .models import AnalysisResult


@admin.register(AnalysisResult)
class AnalysisResultAdmin(admin.ModelAdmin):
    list_display = ('id', 'original_name', 'label', 'confidence', 'created_at')
    list_filter = ('label', 'created_at')
    search_fields = ('original_name',)
    readonly_fields = ('created_at',)
