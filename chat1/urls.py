"""赔偿预测模块 URL 路由。

合并到主项目时，在主 urls.py 中加入:
    path('chat1/', include('chat1.urls')),
"""
from django.urls import path
from . import views

urlpatterns = [
    # 页面入口
    path('compensation-start/', views.compensation_start, name='compensation_start'),

    # API 端点
    path('api/predict/', views.predict, name='predict'),
    path('api/statutory-benchmark/', views.statutory_benchmark, name='statutory_benchmark'),
    path('api/demo-case/', views.demo_case, name='demo_case'),
    path('api/save-comp-field/', views.save_comp_field, name='save_comp_field'),
]
