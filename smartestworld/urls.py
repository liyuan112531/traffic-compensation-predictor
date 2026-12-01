"""SmartestWorld URL Configuration - 赔偿预测模块."""

from django.urls import path, include

urlpatterns = [
    # 赔偿预测模块 - 对应现有网站的 /chat1/ 命名空间
    path('chat1/', include('chat1.urls')),
]
