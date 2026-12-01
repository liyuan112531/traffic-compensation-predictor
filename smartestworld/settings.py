"""
Django settings for SmartestWorld - 赔偿预测模块 (Compensation Prediction Module).

这个模块设计为可独立运行，也可合并到主项目中。
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# ========================================
# 安全配置
# ========================================
# 演示用途：SECRET_KEY 从环境变量读取，未设置时回退到本地开发用的占位值。
# 部署到任何可公开访问的环境前务必设置 DJANGO_SECRET_KEY。
SECRET_KEY = os.environ.get(
    'DJANGO_SECRET_KEY',
    'django-insecure-local-development-only-do-not-use-in-production',
)

# 本地演示默认开启 DEBUG；对外部署时设置 DJANGO_DEBUG=0
DEBUG = os.environ.get('DJANGO_DEBUG', '1') == '1'

ALLOWED_HOSTS = ['127.0.0.1', 'localhost']

# ========================================
# 应用注册
# ========================================
INSTALLED_APPS = [
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'chat1',  # 赔偿预测模块
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'smartestworld.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
            ],
        },
    },
]

WSGI_APPLICATION = 'smartestworld.wsgi.application'

# ========================================
# 数据库（本模块无需持久化，使用内存SQLite）
# ========================================
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',
    }
}

# ========================================
# 国际化
# ========================================
LANGUAGE_CODE = 'zh-hans'
TIME_ZONE = 'Asia/Shanghai'
USE_I18N = True
USE_TZ = True

# ========================================
# 静态文件
# ========================================
STATIC_URL = '/static/'
STATICFILES_DIRS = [
    BASE_DIR / 'static',
]
STATIC_ROOT = BASE_DIR / 'staticfiles'

# ========================================
# 模型文件路径（ResAtt-MLP 权重 + Scaler）
# ========================================
MODEL_FILES_DIR = BASE_DIR / 'model_files'

# 默认主键类型
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'
