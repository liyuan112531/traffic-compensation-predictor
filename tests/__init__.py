"""
测试包的引导模块。

在这里完成两件事，使测试既能用 ``python -m unittest`` 跑，也能用 ``pytest`` 跑：

1. 把仓库根目录加入 ``sys.path``，让 ``inference`` / ``chat1`` 可导入；
2. 初始化 Django 环境，并为测试客户端放行 ``testserver`` 主机名。
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "smartestworld.settings")

import django  # noqa: E402

django.setup()

from django.conf import settings  # noqa: E402

if "testserver" not in settings.ALLOWED_HOSTS:
    settings.ALLOWED_HOSTS = list(settings.ALLOWED_HOSTS) + ["testserver"]
