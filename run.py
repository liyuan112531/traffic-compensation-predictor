"""
run.py —— 一键启动器（跨平台）

设计要点：
  1. 依赖检测用 importlib.util.find_spec（不真正 import，毫秒级完成）
  2. 优先复用已有解释器：若当前环境依赖齐全，直接启动，不建虚拟环境
  3. 虚拟环境创建失败自动回退系统 Python，绝不崩溃退出
  4. 兼容 Anaconda / 官方 Python，兼容 Windows / macOS / Linux

用法：
  python run.py              正常启动
  python run.py --check      环境诊断
  python run.py --no-venv    强制使用当前解释器，不创建虚拟环境
"""
import os
import sys
import socket
import subprocess
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

BANNER = """
================================================================
  基于 ResAtt-MLP 与法条规则的交通事故赔偿智能预测系统
  面向"智慧法院"案件繁简分流的法理同构混合专家系统
================================================================
"""

# (import 名, pip 包名)
REQUIRED = [
    ("django", "Django"),
    ("torch", "torch"),
    ("sklearn", "scikit-learn"),
    ("joblib", "joblib"),
    ("numpy", "numpy"),
]

KEY_FILES = [
    "manage.py",
    "requirements.txt",
    "chat1/views.py",
    "chat1/statutory_engine.py",
    "chat1/templates/chat1/compensation_start.html",
    "inference/feature_builder.py",
    "model_files/task1_final_ens_0.pt",
    "model_files/scaler.pkl",
]


def log(msg=""):
    print(msg, flush=True)


# ============================================================
# 依赖检测（快速，不触发 import）
# ============================================================

def check_deps(python_exe):
    """
    用 find_spec 检测依赖是否安装。
    只查包是否存在，不执行包代码，因此毫秒级返回，
    不会因 import torch 卡住。
    """
    mods = [m for m, _ in REQUIRED]
    code = (
        "import importlib.util, sys\n"
        "missing = []\n"
        "for m in %r:\n"
        "    try:\n"
        "        if importlib.util.find_spec(m) is None:\n"
        "            missing.append(m)\n"
        "    except Exception:\n"
        "        missing.append(m)\n"
        "print('|'.join(missing))\n"
    ) % (mods,)

    try:
        out = subprocess.run(
            [python_exe, "-c", code],
            capture_output=True, text=True, timeout=60,
        )
    except Exception:
        return mods, {}

    if out.returncode != 0:
        return mods, {}

    missing = [m for m in (out.stdout or "").strip().split("|") if m]
    found = {}
    for m, pipname in REQUIRED:
        if m not in missing:
            found[pipname] = get_version(python_exe, m)
    return missing, found


def get_version(python_exe, mod):
    """取模块版本号，失败返回 '?'。"""
    code = (
        "import importlib.metadata as md\n"
        "try:\n"
        "    print(md.version(%r))\n"
        "except Exception:\n"
        "    print('?')\n"
    )
    names = {"sklearn": "scikit-learn", "django": "Django"}
    pkg = names.get(mod, mod)
    try:
        out = subprocess.run([python_exe, "-c", code % pkg],
                             capture_output=True, text=True, timeout=30)
        v = (out.stdout or "").strip()
        return v if v else "?"
    except Exception:
        return "?"


# ============================================================
# 虚拟环境
# ============================================================

def venv_python():
    """返回虚拟环境解释器路径，不存在返回 None。"""
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python"):
        p = ROOT / rel
        if p.exists():
            return p
    return None


def is_same_interpreter(a, b):
    return os.path.normcase(os.path.abspath(str(a))) == \
           os.path.normcase(os.path.abspath(str(b)))


def create_venv():
    """尝试创建虚拟环境，成功返回解释器路径，失败返回 None。"""
    log("[1/5] 正在创建虚拟环境 .venv ...")
    try:
        r = subprocess.run(
            [sys.executable, "-m", "venv", ".venv"],
            capture_output=True, text=True, timeout=300,
        )
    except Exception as e:
        log("      [警告] 调用 venv 模块失败: %s" % e)
        return None

    found = venv_python()
    if found:
        log("      创建成功")
        return str(found)

    log("      [警告] 虚拟环境创建失败")
    if r.stderr:
        lines = [x for x in r.stderr.strip().splitlines() if x.strip()]
        if lines:
            log("             原因: " + lines[-1][:110])
    return None


# ============================================================
# 依赖安装
# ============================================================

def install_deps(python_exe, missing):
    """
    只安装缺失的包，而不是无脑 pip install -r requirements.txt。
    这样可避免 pip 因版本约束去升级已装好的大包（如 torch）。
    """
    names = "、".join(dict(REQUIRED).get(m, m) for m in missing)
    log("[2/5] 缺少依赖: %s" % names)
    log("      开始安装，请稍候...")
    log()

    subprocess.run(
        [python_exe, "-m", "pip", "install", "--upgrade", "pip", "-q"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    # 缺失模块 → pip 包名，带宽松版本约束
    pkg_of = {
        "django": "Django>=4.2,<6.0",
        "torch": "torch>=2.2",
        "sklearn": "scikit-learn>=1.3",
        "joblib": "joblib>=1.3",
        "numpy": "numpy>=1.24",
    }
    targets = [pkg_of[m] for m in missing if m in pkg_of]

    r = subprocess.run([python_exe, "-m", "pip", "install"] + targets)
    if r.returncode != 0:
        log()
        log("[错误] 依赖安装失败。")
        log()
        log("  可尝试使用国内镜像重试：")
        log('  "%s" -m pip install %s '
            '-i https://pypi.tuna.tsinghua.edu.cn/simple'
            % (python_exe, " ".join('"%s"' % t for t in targets)))
        log()
        return False

    log()
    log("      依赖安装完成")
    return True


# ============================================================
# 数据库 / 端口
# ============================================================

def init_db(python_exe):
    """
    确保数据库表结构完整。

    注意：这里不能因为 db.sqlite3 存在就跳过 migrate。
    如果打包时带上了开发者本机的 db.sqlite3，而这个文件是用
    另一个 Django 版本创建的，表结构可能与当前版本的迁移记录
    不一致，启动后访问页面会报 "no such table: django_session"。
    migrate 本身是幂等的，每次跑一遍代价极低，因此始终执行。
    """
    log("[4/5] 正在检查数据库 ...")

    r = subprocess.run(
        [python_exe, "manage.py", "migrate", "--noinput"],
        capture_output=True, text=True,
    )
    if r.returncode == 0:
        log("      数据库已就绪")
        return True

    # 失败时给出原因
    reason = ""
    if r.stderr:
        lines = [x for x in r.stderr.strip().splitlines() if x.strip()]
        if lines:
            reason = lines[-1][:160]

    log("      [警告] 数据库迁移失败")
    if reason:
        log("             " + reason)

    # 常见原因：带了不兼容的旧 db.sqlite3。删掉重建（本模块不存业务数据）
    db = ROOT / "db.sqlite3"
    if db.exists():
        log("      尝试重建数据库文件 ...")
        try:
            db.unlink()
        except Exception as e:
            log("      [错误] 无法删除 db.sqlite3: %s" % e)
            return False

        r2 = subprocess.run(
            [python_exe, "manage.py", "migrate", "--noinput"],
            capture_output=True, text=True,
        )
        if r2.returncode == 0:
            log("      数据库重建完成")
            return True
        log("      [错误] 重建仍然失败，请手动执行: python manage.py migrate")
    return False


def free_port(start=8000, tries=20):
    for p in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    return start


def port_listening(host, port, timeout=0.15):
    """检查端口是否已经在监听（服务是否已就绪）。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        try:
            s.connect((host, port))
            return True
        except OSError:
            return False


def open_browser_when_ready(url, host="127.0.0.1", port=8000,
                            interval=0.15, max_wait=30.0):
    """
    轮询等待服务就绪后立刻打开浏览器。

    相比固定 sleep，这样在服务已经能用时几十毫秒就会弹出页面，
    不会白等。max_wait 只是兜底，防止服务起不来时线程永远挂着。
    """
    def _open():
        waited = 0.0
        while waited < max_wait:
            if port_listening(host, port):
                time.sleep(0.05)      # 服务刚 listen，给它一瞬间完成初始化
                try:
                    webbrowser.open(url)
                except Exception:
                    pass
                return
            time.sleep(interval)
            waited += interval
        # 超时兜底：仍然尝试打开，让用户看到错误页而不是毫无反应
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_open, daemon=True).start()


# ============================================================
# 启动服务
# ============================================================

def run_server(python_exe, skip_install=False):
    missing, found = check_deps(python_exe)

    if missing and not skip_install:
        if not install_deps(python_exe, missing):
            input("\n按回车键退出...")
            return 1
        missing, found = check_deps(python_exe)
        if missing:
            log()
            log("[错误] 安装后仍缺少: %s" % "、".join(missing))
            input("\n按回车键退出...")
            return 1
    elif missing:
        log("[2/5] [警告] 仍缺少依赖: %s" % "、".join(missing))
    else:
        log("[2/5] 依赖已就绪")
        for pkg, ver in found.items():
            log("      %-14s %s" % (pkg, ver))
    log()

    init_db(python_exe)
    log()

    port = free_port(8000)
    url = "http://127.0.0.1:%d/chat1/compensation-start/" % port

    log("[5/5] 启动服务")
    log()
    log("-" * 64)
    log("  访问地址:  %s" % url)
    log("  停止服务:  按 Ctrl + C")
    log("-" * 64)
    log()
    log("  提示：页面右上角「典型案例演示」可一键载入三个预设案例")
    log("        （高支持率刚性案 / 低支持率证据缺失案 / 复杂伤残裁量案）")
    log()
    log("  首次点击「开始智能研判」需加载模型权重，约 2~5 秒")
    log()

    open_browser_when_ready(url, port=port)

    try:
        return subprocess.call([python_exe, "manage.py", "runserver", str(port)])
    except KeyboardInterrupt:
        log("\n服务已停止。")
        return 0


# ============================================================
# 诊断
# ============================================================

def diagnose():
    import platform

    log(BANNER)
    log("环境诊断")
    log("-" * 64)
    log("  操作系统    : %s %s" % (platform.system(), platform.release()))
    log("  Python 版本 : %s" % sys.version.split()[0])
    log("  解释器路径  : %s" % sys.executable)

    if "anaconda" in sys.executable.lower() or "miniconda" in sys.executable.lower():
        log("  环境类型    : Anaconda / Miniconda")

    found_venv = venv_python()
    if found_venv:
        log("  虚拟环境    : 已就绪")
        log("                 %s" % found_venv)
        target = str(found_venv)
    else:
        log("  虚拟环境    : 不存在（首次启动时尝试创建，失败则用系统 Python）")
        target = sys.executable

    log()
    log("  关键文件检查:")
    for f in KEY_FILES:
        p = ROOT / f
        log("    %s %s" % ("[OK]  " if p.exists() else "[缺失]", f))

    log()
    log("  依赖检查（%s）:" % ("虚拟环境" if found_venv else "系统 Python"))
    missing, found = check_deps(target)
    for mod, pipname in REQUIRED:
        if mod in missing:
            log("    [缺失] %s" % pipname)
        else:
            log("    [OK]   %-14s %s" % (pipname, found.get(pipname, "?")))

    log()
    log("-" * 64)
    if not missing:
        log("  结论: 环境就绪，可运行 启动系统.bat 启动服务")
    elif found_venv:
        log("  结论: 虚拟环境缺少依赖，启动脚本会自动安装")
    else:
        log("  结论: 缺少依赖，启动脚本会自动安装到当前 Python 环境")
    log()
    return 0


# ============================================================
# 主流程
# ============================================================

def main():
    no_venv = "--no-venv" in sys.argv

    log(BANNER)
    log("[1/5] 当前解释器: %s" % sys.executable)
    log("      Python 版本: %s" % sys.version.split()[0])
    log()

    # ---- 情况 A：当前解释器依赖齐全 → 直接用，不折腾虚拟环境 ----
    missing_now, found_now = check_deps(sys.executable)
    if not missing_now:
        log("      当前环境依赖齐全，直接使用（不创建虚拟环境）")
        log()
        return run_server(sys.executable)

    log("      当前环境缺少: %s" %
        "、".join(dict(REQUIRED).get(m, m) for m in missing_now))
    log()

    # ---- 情况 B：强制不用虚拟环境 ----
    if no_venv:
        log("      已指定 --no-venv，依赖将安装到当前环境")
        log()
        return run_server(sys.executable)

    # ---- 情况 B2：当前环境已有重型依赖（如 torch）→ 直接补齐，不建虚拟环境 ----
    # 新建的 venv 默认不继承 site-packages，会重复下载数百 MB 的 torch，
    # 因此在已有 torch 的环境里（Anaconda 常见）优先就地补装缺失包。
    if "torch" not in missing_now:
        log("      检测到当前环境已安装 torch，将就地补齐缺失依赖")
        log("      （避免新建虚拟环境重复下载数百 MB 的 torch）")
        log()
        return run_server(sys.executable)

    # ---- 情况 C：已有虚拟环境 → 委托给它 ----
    existing = venv_python()
    if existing and not is_same_interpreter(existing, sys.executable):
        log("      切换至虚拟环境运行")
        log()
        try:
            return subprocess.call([str(existing), str(ROOT / "run.py")]
                                   + [a for a in sys.argv[1:] if a != "--check"])
        except KeyboardInterrupt:
            return 0

    # ---- 情况 D：尝试创建虚拟环境 ----
    created = create_venv()
    if created and not is_same_interpreter(created, sys.executable):
        log()
        log("      切换至虚拟环境运行")
        log()
        try:
            return subprocess.call([created, str(ROOT / "run.py")]
                                   + [a for a in sys.argv[1:] if a != "--check"])
        except KeyboardInterrupt:
            return 0

    # ---- 情况 E：创建失败 → 回退系统 Python ----
    log("      [回退] 使用系统 Python 安装依赖")
    log()
    return run_server(sys.executable)


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(diagnose())
    sys.exit(main())
