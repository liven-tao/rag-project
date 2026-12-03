"""让 tests/ 里的测试能 import 到 app 包（把项目根目录加进 sys.path）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
