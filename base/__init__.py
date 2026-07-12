# 导包
import os           # 用于处理文件路径
import sys          # 用于管理Python解释器的系统路径, 确保自定义模块能被正确导入.


# 1. 获取当前文件所在目录的绝对路径, 即: 当前脚本所在的文件夹.
module_dir = os.path.dirname(os.path.abspath(__file__))

# 2. 获取项目根目录的绝对路径.
project_root = os.path.dirname(module_dir)

# 3. 将模块目录加入系统路径.
if module_dir not in sys.path:
    sys.path.insert(0, module_dir)

# 4. 将项目根目录加入系统路径.
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 5. 导入自定义模块.
from config import Config       # 导入配置解析类
from logger import logger       # 导入初始化好的日志实例
