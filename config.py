"""工业网关项目的公共配置。API 密钥仅从环境变量读取。"""
import os
from pathlib import Path

# 项目根目录
BASE_DIR = Path(__file__).resolve().parent


def _read_api_key(name):
    """从环境变量读取密钥，避免含换行的值进入请求头和异常日志。"""
    key = os.getenv(name, "").strip()
    if "\r" in key or "\n" in key:
        return ""
    return key


# 首次导入时读取密钥，缺失时由用到该服务的模块提示。
DEEPSEEK_API_KEY = _read_api_key("DEEPSEEK_API_KEY")
SILICONFLOW_API_KEY = _read_api_key("SILICONFLOW_API_KEY")

# DeepSeek 客户端使用基础地址，硅基流动的两个 HTTP 请求使用完整地址。
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"
SILICONFLOW_EMBEDDINGS_URL = f"{SILICONFLOW_BASE_URL}/embeddings"
SILICONFLOW_RERANK_URL = f"{SILICONFLOW_BASE_URL}/rerank"

# 模型名称
LLM_MODEL = "deepseek-flash"
EMBEDDING_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

# 检索数量上限
VECTOR_TOP_K = 3          # 普通向量检索返回的资料数
RERANK_CANDIDATE_K = 10   # 重排序前召回的候选资料数
RERANK_TOP_N = 3          # 重排序成功或降级后返回的资料数

# 对话记忆（按完整的问答轮数设置）
MEMORY_TRIGGER_ROUNDS = 6      # 未压缩对话达到此轮数时生成摘要
MEMORY_KEEP_ROUNDS = 3         # 保留最近几轮原文，须小于触发轮数
SUMMARY_VERSION = "summary_v2"  # 可选 "summary_v2" 或 "summary_v3"

# 不同任务的思考模式配置
THINKING_CONFIG = {
    "reception": False,
    "expert_answer": True,
    "summary": True,
    "rewrite": True,
    "other": True
}
