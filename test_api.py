"""
API 连通性测试脚本
用法: python test_api.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
import dashscope
from dashscope import Generation

# 通过 config 安全获取 API Key（环境变量或 .env 文件）
dashscope.api_key = config.api_key

response = Generation.call(
    model=config.model_name,
    prompt='你好，请简单介绍一下你自己。',
    result_format='message'
)

print(f"状态码: {response.status_code}")
if response.status_code == 200:
    content = response.output.choices[0].message.content
    print(f"输出: {content[:200]}...")
    print(f"usage: input_tokens={response.usage.input_tokens}, output_tokens={response.usage.output_tokens}")
else:
    print(f"错误: {response.message}")
