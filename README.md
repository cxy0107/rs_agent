# 遥感影像智能解译 Agent

一个基于 **LLM + RAG + Agent** 的遥感专业知识检索与分析原型。用户可以通过自然语言提出任务，由 Agent 自动调用本地知识库和遥感分析工具，并在 Gradio Web 界面中展示回答、工具调用过程及运行状态。

> 当前版本主要用于工作流验证。NDVI、NDWI、水体提取和波段统计使用程序生成的模拟 NumPy 数据，暂不支持上传或分析真实遥感影像。

## 主要功能

- 遥感专业知识检索与问答
- Agent 自动理解任务并选择工具
- 模拟影像 NDVI、NDWI 计算
- 基于 NDWI 阈值的水体提取
- NIR、Red、Green 波段统计
- 多轮对话记忆和工具调用轨迹展示
- 提示词注入检测、敏感信息脱敏和审计记录
- Gradio 可视化交互界面

## 环境要求

- Python 3.11（推荐）
- 可访问的 OpenAI API 兼容模型服务
- Windows PowerShell 或其他命令行环境

## 安装依赖

```powershell
cd D:\rs_agent
pip install -r requirements.txt
```

建议在 Python 虚拟环境或 Conda 环境中安装。

## 配置模型

在项目根目录的 `.env` 中配置：

```env
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://your-compatible-endpoint/v1
```

请勿公开或提交真实 API Key。当前使用的模型名称可在 `src/config.py` 中调整。

## 启动系统

```powershell
cd D:\rs_agent
python -m src.app
```

启动成功后，在浏览器访问：

```text
http://127.0.0.1:7860
```

## 使用示例

可以在对话框中输入：

```text
请检索知识库并解释 NDVI 的公式和典型应用。
```

```text
请计算内置模拟影像的 NDWI，并以 0 为阈值提取水体。
```

```text
请统计模拟影像的 NIR 波段，并解释计算结果。
```

也可以在 Python 代码中调用 Agent：

```python
from src.agent import run_agent

result = run_agent(
    "请解释 NDVI，并计算内置模拟影像的 NDVI。",
    session_id="demo-session",
)

print(result["answer"])
print(result["tool_trace"])
```

## 安全说明

系统会检查异常输入和常见提示词注入请求，对输出中的密钥、令牌等敏感内容进行脱敏，并限制 Agent 只能调用已注册的分析工具。这些措施适用于原型演示，生产环境仍需补充身份认证、权限管理、速率限制和安全监控。

## 当前限制

- 不支持读取和处理真实 GeoTIFF 等遥感文件
- 不支持卫星数据检索、下载及预处理
- 不支持坐标系、AOI、重投影和栅格裁剪
- 不支持导出真实分析影像、专题图或业务报告
- 当前 Web 影像预览和数值结果均为模拟演示

