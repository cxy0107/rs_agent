"""Gradio interface for the remote-sensing Agent."""

from __future__ import annotations

import html
import os
import uuid
from collections.abc import Generator
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "1"
GRADIO_TEMP_DIR = ARTIFACT_DIR / "gradio_tmp"
GRADIO_TEMP_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("GRADIO_TEMP_DIR", str(GRADIO_TEMP_DIR))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import gradio as gr

from src.agent import AgentExecutionError, run_agent
from src.config import MODEL_NAME


ChatHistory = list[dict[str, Any]]

TOOL_LABELS = {
    "retrieve_remote_sensing_knowledge": "RAG 知识检索",
    "calculate_sample_ndvi": "NDVI 计算",
    "calculate_sample_ndwi": "NDWI 计算",
    "extract_sample_water": "水体提取",
    "calculate_sample_band_statistics": "波段统计",
}

EXAMPLE_PROMPTS = (
    "请计算内置模拟影像的 NDVI，并解释植被覆盖情况。",
    "请计算内置模拟影像的 NDWI，再以 0 为阈值提取水体。",
    "请检索知识库解释 NDVI 的公式、取值范围和典型应用。",
)

WELCOME_HISTORY: ChatHistory = [
    {
        "role": "assistant",
        "content": (
            "你好，我是 **遥感影像智能解译 Agent**。你可以直接描述分析任务，"
            "我会展示任务阶段，按需调用本地知识库和遥感分析工具，并标注数据限制。\n\n"
            "当前原型支持：**NDVI / NDWI / 水体提取 / 波段统计 / 遥感知识问答**。"
        ),
    }
]

SCENE_HTML = """
<section class="scene-shell" aria-label="模拟遥感影像预览">
  <div class="scene-head">
    <div class="scene-title">影像<span>预览</span></div>
    <div class="layer-tabs" aria-label="当前图层">
      <span class="active">RGB 真彩</span><span>NDVI</span><span>MNDWI</span>
    </div>
    <div class="scene-legend"><span>-1.0</span><i></i><span>1.0</span></div>
  </div>
  <div class="scene-stage">
    <svg viewBox="0 0 760 470" preserveAspectRatio="xMidYMid slice" role="img" aria-label="内置模拟遥感场景">
      <defs>
        <linearGradient id="terrain" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#d7e0ca"/><stop offset="0.48" stop-color="#a9bd91"/>
          <stop offset="1" stop-color="#829f71"/>
        </linearGradient>
        <linearGradient id="river" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#4a93d4"/><stop offset="1" stop-color="#155a99"/>
        </linearGradient>
        <pattern id="fields" width="54" height="42" patternUnits="userSpaceOnUse" patternTransform="rotate(-13)">
          <rect width="54" height="42" fill="none" stroke="#eef3e9" stroke-width="4" opacity=".58"/>
          <path d="M0 21H54 M27 0V42" stroke="#6f8f64" stroke-width="1" opacity=".38"/>
        </pattern>
      </defs>
      <rect width="760" height="470" fill="url(#terrain)"/>
      <rect width="760" height="470" fill="url(#fields)"/>
      <path d="M-20 86 C96 54 146 114 224 121 C313 128 363 54 455 78 C550 103 608 197 782 160 L782 294 C629 329 557 238 468 222 C363 204 300 291 191 267 C102 247 45 189 -20 211Z" fill="url(#river)" opacity=".93"/>
      <path d="M-20 86 C96 54 146 114 224 121 C313 128 363 54 455 78 C550 103 608 197 782 160" fill="none" stroke="#0e2740" stroke-width="2" stroke-dasharray="8 6" opacity=".8"/>
      <path d="M-20 211 C45 189 102 247 191 267 C300 291 363 204 468 222 C557 238 629 329 782 294" fill="none" stroke="#0e2740" stroke-width="2" stroke-dasharray="8 6" opacity=".8"/>
      <g fill="#0e6b2b" opacity=".72">
        <path d="M40 26L190 18 207 82 118 99 30 67Z"/>
        <path d="M505 22L706 14 730 104 622 121 532 91Z"/>
        <path d="M32 305L202 284 235 425 82 454 18 390Z"/>
        <path d="M484 306L725 286 751 452 538 460 463 392Z"/>
      </g>
      <g fill="#3fa84e" opacity=".5">
        <path d="M222 12L410 18 438 69 344 110 221 83Z"/>
        <path d="M247 310L435 268 474 446 287 459Z"/>
      </g>
      <g stroke="#d14a2e" stroke-width="2" fill="none">
        <rect x="590" y="334" width="82" height="64" rx="3"/>
        <path d="M631 334V398M590 366H672"/><circle cx="424" cy="184" r="8" fill="#d14a2e"/>
      </g>
      <g font-family="Arial,sans-serif" font-size="12" font-weight="700" fill="#d14a2e">
        <text x="437" y="180">样点 A-03</text><text x="582" y="419">监测区 B</text>
      </g>
      <g stroke="#95a8bd" stroke-width=".7" stroke-dasharray="4 7" opacity=".62">
        <path d="M152 0V470M304 0V470M456 0V470M608 0V470"/>
        <path d="M0 94H760M0 188H760M0 282H760M0 376H760"/>
      </g>
    </svg>
    <div class="layer-box">
      <span><i class="swatch water"></i>水体边界</span>
      <span><i class="swatch vegetation"></i>植被覆盖</span>
      <span><i class="swatch sample"></i>矢量标注</span>
    </div>
    <div class="scene-note">当前分析对象 · 内置模拟影像</div>
    <div class="scene-coords">30.2651°N&nbsp;&nbsp;120.1543°E</div>
    <div class="scene-scale"><i></i><span>500 m</span></div>
  </div>
</section>
"""

RESULTS_HTML = """
<section class="result-strip" aria-label="当前数据概览">
  <article class="result-card active">
    <div class="card-band ndvi"></div>
    <div class="card-top"><span>NDVI</span><small>植被指数</small></div>
    <div class="card-metrics"><strong>0.24</strong><span>模拟均值</span></div>
    <div class="card-foot"><span class="up">预加载概览</span><em>可在对话中重算</em></div>
  </article>
  <article class="result-card">
    <div class="card-band water"></div>
    <div class="card-top"><span>NDWI</span><small>水体指数</small></div>
    <div class="card-metrics"><strong>46.5%</strong><span>阈值 0 像元比</span></div>
    <div class="card-foot"><span>预加载概览</span><em>可调整阈值</em></div>
  </article>
  <article class="result-card">
    <div class="card-band rag"></div>
    <div class="card-top"><span>RAG</span><small>专业知识库</small></div>
    <div class="card-metrics"><strong>13</strong><span>本地文档</span></div>
    <div class="card-foot"><span>来源可追溯</span><em>检索就绪</em></div>
  </article>
</section>
"""

SCOPE_HTML = """
<section class="scope-panel" aria-label="原型能力范围">
  <div><strong>当前可用</strong><span>自然语言分析 · 本地 RAG · 模拟影像工具 · 多轮追问</span></div>
  <div><strong>后续接入</strong><span>真实影像上传 · 坐标自动取数 · PDF / Word 报告</span></div>
</section>
"""

CSS = """
:root {
    --geo-bg: #f4f7fb; --geo-surface: #ffffff; --geo-soft: #eaf0f8;
    --geo-soft-2: #dce6f2; --geo-line: #d6e0ec; --geo-ink: #0e2740;
    --geo-ink-2: #3a5572; --geo-muted: #6b829e; --geo-faint: #95a8bd;
    --geo-blue: #1e6fb8; --geo-blue-dark: #155a99; --geo-blue-soft: #e8f1fa;
    --geo-teal: #0e9aa8; --geo-green-dark: #0e6b2b; --geo-amber: #d98a1c;
    --geo-red: #d14a2e; --geo-radius: 5px; --geo-radius-lg: 9px;
    --geo-shadow: 0 1px 3px rgba(14,39,64,.06),0 4px 16px rgba(14,39,64,.05);
}
* { letter-spacing: 0 !important; }
body { background: var(--geo-bg) !important; }
.gradio-container { max-width: none !important; min-height: 100vh !important; margin: 0 !important; padding: 0 !important; background: var(--geo-bg) !important; color: var(--geo-ink) !important; font-family: Arial,"Microsoft YaHei",sans-serif !important; }
#app-shell { gap: 0 !important; min-height: 100vh; }
#topbar { height: 52px; display: flex; align-items: center; gap: 14px; padding: 0 18px; background: var(--geo-surface); border-bottom: 1px solid var(--geo-line); }
.brand { display: flex; align-items: center; gap: 10px; }
.brand-mark { width: 27px; height: 27px; border-radius: var(--geo-radius); position: relative; background: linear-gradient(90deg,#1e6fb8 0%,#b4c34a 45%,#3fa84e 75%,#0e6b2b 100%); }
.brand-mark::after { content: ""; position: absolute; inset: 5px; border: 3px solid white; border-left-color: transparent; border-radius: 50%; transform: rotate(-35deg); }
.brand-name { font-size: 16px; font-weight: 700; color: var(--geo-ink); }
.brand-name b { color: var(--geo-blue); }
.top-divider { width: 1px; height: 23px; background: var(--geo-line); }
.scene-meta { display: flex; align-items: center; gap: 7px; font: 11px Consolas,monospace; color: var(--geo-muted); }
.scene-meta b { color: var(--geo-ink-2); font-weight: 500; }
.online-chip { margin-left: auto; display: flex; align-items: center; gap: 7px; padding: 5px 10px; border: 1px solid var(--geo-line); border-radius: var(--geo-radius); font: 11px Consolas,monospace; color: var(--geo-ink-2); }
.online-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--geo-teal); box-shadow: 0 0 0 4px rgba(14,154,168,.12); }
#workspace { gap: 0 !important; align-items: stretch; min-height: calc(100vh - 52px); }
#viewer-column { min-width: 0 !important; background: var(--geo-surface); border-left: 1px solid var(--geo-line); padding: 0 !important; gap: 0 !important; }
#assistant-column { min-width: 390px !important; background: var(--geo-bg); padding: 0 !important; gap: 0 !important; }
.scene-shell { height: calc(100vh - 288px); min-height: 410px; display: flex; flex-direction: column; background: var(--geo-surface); }
.scene-head { min-height: 50px; display: flex; align-items: center; gap: 14px; padding: 8px 18px; border-bottom: 1px solid var(--geo-line); }
.scene-title { font-size: 13px; font-weight: 700; white-space: nowrap; }
.scene-title span { color: var(--geo-blue); }
.layer-tabs { display: flex; gap: 2px; padding: 2px; background: var(--geo-soft); border: 1px solid var(--geo-line); border-radius: var(--geo-radius); }
.layer-tabs span { padding: 5px 10px; border-radius: 3px; font: 11px Consolas,monospace; color: var(--geo-muted); white-space: nowrap; }
.layer-tabs .active { color: var(--geo-blue); background: var(--geo-surface); box-shadow: 0 1px 2px rgba(14,39,64,.08); }
.scene-legend { margin-left: auto; display: flex; align-items: center; gap: 7px; font: 10px Consolas,monospace; color: var(--geo-muted); }
.scene-legend i { width: 108px; height: 8px; border-radius: 2px; background: linear-gradient(90deg,#1e6fb8,#b4c34a,#3fa84e,#0e6b2b); }
.scene-stage { position: relative; flex: 1; min-height: 0; overflow: hidden; background: #e5edf3; }
.scene-stage > svg { display: block; width: 100%; height: 100%; }
.layer-box { position: absolute; top: 12px; left: 12px; display: flex; flex-direction: column; gap: 7px; padding: 9px 11px; background: rgba(255,255,255,.92); border: 1px solid var(--geo-line); border-radius: var(--geo-radius); box-shadow: var(--geo-shadow); }
.layer-box span { display: flex; align-items: center; gap: 7px; font: 10px Consolas,monospace; color: var(--geo-ink-2); }
.swatch { width: 10px; height: 10px; border-radius: 2px; display: block; }
.swatch.water { background: var(--geo-blue); } .swatch.vegetation { background: var(--geo-green-dark); } .swatch.sample { background: var(--geo-red); }
.scene-note { position: absolute; top: 12px; right: 12px; padding: 5px 8px; background: rgba(255,255,255,.9); border: 1px solid var(--geo-line); border-radius: 3px; color: var(--geo-red); font: 10px Consolas,monospace; }
.scene-coords { position: absolute; left: 14px; bottom: 10px; color: var(--geo-ink-2); font: 10px Consolas,monospace; }
.scene-scale { position: absolute; right: 14px; bottom: 10px; display: flex; align-items: center; gap: 7px; color: var(--geo-ink-2); font: 10px Consolas,monospace; }
.scene-scale i { display: block; width: 52px; height: 2px; background: var(--geo-ink); border-left: 2px solid var(--geo-ink); border-right: 2px solid var(--geo-ink); }
.result-strip { min-height: 236px; display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); gap: 12px; padding: 14px 18px 16px; border-top: 1px solid var(--geo-line); background: var(--geo-surface); }
.result-card { position: relative; min-width: 0; padding: 15px 14px 12px; overflow: hidden; background: var(--geo-soft); border: 1px solid var(--geo-line); border-radius: var(--geo-radius-lg); }
.result-card.active { border-color: var(--geo-blue); box-shadow: 0 0 0 1px var(--geo-blue); }
.card-band { position: absolute; inset: 0 0 auto; height: 5px; }
.card-band.ndvi { background: linear-gradient(90deg,#b4c34a,#3fa84e,#0e6b2b); } .card-band.water { background: linear-gradient(90deg,#4a93d4,#1e6fb8,#155a99); } .card-band.rag { background: linear-gradient(90deg,#1e6fb8,#0e9aa8); }
.card-top { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-top: 4px; }
.card-top span { font: 700 13px Consolas,monospace; } .card-top small { color: var(--geo-muted); font-size: 10px; }
.card-metrics { margin: 19px 0 17px; display: flex; flex-direction: column; } .card-metrics strong { font-size: 28px; } .card-metrics span { margin-top: 3px; color: var(--geo-muted); font-size: 11px; }
.card-foot { display: flex; justify-content: space-between; align-items: center; gap: 6px; padding-top: 10px; border-top: 1px solid var(--geo-line); font-size: 10px; color: var(--geo-muted); }
.card-foot .up { color: var(--geo-green-dark); } .card-foot em { padding: 2px 5px; border-radius: 3px; background: var(--geo-surface); border: 1px solid var(--geo-line); color: var(--geo-blue); font-style: normal; white-space: nowrap; }
#chat-header { min-height: 51px; display: flex; align-items: center; padding: 0 16px; border-bottom: 1px solid var(--geo-line); background: var(--geo-surface); }
.chat-heading { font-size: 13px; font-weight: 700; } .chat-heading b { color: var(--geo-blue); } .chat-session { margin-left: auto; color: var(--geo-faint); font: 10px Consolas,monospace; }
#workflow-panel { padding: 10px 16px !important; background: var(--geo-surface); border-bottom: 1px solid var(--geo-line); }
.workflow { display: grid; grid-template-columns: repeat(4,minmax(0,1fr)); gap: 6px; }
.workflow-step { position: relative; min-width: 0; padding: 8px 7px 8px 29px; border: 1px solid var(--geo-line); border-radius: var(--geo-radius); background: var(--geo-bg); }
.workflow-step::before { content: attr(data-index); position: absolute; left: 8px; top: 8px; width: 14px; height: 14px; display: grid; place-items: center; border-radius: 50%; background: var(--geo-soft-2); color: var(--geo-muted); font: 9px Consolas,monospace; }
.workflow-step strong,.workflow-step span { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; } .workflow-step strong { font-size: 10px; } .workflow-step span { margin-top: 2px; color: var(--geo-faint); font-size: 9px; }
.workflow-step.active { border-color: var(--geo-blue); background: var(--geo-blue-soft); } .workflow-step.active::before { background: var(--geo-blue); color: white; }
.workflow-step.done { border-color: rgba(14,154,168,.45); background: rgba(14,154,168,.07); } .workflow-step.done::before { content: "✓"; background: var(--geo-teal); color: white; }
.workflow-step.blocked { border-color: rgba(217,138,28,.55); } .workflow-step.blocked::before { content: "!"; background: var(--geo-amber); color: white; }
.workflow-step.failed { border-color: rgba(209,74,46,.5); } .workflow-step.failed::before { content: "×"; background: var(--geo-red); color: white; }
#chatbot { height: calc(100vh - 486px) !important; min-height: 285px !important; border: 0 !important; border-radius: 0 !important; background: var(--geo-bg) !important; }
#chatbot .message { border-radius: var(--geo-radius-lg) !important; font-size: 13px !important; line-height: 1.6 !important; }
#runtime-panel { padding: 11px 16px 9px !important; gap: 8px !important; background: var(--geo-surface); border-top: 1px solid var(--geo-line); border-bottom: 1px solid var(--geo-line); }
#runtime-row { gap: 8px !important; }
.status-box { min-height: 48px; display: flex; align-items: flex-start; gap: 9px; padding: 9px 10px; background: var(--geo-soft); border: 1px solid var(--geo-line); border-left-width: 3px; border-radius: var(--geo-radius); }
.status-box.ready { border-left-color: var(--geo-teal); } .status-box.running { border-left-color: var(--geo-blue); } .status-box.blocked { border-left-color: var(--geo-amber); } .status-box.failed { border-left-color: var(--geo-red); }
.status-dot { width: 7px; height: 7px; margin-top: 5px; flex: 0 0 7px; border-radius: 50%; background: var(--geo-teal); }
.status-copy strong,.status-copy span { display: block; } .status-copy strong { font-size: 12px; } .status-copy span { margin-top: 1px; color: var(--geo-muted); font-size: 10px; }
.runtime-field { min-width: 90px !important; } .runtime-field label { font: 10px Consolas,monospace !important; color: var(--geo-muted) !important; } .runtime-field input,.runtime-field textarea { min-height: 30px !important; padding: 4px 7px !important; background: var(--geo-soft) !important; border-color: var(--geo-line) !important; font: 10px Consolas,monospace !important; }
.tool-trace { min-height: 39px; padding: 7px 9px; border: 1px solid var(--geo-line); border-radius: var(--geo-radius); background: var(--geo-soft); }
.tool-trace p,.tool-trace li { margin: 0 !important; font-size: 10px !important; }
#actions-panel { padding: 11px 16px 14px !important; gap: 9px !important; background: var(--geo-surface); }
.actions-label { display: flex; align-items: center; gap: 8px; color: var(--geo-muted); font-size: 11px; font-weight: 700; } .actions-label::after { content: ""; flex: 1; height: 1px; background: var(--geo-line); }
#quick-row { gap: 8px !important; } #quick-row button { min-height: 42px; padding: 7px 9px !important; border-radius: var(--geo-radius) !important; border-color: var(--geo-line) !important; background: var(--geo-soft) !important; color: var(--geo-ink-2) !important; font-size: 11px !important; }
#composer { align-items: end; gap: 8px !important; } #message-box textarea { min-height: 44px !important; max-height: 100px !important; padding: 10px 12px !important; background: var(--geo-soft) !important; border-color: var(--geo-line) !important; font-size: 13px !important; }
#send-button,#clear-button { min-width: 64px !important; height: 43px !important; border-radius: var(--geo-radius) !important; } #send-button { background: var(--geo-blue) !important; border-color: var(--geo-blue) !important; }
.scope-panel { display: grid; grid-template-columns: 1fr 1fr; gap: 1px; background: var(--geo-line); border-top: 1px solid var(--geo-line); } .scope-panel > div { padding: 10px 14px; background: var(--geo-surface); } .scope-panel strong,.scope-panel span { display: block; } .scope-panel strong { font-size: 10px; } .scope-panel span { margin-top: 3px; color: var(--geo-muted); font-size: 9px; }
footer { display: none !important; }
@media (max-width:1050px) { #workspace { flex-direction: column !important; } #viewer-column,#assistant-column { width:100% !important; min-width:0 !important; } #viewer-column { border-left:0; border-top:1px solid var(--geo-line); } .scene-shell { height:560px; min-height:0; } #chatbot { height:520px !important; } }
@media (max-width:650px) { #topbar { height:auto; min-height:54px; padding:9px 12px; flex-wrap:wrap; } .top-divider,.scene-meta { display:none; } .scene-shell { height:480px; } .scene-legend { display:none; } .result-strip { grid-template-columns:1fr; padding:10px; } #chatbot { height:460px !important; min-height:360px !important; } .workflow { grid-template-columns:1fr 1fr; } .scope-panel { grid-template-columns:1fr; } #runtime-row { flex-wrap:wrap; } #quick-row { flex-direction:column !important; } #composer { flex-wrap:wrap; } #message-box { min-width:100% !important; } }
"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    secondary_hue=gr.themes.colors.emerald,
    neutral_hue=gr.themes.colors.gray,
    radius_size=gr.themes.sizes.radius_sm,
    font=["Arial", "Microsoft YaHei", "sans-serif"],
)


def _status_html(kind: str, title: str, detail: str) -> str:
    safe_kind = kind if kind in {"ready", "running", "blocked", "failed"} else "ready"
    return (
        f'<div class="status-box {safe_kind}"><span class="status-dot"></span>'
        f'<div class="status-copy"><strong>{html.escape(title)}</strong>'
        f"<span>{html.escape(detail)}</span></div></div>"
    )


def _workflow_html(state: str = "ready") -> str:
    definitions = (("识别需求", "Intent"), ("知识检索", "RAG"), ("工具执行", "Tools"), ("结果整合", "Answer"))
    state_classes = {
        "ready": ("active", "", "", ""),
        "running": ("done", "active", "active", ""),
        "completed": ("done", "done", "done", "done"),
        "blocked": ("blocked", "", "", ""),
        "failed": ("done", "failed", "failed", ""),
    }
    classes = state_classes.get(state, state_classes["ready"])
    steps = [
        f'<div class="workflow-step {css_class}" data-index="{index}"><strong>{title}</strong><span>{subtitle}</span></div>'
        for index, ((title, subtitle), css_class) in enumerate(zip(definitions, classes), 1)
    ]
    return '<div class="workflow">' + "".join(steps) + "</div>"


def _format_tool_trace(trace: list[str] | None) -> str:
    if not trace:
        return "尚未调用工具"
    return " · ".join(html.escape(TOOL_LABELS.get(name, name)) for name in trace)


def _chat(
    message: str,
    history: ChatHistory | None,
    session_id: str | None,
) -> Generator[tuple[ChatHistory, str, str, str, str, str, str, str], None, None]:
    current_history = list(history or WELCOME_HISTORY)
    clean_message = (message or "").strip()
    current_session = session_id or uuid.uuid4().hex
    short_session = current_session[:8].upper()

    if not clean_message:
        yield current_history, "", current_session, _status_html("blocked", "等待输入", "请输入遥感问题或分析任务。"), short_session, "尚未调用工具", "-", _workflow_html("blocked")
        return

    pending_history = [*current_history, {"role": "user", "content": clean_message}]
    yield pending_history, "", current_session, _status_html("running", "Agent 处理中", "正在规划任务并选择工具。"), short_session, "等待工具路由...", "计时中", _workflow_html("running")

    try:
        result = run_agent(clean_message, session_id=current_session)
        status = str(result.get("status", "failed"))
        answer = str(result.get("answer", "Agent 未返回回答。"))
        trace = list(result.get("tool_trace", []))
        elapsed_ms = float(result.get("elapsed_ms", 0.0))
        if status == "completed":
            status_panel = _status_html("ready", "任务完成", "结果与工具轨迹已返回。")
        elif status == "blocked":
            status_panel = _status_html("blocked", "请求已拦截", "安全护栏阻止了本次请求。")
        else:
            status_panel = _status_html("failed", "任务未完成", "请检查模型或知识库状态。")
        yield [*pending_history, {"role": "assistant", "content": answer}], "", current_session, status_panel, short_session, _format_tool_trace(trace), f"{elapsed_ms / 1000:.2f} s", _workflow_html("completed" if status == "completed" else status)
    except AgentExecutionError:
        yield [*pending_history, {"role": "assistant", "content": "模型服务暂时不可用，任务未完成。请稍后重试。"}], "", current_session, _status_html("failed", "服务调用失败", "模型服务暂时不可用。"), short_session, "未完成工具链", "-", _workflow_html("failed")
    except Exception as exc:
        yield [*pending_history, {"role": "assistant", "content": f"界面处理失败（{type(exc).__name__}），请稍后重试。"}], "", current_session, _status_html("failed", "界面处理失败", "本次会话仍可继续使用。"), short_session, "未调用工具", "-", _workflow_html("failed")


def _clear_chat() -> tuple[ChatHistory, str, None, str, str, str, str, str]:
    return list(WELCOME_HISTORY), "", None, _status_html("ready", "系统就绪", "等待新的遥感分析任务。"), "NEW", "尚未调用工具", "-", _workflow_html("ready")


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="遥感影像智能解译 Agent", fill_width=True) as demo:
        session_state = gr.State(value=None)
        with gr.Column(elem_id="app-shell"):
            gr.HTML(
                f'<header id="topbar"><div class="brand"><div class="brand-mark"></div><div class="brand-name">遥感影像智能解译 Agent</div></div>'
                f'<div class="top-divider"></div><div class="scene-meta"><span class="online-dot"></span><span>SCENE</span><b>SIMULATED_RS_001</b></div>'
                f'<div class="online-chip"><span class="online-dot"></span>{html.escape(MODEL_NAME)} · AGENT READY</div></header>'
            )
            with gr.Row(elem_id="workspace"):
                with gr.Column(scale=4, min_width=390, elem_id="assistant-column"):
                    gr.HTML('<div id="chat-header"><div class="chat-heading">解译<b>对话</b></div><div class="chat-session">自然语言输入 · 多轮追问</div></div>')
                    with gr.Column(elem_id="workflow-panel"):
                        workflow_panel = gr.HTML(_workflow_html("ready"))
                    chatbot = gr.Chatbot(value=list(WELCOME_HISTORY), show_label=False, layout="panel", placeholder="分析结果将在这里显示", buttons=["copy"], feedback_options=None, elem_id="chatbot")
                    with gr.Column(elem_id="runtime-panel"):
                        with gr.Row(elem_id="runtime-row"):
                            status_panel = gr.HTML(_status_html("ready", "系统就绪", "等待新的遥感分析任务。"))
                            session_display = gr.Textbox(value="NEW", label="SESSION", interactive=False, scale=1, elem_classes="runtime-field")
                            elapsed_display = gr.Textbox(value="-", label="LATENCY", interactive=False, scale=1, elem_classes="runtime-field")
                        tool_trace = gr.Markdown("尚未调用工具", elem_classes="tool-trace")
                    with gr.Column(elem_id="actions-panel"):
                        gr.HTML('<div class="actions-label">快捷指令</div>')
                        with gr.Row(elem_id="quick-row"):
                            quick_buttons = [gr.Button("计算 NDVI\n植被覆盖指数", size="sm"), gr.Button("分析水体\nNDWI + 阈值提取", size="sm"), gr.Button("知识问答\n检索本地 RAG", size="sm")]
                        with gr.Row(elem_id="composer"):
                            message = gr.Textbox(show_label=False, placeholder="输入指令，例如：计算 NDVI 并解释结果", lines=1, max_lines=4, autofocus=True, scale=8, elem_id="message-box")
                            send_button = gr.Button("发送", variant="primary", scale=1, elem_id="send-button")
                            clear_button = gr.Button("清空", variant="secondary", scale=1, elem_id="clear-button")
                with gr.Column(scale=6, min_width=600, elem_id="viewer-column"):
                    gr.HTML(SCENE_HTML)
                    gr.HTML(RESULTS_HTML)
                    gr.HTML(SCOPE_HTML)

        event_inputs = [message, chatbot, session_state]
        event_outputs = [chatbot, message, session_state, status_panel, session_display, tool_trace, elapsed_display, workflow_panel]
        message.submit(_chat, event_inputs, event_outputs, show_progress="hidden")
        send_button.click(_chat, event_inputs, event_outputs, show_progress="hidden")
        clear_button.click(_clear_chat, None, event_outputs, queue=False)
        for button, prompt in zip(quick_buttons, EXAMPLE_PROMPTS, strict=True):
            button.click(lambda value=prompt: value, None, message, queue=False)
    return demo


demo = build_demo()


def main() -> None:
    demo.queue(default_concurrency_limit=2, max_size=20).launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=False,
        show_error=False,
        allowed_paths=[str(ARTIFACT_DIR)],
        blocked_paths=[str(PROJECT_ROOT / ".env"), str(PROJECT_ROOT / "knowledge_base"), str(PROJECT_ROOT / "chroma_db")],
        footer_links=[],
        theme=THEME,
        css=CSS,
    )


if __name__ == "__main__":
    main()
