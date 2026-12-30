"""五系列模型静态目录、默认候选白名单与参数量查询叶模块（由 `selector.py` 拆出）。

约束：
- 严格无环：本模块不得反向 import `selector.py`（零延迟导入）。
- 零引擎名硬编码（遵守 `scripts/fitness_check.sh` 架构门禁）。
"""

from __future__ import annotations

from typing import Literal

from ftflow.core.spec import Strict

ESTIMATE_FALLBACK_PARAMS_B = 4.0

CatalogSeries = Literal["Qwen", "DeepSeek", "Llama", "Gemma", "GLM"]
CatalogTier = Literal["tiny", "small", "medium", "large"]
CATALOG_SERIES: tuple[CatalogSeries, ...] = ("Qwen", "DeepSeek", "Llama", "Gemma", "GLM")


class ModelCandidate(Strict):
    """基座候选：id 口径与 Spec model.id 一致（如 Qwen/Qwen2.5-7B-Instruct）。"""

    id: str
    params_b: float
    family: str


class CatalogModel(Strict):
    """五系列可选模型目录条目：series 供 UI 筛选，family 供 Liger 等内核判断。"""

    id: str
    hf_id: str | None = None
    series: CatalogSeries
    family: str
    params_b: float
    tier: CatalogTier
    download_gb: float
    chinese_score: int
    summary: str
    modality: Literal["text", "vision"] = "text"
    supports_tools: bool = True
    supports_thinking: bool = False


# 候选白名单常量表（03-selector §3：Qwen2.5/Qwen3 0.5B~14B，默认自动选型基线不动）。
DEFAULT_CANDIDATES: tuple[ModelCandidate, ...] = (
    ModelCandidate(id="Qwen/Qwen2.5-0.5B-Instruct", params_b=0.5, family="Qwen2.5"),
    ModelCandidate(id="Qwen/Qwen2.5-1.5B-Instruct", params_b=1.5, family="Qwen2.5"),
    ModelCandidate(id="Qwen/Qwen2.5-3B-Instruct", params_b=3.0, family="Qwen2.5"),
    ModelCandidate(id="Qwen/Qwen2.5-7B-Instruct", params_b=7.0, family="Qwen2.5"),
    ModelCandidate(id="Qwen/Qwen2.5-14B-Instruct", params_b=14.0, family="Qwen2.5"),
    ModelCandidate(id="Qwen/Qwen3-0.6B", params_b=0.6, family="Qwen3"),
    ModelCandidate(id="Qwen/Qwen3-1.7B", params_b=1.7, family="Qwen3"),
    ModelCandidate(id="Qwen/Qwen3-4B", params_b=4.0, family="Qwen3"),
    ModelCandidate(id="Qwen/Qwen3-8B", params_b=8.0, family="Qwen3"),
    ModelCandidate(id="Qwen/Qwen3-14B", params_b=14.0, family="Qwen3"),
)

MODEL_CATALOG: tuple[CatalogModel, ...] = (
    CatalogModel(
        id="Qwen/Qwen2.5-0.5B-Instruct", series="Qwen", family="Qwen2.5",
        params_b=0.5, tier="tiny", download_gb=1.0, chinese_score=72,
        summary="轻量冒烟与快速验证首选",
    ),
    CatalogModel(
        id="Qwen/Qwen2.5-1.5B-Instruct", series="Qwen", family="Qwen2.5",
        params_b=1.5, tier="tiny", download_gb=3.1, chinese_score=78,
        summary="低显存入门微调，中文基础稳健",
    ),
    CatalogModel(
        id="Qwen/Qwen2.5-3B-Instruct", series="Qwen", family="Qwen2.5",
        params_b=3.0, tier="small", download_gb=6.2, chinese_score=83,
        summary="小卡友好，客服与分类任务性价比高",
    ),
    CatalogModel(
        id="Qwen/Qwen2.5-7B-Instruct", series="Qwen", family="Qwen2.5",
        params_b=7.0, tier="medium", download_gb=14.5, chinese_score=88,
        summary="经典中文对话基座，生态完善",
    ),
    CatalogModel(
        id="Qwen/Qwen2.5-14B-Instruct", series="Qwen", family="Qwen2.5",
        params_b=14.0, tier="large", download_gb=28.0, chinese_score=92,
        summary="中大型中文基座，复杂指令遵循强",
    ),
    CatalogModel(
        id="Qwen/Qwen3-0.6B", series="Qwen", family="Qwen3",
        params_b=0.6, tier="tiny", download_gb=1.2, chinese_score=76,
        summary="新一代超轻量基座，端侧与冒烟推荐",
    ),
    CatalogModel(
        id="Qwen/Qwen3-1.7B", series="Qwen", family="Qwen3",
        params_b=1.7, tier="tiny", download_gb=3.5, chinese_score=82,
        summary="轻量高能效，笔记本 MPS 可流畅运行",
    ),
    CatalogModel(
        id="Qwen/Qwen3-4B", series="Qwen", family="Qwen3",
        params_b=4.0, tier="small", download_gb=8.0, chinese_score=89,
        summary="12G 单卡与 24G MPS 默认推荐甜点基座",
    ),
    CatalogModel(
        id="Qwen/Qwen3-8B", series="Qwen", family="Qwen3",
        params_b=8.0, tier="medium", download_gb=16.0, chinese_score=93,
        summary="主流 8B 强基座，综合中文表现出色",
    ),
    CatalogModel(
        id="Qwen/Qwen3-14B", series="Qwen", family="Qwen3",
        params_b=14.0, tier="large", download_gb=28.0, chinese_score=95,
        summary="高阶 14B 旗舰，适合大显存精调",
    ),
    CatalogModel(
        id="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", series="DeepSeek",
        family="DeepSeek-R1-Distill", params_b=1.5, tier="tiny",
        download_gb=3.6, chinese_score=79, summary="轻量推理蒸馏基座",
        supports_thinking=True,
    ),
    CatalogModel(
        id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", series="DeepSeek",
        family="DeepSeek-R1-Distill", params_b=7.0, tier="medium",
        download_gb=15.2, chinese_score=89, summary="7B 推理增强，适合复杂问答与思维链",
        supports_thinking=True,
    ),
    CatalogModel(
        id="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", series="DeepSeek",
        family="DeepSeek-R1-Distill", params_b=14.0, tier="large",
        download_gb=29.0, chinese_score=92, summary="14B 推理蒸馏，高难度推理优选",
        supports_thinking=True,
    ),
    CatalogModel(
        id="LLM-Research/Llama-3.2-1B-Instruct",
        hf_id="meta-llama/Llama-3.2-1B-Instruct", series="Llama", family="Llama-3.2",
        params_b=1.0, tier="tiny", download_gb=2.5, chinese_score=68,
        summary="英文与多语言超轻量基座",
    ),
    CatalogModel(
        id="LLM-Research/Llama-3.2-3B-Instruct",
        hf_id="meta-llama/Llama-3.2-3B-Instruct", series="Llama", family="Llama-3.2",
        params_b=3.0, tier="small", download_gb=6.4, chinese_score=73,
        summary="轻量多语言对话基座，英文表现强",
    ),
    CatalogModel(
        id="LLM-Research/Meta-Llama-3.1-8B-Instruct",
        hf_id="meta-llama/Llama-3.1-8B-Instruct", series="Llama", family="Llama-3.1",
        params_b=8.0, tier="medium", download_gb=16.1, chinese_score=78,
        summary="经典 8B 英文通用微调基座",
    ),
    CatalogModel(
        id="LLM-Research/gemma-2-2b-it",
        hf_id="google/gemma-2-2b-it", series="Gemma", family="Gemma-2",
        params_b=2.0, tier="small", download_gb=5.2, chinese_score=72,
        summary="Google 紧凑型指令基座，多语言均衡",
    ),
    CatalogModel(
        id="LLM-Research/gemma-2-9b-it",
        hf_id="google/gemma-2-9b-it", series="Gemma", family="Gemma-2",
        params_b=9.0, tier="medium", download_gb=18.5, chinese_score=80,
        summary="Google 中等规模高质量指令基座",
    ),
    CatalogModel(
        id="ZhipuAI/glm-4-9b-chat",
        hf_id="THUDM/glm-4-9b-chat", series="GLM", family="GLM-4",
        params_b=9.0, tier="medium", download_gb=18.8, chinese_score=91,
        summary="智谱中文长文本对话基座",
    ),
    CatalogModel(
        id="ZhipuAI/GLM-4-9B-0414",
        hf_id="THUDM/GLM-4-9B-0414", series="GLM", family="GLM-4",
        params_b=9.0, tier="medium", download_gb=18.8, chinese_score=92,
        summary="智谱更新版 9B 基座，中文理解与工具调用强",
    ),
    CatalogModel(
        id="Qwen/Qwen3.5-0.8B", series="Qwen", family="Qwen3.5",
        params_b=0.8, tier="tiny", download_gb=1.6, chinese_score=80,
        summary="Qwen3.5 超轻量原生思考基座，适合冒烟与端侧实验",
        supports_thinking=True,
    ),
    CatalogModel(
        id="Qwen/Qwen3.5-4B", series="Qwen", family="Qwen3.5",
        params_b=4.0, tier="small", download_gb=8.0, chinese_score=91,
        summary="Qwen3.5 4B 思考增强甜点基座，单卡友好",
        supports_thinking=True,
    ),
    CatalogModel(
        id="Qwen/Qwen3.5-9B", series="Qwen", family="Qwen3.5",
        params_b=9.0, tier="medium", download_gb=18.0, chinese_score=95,
        summary="Qwen3.5 9B 旗舰思考基座，复杂推理与工具调用兼备",
        supports_thinking=True,
    ),
    CatalogModel(
        id="Qwen/Qwen3-VL-4B-Instruct", series="Qwen", family="Qwen3-VL",
        params_b=4.0, tier="small", download_gb=8.8, chinese_score=89,
        summary="Qwen3-VL 4B 图文多模态指令基座",
        modality="vision",
    ),
    CatalogModel(
        id="Qwen/Qwen3-VL-8B-Instruct", series="Qwen", family="Qwen3-VL",
        params_b=8.0, tier="medium", download_gb=17.0, chinese_score=93,
        summary="Qwen3-VL 8B 图文多模态主力基座",
        modality="vision",
    ),
    CatalogModel(
        id="LLM-Research/gemma-4-E2B-it",
        hf_id="google/gemma-4-E2B-it", series="Gemma", family="Gemma-4",
        params_b=2.3, tier="small", download_gb=5.2, chinese_score=78,
        summary="Gemma-4 紧凑多模态基座，低显存视觉微调优选",
        modality="vision",
    ),
    CatalogModel(
        id="LLM-Research/gemma-4-E4B-it",
        hf_id="google/gemma-4-E4B-it", series="Gemma", family="Gemma-4",
        params_b=4.5, tier="small", download_gb=9.6, chinese_score=83,
        summary="Gemma-4 均衡多模态指令基座",
        modality="vision",
    ),
    CatalogModel(
        id="LLM-Research/FunctionGemma-270M-it",
        hf_id="google/functiongemma-270m-it", series="Gemma", family="Gemma-4",
        params_b=0.27, tier="tiny", download_gb=0.6, chinese_score=65,
        summary="超轻量端侧工具调用专用基座",
        supports_tools=True,
    ),
)


def lookup_catalog_model(model_id: str) -> CatalogModel | None:
    """按模型 id 查五系列目录条目；未收录返回 None。"""
    for item in MODEL_CATALOG:
        if item.id == model_id:
            return item
    return None


def params_b_of(model_id: str) -> float:
    """查询模型参数量（B）；优先目录与默认候选，未收录回退 4B。"""
    item = lookup_catalog_model(model_id)
    if item is not None:
        return item.params_b
    for candidate in DEFAULT_CANDIDATES:
        if candidate.id == model_id:
            return candidate.params_b
    return ESTIMATE_FALLBACK_PARAMS_B
