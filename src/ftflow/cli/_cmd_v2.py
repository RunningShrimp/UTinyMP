"""ftflow CLI v2.0 / M4-A / M5 领域命令（供外部 Coding Agent `--json --compact` 调用）。

严守权限边界：仅提供 L1 只读/规划/离线评分与 L2 可逆版本化数据导入，
不提供云端开机（R4）、训练直启（R3）或服务端 Python 沙箱（硬编码 allow_python_sandbox=False）。
"""

from __future__ import annotations

import argparse
import errno
import json
import math
import os
import stat
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import BaseModel, ValidationError

from ftflow.core import (
    autoresearch,
    distill_v2,
    doc_ingest,
    paths,
    rft_graders,
    roi,
    spec,
    trace_import,
    upgrade_regression,
)
from ftflow.core.errors import EXIT_CONFIG, EXIT_OK, EXIT_PARSE, FtwError
from ftflow.deploy import cloud_providers

if TYPE_CHECKING:
    from .main import CliContext

MAX_JSON_INPUT_BYTES = 2 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_CLI_ACTOR = "cli"
_ModelT = TypeVar("_ModelT", bound=BaseModel)


def _open_regular_nofollow(path: Path, label: str) -> int:
    """以 O_NOFOLLOW 打开普通文件，阻断符号链接替换与非普通文件读取。"""
    raw = str(path)
    if not raw or "\x00" in raw:
        raise FtwError(f"{label} 路径非法", code=EXIT_CONFIG)
    if path.is_symlink():
        raise FtwError(f"拒绝读取符号链接 {label}：{path.name}", code=EXIT_CONFIG)
    # O_NONBLOCK 防止打开 FIFO/命名管道时永久阻塞，后续由 S_ISREG 统一拒退 EXIT_CONFIG。
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise FtwError(f"拒绝读取符号链接 {label}：{path.name}", code=EXIT_CONFIG) from exc
        raise FtwError(f"{label} 不存在或不可读：{path.name}", code=EXIT_CONFIG) from exc
    try:
        st = os.fstat(fd)
    except OSError as exc:
        os.close(fd)
        raise FtwError(f"无法读取 {label} 元信息：{path.name}", code=EXIT_CONFIG) from exc
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise FtwError(f"{label} 必须是普通文件：{path.name}", code=EXIT_CONFIG)
    return fd


def _read_bounded_bytes(path: Path, max_bytes: int, label: str) -> bytes:
    """安全有界读取本地普通文件（拒符号链接，读前与读中双层校验上限）。"""
    fd = _open_regular_nofollow(path, label)
    with os.fdopen(fd, "rb") as handle:
        st = os.fstat(handle.fileno())
        if st.st_size > max_bytes:
            raise FtwError(
                f"{label} 超过大小上限（{max_bytes} 字节）：{path.name}",
                code=EXIT_PARSE,
            )
        buf = bytearray()
        while chunk := handle.read(_READ_CHUNK_BYTES):
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise FtwError(
                    f"{label} 超过大小上限（{max_bytes} 字节）：{path.name}",
                    code=EXIT_PARSE,
                )
    return bytes(buf)


def _reject_non_finite_json(token: str) -> Any:
    raise FtwError(f"JSON 不允许非有限数值常量：{token}", code=EXIT_PARSE)


def _read_json_file(path: Path, label: str) -> Any:
    """有界读取并严格解析 JSON 文件（限 2 MiB、UTF-8、嵌套深度与禁 NaN/Infinity）。"""
    raw = _read_bounded_bytes(path, MAX_JSON_INPUT_BYTES, label)
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise FtwError(f"{label} 不是有效 UTF-8：{exc}", code=EXIT_PARSE) from exc
    trace_import.check_json_depth(text, max_depth=trace_import.MAX_TRACE_DEPTH)
    try:
        return json.loads(text, parse_constant=_reject_non_finite_json)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise FtwError(f"{label} JSON 解析失败：{exc}", code=EXIT_PARSE) from exc


def _validate_model(
    model_cls: type[_ModelT], raw: Any, label: str, *, code: int = EXIT_CONFIG
) -> _ModelT:
    try:
        return model_cls.model_validate(raw)
    except ValidationError as exc:
        errs = exc.errors()
        detail = str(errs[0]["msg"]) if errs else "参数校验失败"
        raise FtwError(f"{label} 校验失败：{detail}", code=code) from exc


def _parse_decimal_opt(raw: str | None, label: str) -> Decimal | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        raise FtwError(f"{label} 不能为空", code=EXIT_CONFIG)
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise FtwError(f"{label} 不是合法数值：{raw!r}", code=EXIT_CONFIG) from exc
    if not value.is_finite():
        raise FtwError(f"{label} 必须是有限数值", code=EXIT_CONFIG)
    return value


def _checked_project_dir(root: Path, name: str) -> Path:
    if not paths.PROJECT_NAME_PATTERN.fullmatch(name):
        raise FtwError(f"工程名不合法：{name!r}", code=EXIT_CONFIG)
    proj_dir = root / "projects" / name
    paths.assert_no_symlink_chain(proj_dir, root)
    manifest = proj_dir / "project.yaml"
    paths.assert_no_symlink_chain(manifest, root)
    if not manifest.is_file():
        raise FtwError(f"工程不存在：{name}", code=EXIT_CONFIG, hint="用 ftflow list 查看已有工程")
    return proj_dir


def _emit_ok(ctx: CliContext, args: argparse.Namespace, message: str, data: Any) -> int:
    ctx.emit(args.as_json, ok=True, code=EXIT_OK, message=message, data=data)
    return EXIT_OK


def _dispatch_sub(
    args: argparse.Namespace,
    ctx: CliContext,
    attr: str,
    table: dict[str, Callable[[argparse.Namespace, CliContext], int]],
) -> int:
    key = str(getattr(args, attr, ""))
    handler = table.get(key)
    if handler is None:
        raise FtwError(f"未知子命令：{key!r}", code=EXIT_CONFIG)
    return handler(args, ctx)


# ---------------------------------------------------------------- ROI


def cmd_roi(args: argparse.Namespace, ctx: CliContext) -> int:
    """L1 只读：使用 Decimal 计算微调 ROI 与回本周期。"""
    raw: dict[str, Any] = {
        "monthly_requests": args.monthly_requests,
        "avg_input_tokens": args.avg_input_tokens,
        "avg_output_tokens": args.avg_output_tokens,
        "currency": args.currency,
        "api_preset": args.api_preset,
        "deploy_mode": args.deploy_mode,
        "one_time_train_cost": _parse_decimal_opt(args.one_time_train_cost, "one_time_train_cost"),
        "task_type": args.task_type,
    }
    for flag in ("api_input_per_1m", "api_output_per_1m", "monthly_infra_cost"):
        val = getattr(args, flag, None)
        if val is not None:
            raw[flag] = _parse_decimal_opt(val, flag)
    payload = _validate_model(roi.RoiInput, raw, "ROI 参数")
    report = roi.estimate_roi(payload).model_dump(mode="json")
    return _emit_ok(ctx, args, f"ROI 建议：{report['recommendation']}", report)


# ---------------------------------------------------------------- RFT Graders


def _rft_presets(args: argparse.Namespace, ctx: CliContext) -> int:
    presets = rft_graders.list_presets()
    return _emit_ok(
        ctx,
        args,
        f"共 {len(presets)} 个内置评分器预设",
        {"presets": presets, "count": len(presets)},
    )


def _rft_test(args: argparse.Namespace, ctx: CliContext) -> int:
    has_preset = bool(args.preset)
    has_spec = bool(args.spec)
    if has_preset == has_spec:
        raise FtwError("rft test 必须二选一提供 --preset 或 --spec", code=EXIT_CONFIG)
    if has_preset:
        grader_spec = rft_graders.get_preset(args.preset)
    else:
        raw_spec = _read_json_file(Path(args.spec), "grader spec")
        grader_spec = _validate_model(
            rft_graders.GraderSpec, raw_spec, "grader spec", code=EXIT_PARSE
        )
    raw_samples = _read_json_file(Path(args.samples), "samples")
    if not isinstance(raw_samples, list):
        raise FtwError("samples JSON 顶层必须是数组", code=EXIT_PARSE)
    samples = [
        _validate_model(rft_graders.GraderSample, item, f"samples[{idx}]", code=EXIT_PARSE)
        for idx, item in enumerate(raw_samples)
    ]
    # 硬编码 allow_python_sandbox=False：严禁经 CLI JSON 执行任意 Python（R3）。
    report = rft_graders.evaluate_batch(grader_spec, samples, allow_python_sandbox=False)
    data = report.model_dump(mode="json")
    return _emit_ok(ctx, args, f"RFT 评分完成：通过率 {data['pass_rate']}", data)


def cmd_rft(args: argparse.Namespace, ctx: CliContext) -> int:
    """L1 只读：RFT 评分器预设列表与离线试跑（强制禁用 python_sandbox）。"""
    return _dispatch_sub(args, ctx, "rft_command", {"presets": _rft_presets, "test": _rft_test})


# ---------------------------------------------------------------- Doc Ingest


def _ingest_engines(args: argparse.Namespace, ctx: CliContext) -> int:
    data = doc_ingest.detect_doc_engines()
    return _emit_ok(ctx, args, "文档解析引擎探测完成", data)


def _ingest_doc(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    _checked_project_dir(root, args.name)
    file_path = Path(args.file)
    chunk_opts = doc_ingest.ChunkOptions(
        max_chars=args.max_chunk_chars,
        overlap_chars=args.overlap_chars,
    )
    parse_opts = doc_ingest.DocParseOptions(engine=args.engine, chunk_options=chunk_opts)
    parsed = doc_ingest.parse_document(file_path, options=parse_opts)
    splits = doc_ingest.assign_leak_safe_splits(parsed.chunks)
    preview: dict[str, Any] = {
        "project": args.name,
        "filename": parsed.filename,
        "format": parsed.format,
        "engine_used": parsed.engine_used,
        "sections_count": len(parsed.sections),
        "chunks_count": len(parsed.chunks),
        "group_count": len({chunk.group_id for chunk in parsed.chunks}),
        "split_preview": {key: len(items) for key, items in splits.items()},
        "preview_chunks": [
            chunk.to_dict() for chunk in parsed.chunks[: doc_ingest.MAX_PREVIEW_CHUNKS]
        ],
        "warnings": parsed.warnings,
    }
    if not args.write:
        preview["dry_run"] = True
        preview["written"] = False
        return _emit_ok(ctx, args, f"文档预览完成（未写入）：{parsed.filename}", preview)
    if not parsed.chunks:
        raise FtwError("未从文档提取到有效切块，已取消写入", code=EXIT_PARSE)
    result = doc_ingest.write_chunks_as_distill_seeds(
        root,
        args.name,
        [chunk.to_dict() for chunk in parsed.chunks],
        instruction_prefix=args.instruction_prefix,
    )
    return _emit_ok(
        ctx,
        args,
        f"已写入 {result['written']} 条蒸馏种子",
        {**preview, "dry_run": False, "written": True, "seed_write": result},
    )


def cmd_ingest(args: argparse.Namespace, ctx: CliContext) -> int:
    """文档摄取：L1 探测与预览（默认干跑），--write L2 备份后写蒸馏种子。"""
    return _dispatch_sub(
        args, ctx, "ingest_command", {"engines": _ingest_engines, "doc": _ingest_doc}
    )


# ---------------------------------------------------------------- Trace Import


def _traces_parse(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    _checked_project_dir(root, args.name)
    if args.max_rows is not None and not (1 <= args.max_rows <= trace_import.MAX_TRACE_ROWS):
        raise FtwError(
            f"--max-rows 必须在 1..{trace_import.MAX_TRACE_ROWS} 之间", code=EXIT_CONFIG
        )
    raw = _read_bounded_bytes(Path(args.file), trace_import.MAX_TRACE_BYTES, "trace 文件")
    opts = trace_import.TraceImportOptions(
        format=args.format,
        strip_system_prompt=args.strip_system_prompt,
        pii_mode=args.pii_mode,
        actor=_CLI_ACTOR,
    )
    summary = trace_import.parse_traces(raw, options=opts)
    if args.max_rows is not None and summary["parsed_count"] > args.max_rows:
        raise FtwError(
            f"解析样本数 {summary['parsed_count']} 超过 --max-rows={args.max_rows}（拒绝静默截断）",
            code=EXIT_PARSE,
        )
    return _emit_ok(ctx, args, f"Trace 预览完成：{summary['parsed_count']} 条", summary)


def _traces_import(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    _checked_project_dir(root, args.name)
    raw = _read_bounded_bytes(Path(args.file), trace_import.MAX_TRACE_BYTES, "trace 文件")
    opts = trace_import.TraceImportOptions(
        format=args.format,
        strip_system_prompt=args.strip_system_prompt,
        pii_mode=args.pii_mode,
        rebuild=bool(args.rebuild),
        actor=_CLI_ACTOR,
    )
    result = trace_import.import_traces_to_project(root, args.name, raw, options=opts)
    return _emit_ok(ctx, args, f"Trace 导入完成：{result['imported_count']} 条", result)


def cmd_traces(args: argparse.Namespace, ctx: CliContext) -> int:
    """生产 Trace：L1 预览解析；L2 经 PII 与 R2 测试集重叠过滤后导入 raw.jsonl。"""
    return _dispatch_sub(
        args, ctx, "traces_command", {"parse": _traces_parse, "import": _traces_import}
    )


# ---------------------------------------------------------------- AutoResearch


def _autoresearch_plan(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    _checked_project_dir(root, args.name)
    if not math.isfinite(args.budget_cap) or args.budget_cap <= 0:
        raise FtwError("--budget-cap 必须是大于 0 的有限数值", code=EXIT_CONFIG)
    if args.max_rounds < 1:
        raise FtwError("--max-rounds 必须 >= 1", code=EXIT_CONFIG)
    cost_per_round = args.cost_per_round
    if cost_per_round is None:
        # 使用 Decimal 计算单轮估算，避免小预算被 0.01 下限放大失真。
        cost_per_round = float(Decimal(str(args.budget_cap)) / Decimal(args.max_rounds))
    if not math.isfinite(cost_per_round) or cost_per_round <= 0:
        raise FtwError("--cost-per-round 必须是大于 0 的有限数值", code=EXIT_CONFIG)
    raw_req: dict[str, Any] = {
        "goal": {
            "metric": args.metric,
            "target_value": args.target_value,
            "min_delta": args.min_delta,
        },
        "budget": {
            "max_budget": args.budget_cap,
            "currency": args.currency,
            "max_rounds": args.max_rounds,
            "cost_per_round_estimate": cost_per_round,
            "max_consecutive_no_improve": args.max_no_improve,
        },
        "allow_failure_driven_synth": not bool(args.no_failure_synth),
        "confirm": False,
    }
    req = _validate_model(autoresearch.AutoResearchPlanRequest, raw_req, "AutoResearch 计划")
    plan = autoresearch.plan_autoresearch(root, args.name, req)
    return _emit_ok(ctx, args, "AutoResearch 计划预演完成（只读）", plan)


def _autoresearch_status(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    _checked_project_dir(root, args.name)
    if args.run_id:
        session = autoresearch.get_autoresearch_session(root, args.name, args.run_id)
        if session is None:
            raise FtwError(f"AutoResearch 会话不存在：{args.run_id}", code=EXIT_CONFIG)
        data = session.model_dump(mode="json")
        return _emit_ok(ctx, args, f"AutoResearch 会话：{session.status}", data)
    sessions = autoresearch.list_autoresearch_sessions(root, args.name, limit=args.limit)
    rows = [item.model_dump(mode="json") for item in sessions]
    return _emit_ok(ctx, args, f"共 {len(rows)} 个会话", {"sessions": rows, "count": len(rows)})


def cmd_autoresearch(args: argparse.Namespace, ctx: CliContext) -> int:
    """Safe-AutoResearch：仅 L1 预算计划预演与会话账本查询。"""
    return _dispatch_sub(
        args,
        ctx,
        "autoresearch_command",
        {"plan": _autoresearch_plan, "status": _autoresearch_status},
    )


# ---------------------------------------------------------------- Upgrade Regression


def _upgrade_plan(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    _checked_project_dir(root, args.name)
    raw_req: dict[str, Any] = {
        "new_model_id": args.new_model,
        "new_model_source": args.source,
        "dataset_version": args.dataset_version,
        "target": args.target,
    }
    req = _validate_model(upgrade_regression.UpgradePlanRequest, raw_req, "升级规划请求")
    plan = upgrade_regression.plan_model_upgrade(root, args.name, req)
    return _emit_ok(ctx, args, "基座换代规划完成（只读）", plan)


def _upgrade_compare(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    _checked_project_dir(root, args.name)
    old_raw = _read_json_file(Path(args.old_eval), "old-eval")
    base_raw = _read_json_file(Path(args.new_base_eval), "new-base-eval")
    ft_raw = _read_json_file(Path(args.new_ft_eval), "new-ft-eval") if args.new_ft_eval else None
    raw_req: dict[str, Any] = {
        "old_finetuned": old_raw,
        "new_base": base_raw,
        "new_finetuned": ft_raw,
        "primary_metric": args.metric,
        "min_gain": args.min_gain,
        "max_regression_rate": args.max_regression_rate,
        "save": not bool(args.no_save),
        "expected_test_sha256": args.expected_test_sha256,
    }
    req = _validate_model(
        upgrade_regression.UpgradeCompareRequest, raw_req, "回归对比请求", code=EXIT_PARSE
    )
    report = upgrade_regression.compare_three_way(root, args.name, req, actor=_CLI_ACTOR)
    return _emit_ok(ctx, args, f"回归对比判定：{report['verdict']}", report)


def cmd_upgrade(args: argparse.Namespace, ctx: CliContext) -> int:
    """基座换代回归：L1 升级规划；三方对比默认写不可变报告（--no-save 干跑）。"""
    return _dispatch_sub(
        args, ctx, "upgrade_command", {"plan": _upgrade_plan, "compare": _upgrade_compare}
    )


# ---------------------------------------------------------------- Distill 2.0


def _resolve_student_model(proj_dir: Path, override: str | None) -> str:
    if override:
        return override
    loaded, errors = spec.load_project(proj_dir / "project.yaml")
    if loaded is None or errors:
        raise FtwError("无法从 project.yaml 读取默认模型 ID，请传 --student", code=EXIT_CONFIG)
    return loaded.model.id


def _distill_v2_plan(args: argparse.Namespace, ctx: CliContext) -> int:
    root = ctx.project_root()
    proj_dir = _checked_project_dir(root, args.name)
    student = _resolve_student_model(proj_dir, args.student)
    if args.mode == "opd":
        if not args.teacher or not args.teacher_endpoint:
            raise FtwError(
                "OPD 模式必须同时提供 --teacher 与 --teacher-endpoint", code=EXIT_CONFIG
            )
        opd_req = _validate_model(
            distill_v2.OpdPlanRequest,
            {
                "student_model_id": student,
                "teacher_model_id": args.teacher,
                "teacher_endpoint": args.teacher_endpoint,
                "sample_count": args.sample_count,
                "max_seq_len": args.max_seq_len,
                "kl_direction": args.kl_direction,
                "top_k_logprobs": args.top_k_logprobs,
                "temperature": args.temperature,
            },
            "OPD 规划参数",
        )
        result = distill_v2.plan_opd_distillation(opd_req, project_name=args.name)
        return _emit_ok(ctx, args, "OPD 干跑规划完成", result)
    sdft_req = _validate_model(
        distill_v2.SdftPlanRequest,
        {
            "base_model_id": student,
            "sample_count": args.sample_count,
            "replay_ratio": args.replay_ratio,
            "ema_decay": args.ema_decay,
            "kl_weight": args.kl_weight,
            "max_seq_len": args.max_seq_len,
        },
        "SDFT 规划参数",
    )
    result = distill_v2.plan_sdft_distillation(sdft_req, project_name=args.name)
    return _emit_ok(ctx, args, "SDFT 干跑规划完成", result)


def _distill_v2_ruler(args: argparse.Namespace, ctx: CliContext) -> int:
    raw_candidates = _read_json_file(Path(args.candidates), "candidates")
    if not isinstance(raw_candidates, list):
        raise FtwError("candidates JSON 顶层必须是数组", code=EXIT_PARSE)
    if not args.criterion:
        raise FtwError("ruler 至少需要一条 --criterion 评分标准", code=EXIT_CONFIG)
    raw_req: dict[str, Any] = {
        "prompt": args.prompt,
        "candidates": raw_candidates,
        "rubric_criteria": args.criterion,
        "reference": args.reference,
        "length_penalty": args.length_penalty,
    }
    req = _validate_model(distill_v2.RulerGroupRequest, raw_req, "RULER 请求", code=EXIT_PARSE)
    result = distill_v2.score_ruler_group(req)
    return _emit_ok(ctx, args, f"RULER 评分完成：冠军 {','.join(result['winner_ids'])}", result)


def cmd_distill_v2(args: argparse.Namespace, ctx: CliContext) -> int:
    """Distill 2.0：L1 OPD/SDFT 干跑规划与 RULER 确定性组内评分（零网络调用）。"""
    return _dispatch_sub(
        args, ctx, "distill_v2_command", {"plan": _distill_v2_plan, "ruler": _distill_v2_ruler}
    )


# ---------------------------------------------------------------- Cloud FinOps


def _cloud_providers(args: argparse.Namespace, ctx: CliContext) -> int:
    providers = cloud_providers.list_providers()
    return _emit_ok(
        ctx, args, f"共 {len(providers)} 个云 GPU 供应商", {"providers": providers}
    )


def _validate_offer_filters(args: argparse.Namespace) -> Decimal | None:
    max_price = _parse_decimal_opt(args.max_price_per_hour, "max_price_per_hour")
    if max_price is not None and max_price < 0:
        raise FtwError("max_price_per_hour 不能为负数", code=EXIT_CONFIG)
    if args.min_vram_gb is not None and (
        not math.isfinite(args.min_vram_gb) or args.min_vram_gb <= 0
    ):
        raise FtwError("min_vram_gb 必须是大于 0 的有限数值", code=EXIT_CONFIG)
    if args.min_reliability is not None and (
        not math.isfinite(args.min_reliability) or not (0.0 <= args.min_reliability <= 1.0)
    ):
        raise FtwError("min_reliability 必须在 0.0..1.0 之间且有限", code=EXIT_CONFIG)
    return max_price


def _cloud_offers(args: argparse.Namespace, ctx: CliContext) -> int:
    max_price = _validate_offer_filters(args)
    adapter = cloud_providers.get_adapter(args.provider)
    offers = adapter.list_offers(
        min_vram_gb=args.min_vram_gb,
        min_reliability=args.min_reliability,
        max_price_per_hour=max_price,
    )
    gpu_filter = (args.gpu or "").strip().lower()
    if gpu_filter:
        offers = [item for item in offers if gpu_filter in item.gpu_name.lower()]
    rows = [item.model_dump(mode="json") for item in offers]
    data = {"provider": args.provider.lower().strip(), "offers": rows, "count": len(rows)}
    return _emit_ok(ctx, args, f"返回 {len(rows)} 条市场报价", data)


def _cloud_plan(args: argparse.Namespace, ctx: CliContext) -> int:
    price = _parse_decimal_opt(args.price_per_hour, "price_per_hour")
    if price is not None and price > roi.MAX_MONEY_AMOUNT:
        raise FtwError(f"price_per_hour 超过上限（{roi.MAX_MONEY_AMOUNT}）", code=EXIT_CONFIG)
    raw_req: dict[str, Any] = {
        "offer_id": args.offer_id,
        "gpu_name": args.gpu,
        "price_per_hour": price,
        "currency": args.currency,
        "max_runtime_minutes": args.runtime_minutes,
        "disk_gb": args.disk_gb,
        "network_volume_gb": args.network_volume_gb,
        "idle_grace_minutes": args.idle_minutes,
    }
    req = _validate_model(cloud_providers.ProvisionPlanRequest, raw_req, "云卡预算请求")
    try:
        plan = cloud_providers.plan_cloud_provision(args.provider, req)
    except InvalidOperation as exc:
        raise FtwError(f"云卡费用计算溢出：{exc}", code=EXIT_CONFIG) from exc
    data = plan.model_dump(mode="json")
    return _emit_ok(ctx, args, f"云卡预估费用：{data['estimated_cost']} {data['currency']}", data)


def cmd_cloud(args: argparse.Namespace, ctx: CliContext) -> int:
    """云 GPU FinOps：仅 L1 供应商列表、报价查询与干跑预算（不提供开机/停机）。"""
    return _dispatch_sub(
        args,
        ctx,
        "cloud_command",
        {"providers": _cloud_providers, "offers": _cloud_offers, "plan": _cloud_plan},
    )
