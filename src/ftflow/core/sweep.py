"""M4：sweep —— 固定 Spec，换模型或配方跑多组，失败不阻塞，重跑跳过成功组合。

每组一个 experiments/sweeps/<key>/exp-<NNN>/：recipe.yaml（改 model 与 output_dir）、
train.log、cmd.json、result.json、adapter/。组合键由 models+recipes 内容算 sha256 前 8 位。

两处隔离（别让结果串味）：
- 目录放在 experiments/sweeps/<key>/ 下，不与正常训练的 experiments/exp-<NNN>/ 撞号；
- 跳过与否看「模型 + 配方」是否与当前组合一致，只看槽位编号会把别的模型的结果当自己的。

执行纪律（AGENTS R6、§2.5 #3）：
- 整轮持有工程锁与 GPU 锁：sweep 是 GPU 类任务，不与别的训练并跑；
- 每个组合是一个任务（JobStore 里能查到、能看日志），并落 cmd.json 与 summary.json；
- 模型 id 先解析成本地快照，解析不到就保留 id，交给引擎自己下载；
- 训练前做方法预检：这个方式在当前环境跑不起来就别白等 GPU 时间。
- 起跑前查一次 GPU：没有卡就别占着工程锁空跑（退出码 10）。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ftflow.core import jobs, locks, paths, platform_ops, ports, runner, vram
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.models import platform_cache, resolve_snapshot
from ftflow.core.spec import load_project

SWEEPS_DIR = "experiments/sweeps"


def _engine() -> Any:
    return ports.get_engine_adapter()
RESULT_FILE = "result.json"
REPORT_FILE = "report.md"
COMMANDS_FILE = "cmd.json"
SWEEP_KEY_RE = re.compile(r"^[0-9a-f]{8}$")
MAX_SUMMARY_BYTES = 1 * 1024 * 1024
MAX_REPORT_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class Context:
    """一轮 sweep 的执行上下文：工作区、工程、模型来源与锁住的 fd。"""

    root: Path
    project_dir: Path
    source: str
    fds: tuple[int, ...]


@dataclass
class Combo:
    index: int
    model: str
    recipe: str
    exp_id: str
    exp_dir: Path


def _split(value: str) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise FtwError("sweep 需要至少一个 model 与一个 recipe", hint="--models A,B --recipes r1")
    return items


def sweep_key(models: list[str], recipes: list[str]) -> str:
    raw = json.dumps({"models": models, "recipes": recipes}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:8]


def _recipe_path(project_dir: Path, name: str) -> Path:
    """校验配方名无穿越字符且配方链路上无符号链接。"""
    if (
        not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or ".." in name
        or "\x00" in name
    ):
        raise FtwError(
            f"非法的配方名：{name!r}",
            code=EXIT_CONFIG,
            hint="配方名不能包含路径分隔符、.. 或空字节",
        )
    recipes_dir = project_dir / "recipes"
    target = recipes_dir / f"{name}.yaml"
    paths.assert_no_symlink_chain(target, recipes_dir)
    return target


def plan(project_dir: Path, models: list[str], recipes: list[str]) -> list[Combo]:
    """列出组合；每个组合的目录挂在自己的 sweep 键下，与正常训练不共用目录。"""
    for name in recipes:
        if not _recipe_path(project_dir, name).is_file():
            available = sorted(p.stem for p in (project_dir / "recipes").glob("*.yaml"))
            raise FtwError(
                f"配方不存在：{name}", hint=f"可用配方：{', '.join(available) or '无'}"
            )
    key = sweep_key(models, recipes)
    combos: list[Combo] = []
    index = 0
    for model in models:
        for recipe in recipes:
            index += 1
            exp_id = f"exp-{index:03d}"
            exp_dir = project_dir / SWEEPS_DIR / key / exp_id
            combos.append(Combo(index, model, recipe, exp_id, exp_dir))
    return combos


def _source_recipe(project_dir: Path, name: str) -> dict[str, Any]:
    """读工程里的源配方：sweep 每个组合都从它出发改。"""
    path = _recipe_path(project_dir, name)
    recipe = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return recipe if isinstance(recipe, dict) else {}


def _model_source(project_dir: Path) -> str:
    """模型来源：按工程 Spec 的 model.source 去找对应缓存里的快照。"""
    project, _errors = load_project(project_dir / "project.yaml")
    return project.model.source


def _resolve_model(project_dir: Path, model: str, source: str) -> str:
    """模型 id → 本地快照路径；本机没有就保留 id，交给引擎自己下载。"""
    snapshot = resolve_snapshot(model, source, platform_cache(project_dir))
    return str(snapshot) if snapshot is not None else model


def _preflight(project_dir: Path, combo: Combo) -> str | None:
    """这个组合在当前训练环境里跑不起来就说清楚；没问题返回 None。"""
    adapter = _engine()
    method = adapter.method_of_recipe(_source_recipe(project_dir, combo.recipe))
    if method is None:
        return None
    return adapter.method_problem(method)


def _write_recipe(project_dir: Path, combo: Combo, model_path: str) -> Path:
    recipe = _source_recipe(project_dir, combo.recipe)
    recipe["model_name_or_path"] = model_path
    recipe["output_dir"] = str(combo.exp_dir.relative_to(project_dir) / "adapter")
    target = combo.exp_dir / "recipe.yaml"
    target.write_text(yaml.safe_dump(recipe, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return target


def _write_credentials(
    ctx: Context, combo: Combo, argv: list[str], job_id: str, log_relative: str
) -> None:
    """命令凭证：这个组合的完整命令、模型与方式（AGENTS §2.5 #3）。

    复用 runner 的凭证（带引擎版本、git hash、超参与数据版本），
    只把模型段换成这次组合的模型——Spec 里的模型不是这个组合用的那份。
    """
    recipe_file = combo.exp_dir / "recipe.yaml"
    payload = runner.command_credentials(
        ctx.project_dir, argv, runner.KIND_SWEEP, recipe=recipe_file
    )
    path = str(payload["recipe"].get("model_name_or_path") or "")
    local = bool(path) and Path(path).is_dir()
    payload["model"] = {
        "id": combo.model,
        # 本机路径就是本地权重，不必再说是从哪个缓存找的。
        "source": "local" if local else ctx.source,
        "path": path,
        "local": local,
    }
    payload["method"] = _engine().method_of_recipe(payload["recipe"])
    payload["job_id"] = job_id
    payload["log_path"] = log_relative
    (combo.exp_dir / COMMANDS_FILE).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _read_log(path: Path) -> str:
    """读引擎日志；读不到就当空，不让诊断卡住。"""
    if not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _train_loss(combo: Combo) -> float | None:
    path = combo.exp_dir / "adapter" / "train_results.json"
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8")).get("train_loss")
    except (OSError, json.JSONDecodeError):
        return None
    return round(float(value), 4) if value is not None else None


def short_model(model: str) -> str:
    """表里只显示可辨认的名字：.../snapshots/<rev> 取仓库名，其他绝对路径取目录名。"""
    path = Path(model)
    if path.name in {"master", "main"} and path.parent.name == "snapshots":
        return path.parent.parent.name
    return path.name if path.is_absolute() else model


def _same_combo(previous: dict[str, Any], combo: Combo) -> bool:
    """是不是同一个组合：模型与配方都要对得上，槽位编号不算。"""
    return previous.get("model") == combo.model and previous.get("recipe") == combo.recipe


def _read_result(path: Path) -> dict[str, Any]:
    """读上次的 result.json；坏文件当没有，不让审计式检查崩掉。"""
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_result(path: Path, record: dict[str, Any]) -> None:
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def _finish_failed(root: Path, job_id: str) -> None:
    """把任务收成 failed；状态已经被人改过就别再动（别盖掉原来的异常）。"""
    try:
        jobs.mark_finished(root, job_id, runner.INTERNAL_EXIT)
    except FtwError:
        return


def _train(ctx: Context, combo: Combo) -> dict[str, Any]:
    """跑一个组合：登记任务，落 recipe.yaml、cmd.json、summary.json 与 train.log。"""
    model_path = _resolve_model(ctx.project_dir, combo.model, ctx.source)
    recipe_file = _write_recipe(ctx.project_dir, combo, model_path)
    argv = [_engine().binary(), "train", str(recipe_file)]
    job_id = jobs.next_id()
    log_relative = runner.relative_path(combo.exp_dir / "train.log", ctx.root)
    jobs.create_job(
        ctx.root,
        job_id,
        ctx.project_dir.name,
        runner.KIND_SWEEP,
        " ".join(argv),
        log_relative,
        argv=argv,
    )
    jobs.mark_running(ctx.root, job_id)
    _write_credentials(ctx, combo, argv, job_id, log_relative)
    started = time.time()
    try:
        with vram.sampler(combo.exp_dir):
            with (combo.exp_dir / "train.log").open("w", encoding="utf-8") as handle:
                handle.write(
                    f"model={combo.model}\npath={model_path}\nrecipe={combo.recipe}\n"
                )
                handle.flush()
                completed = subprocess.run(
                    argv,
                    cwd=ctx.project_dir,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                    **platform_ops.popen_pass_fds_kwargs(ctx.fds),
                )
    except BaseException:
        # Ctrl-C 或引擎起不来：任务不能留在 running（没人会再收它）。
        _finish_failed(ctx.root, job_id)
        raise
    duration = round(time.time() - started, 1)
    peak = vram.read_peak(combo.exp_dir / vram.FILE_NAME)
    jobs.mark_finished(ctx.root, job_id, completed.returncode)
    reason = ""
    if completed.returncode != 0:
        report = runner.write_error_report(
            ctx.project_dir, combo.exp_dir, _read_log(combo.exp_dir / "train.log"),
            completed.returncode,
        )
        reason = str(report["message"])
    run = runner.RunContext(
        run_dir=combo.exp_dir,
        exp_id=combo.exp_id,
        kind=runner.KIND_SWEEP,
        argv=argv,
        recipe=recipe_file,
        adapter_dir=runner.relative_path(combo.exp_dir / "adapter", ctx.project_dir),
    )
    runner.write_summary(run, job_id, log_relative, completed.returncode, duration)
    return {
        "exp_id": combo.exp_id,
        "model": combo.model,
        "recipe": combo.recipe,
        "job_id": job_id,
        "status": "succeeded" if completed.returncode == 0 else "failed",
        "exit_code": completed.returncode,
        "duration_s": duration,
        "train_loss": _train_loss(combo),
        "vram_mib": peak,
        "reason": reason,
    }


def _preflight_failed(combo: Combo, reason: str) -> dict[str, Any]:
    """预检没过：这个组合没跑起来，记下原因，矩阵继续。"""
    return {
        "exp_id": combo.exp_id,
        "model": combo.model,
        "recipe": combo.recipe,
        "status": "failed",
        "exit_code": None,
        "duration_s": 0.0,
        "train_loss": None,
        "reason": reason,
        "preflight": True,
    }


def _run_combos(
    ctx: Context,
    combos: list[Combo],
    fail_fast: bool,
    log: Callable[[str], None],
) -> list[dict[str, Any]]:
    """逐个组合跑：已完成的跳过，跑挂的记下来不阻塞其余。"""
    records: list[dict[str, Any]] = []
    for combo in combos:
        combo.exp_dir.mkdir(parents=True, exist_ok=True)
        result_path = combo.exp_dir / RESULT_FILE
        previous = _read_result(result_path)
        if previous.get("status") == "succeeded" and _same_combo(previous, combo):
            log(f"{combo.exp_id}  跳过（已完成）")
            records.append(previous)
            continue
        problem = _preflight(ctx.project_dir, combo)
        if problem:
            record = _preflight_failed(combo, problem)
            _write_result(result_path, record)
            records.append(record)
            log(f"{combo.exp_id}  预检未过：{problem}")
            if fail_fast:
                log("--fail-fast：停止剩余组合")
                break
            continue
        record = _train(ctx, combo)
        _write_result(result_path, record)
        records.append(record)
        log(
            f"{combo.exp_id}  {combo.model} + {combo.recipe}  "
            f"{record['status']}  {record['duration_s']}s"
        )
        if record["status"] == "failed" and fail_fast:
            log("--fail-fast：停止剩余组合")
            break
    return records


def render_report(summary: dict[str, Any]) -> str:
    combos = summary["combos"]
    best = min(
        (c for c in combos if c["status"] == "succeeded" and c.get("train_loss") is not None),
        key=lambda c: c["train_loss"],
        default=None,
    )
    lines = [
        f"# sweep 对比：{summary['key']}",
        "",
        f"- 模型：{', '.join(summary['models'])}；配方：{', '.join(summary['recipes'])}",
        f"- 完成：{summary['succeeded']}/{len(combos)}；失败 {summary['failed']}",
        "",
        "| 实验 | 模型 | 配方 | 状态 | 耗时(s) | train_loss | 显存(MiB) | 推荐 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for combo in combos:
        loss = f"{combo['train_loss']:.4f}" if combo.get("train_loss") is not None else "n/a"
        peak = combo.get("vram_mib")
        vram_text = str(peak) if isinstance(peak, int) else "n/a"
        mark = "是" if best is not None and combo["exp_id"] == best["exp_id"] else ""
        lines.append(
            f"| {combo['exp_id']} | {short_model(combo['model'])} | {combo['recipe']} | "
            f"{combo['status']} | {combo['duration_s']:.1f} | {loss} | {vram_text} | {mark} |"
        )
    reasons = [combo for combo in combos if combo.get("reason")]
    if reasons:
        lines += ["", "## 失败原因"]
        lines += [f"- {combo['exp_id']}：{combo['reason']}" for combo in reasons]
    if best is not None:
        lines += [
            "",
            f"结论：{best['exp_id']}（{short_model(best['model'])} + {best['recipe']}）"
            "train_loss 最低。",
        ]
    else:
        lines += ["", "结论：没有成功的组合，先看各自 train.log。"]
    return "\n".join(lines) + "\n"


def run(
    root: Path,
    project_dir: Path,
    models_value: str,
    recipes_value: str,
    fail_fast: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """跑一轮 sweep：先拿锁（拒绝同工程并发），再逐组训练，最后落汇总与对比表。"""
    model_ids, recipes = _split(models_value), _split(recipes_value)
    combos = plan(project_dir, model_ids, recipes)
    key = sweep_key(model_ids, recipes)
    sweep_dir = project_dir / SWEEPS_DIR / key
    sweep_dir.mkdir(parents=True, exist_ok=True)
    # 整轮都要 GPU：没有卡就别占着工程锁空跑（PRD §10.4 退出码 10）。
    if _engine().has_gpu() is False:
        raise FtwError(
            "NO_GPU：没有可用 GPU（CUDA 与 Apple MPS 都不可用）",
            code=runner.PREFLIGHT_EXIT,
            hint="换到有卡的机器再跑 sweep",
        )

    settings = runner.runtime_settings(project_dir)
    resources = runner.lock_resources(runner.KIND_TRAIN, project_dir.name, settings.gpu)
    # 整轮持锁：sweep 是 GPU 类任务，中途不能被别的训练抢走同一块卡（AGENTS R6）。
    with locks.acquire(root, resources) as held:
        runner.reject_concurrent(root, project_dir.name)
        ctx = Context(
            root=root,
            project_dir=project_dir,
            source=_model_source(project_dir),
            fds=held.fds(),
        )
        records = _run_combos(ctx, combos, fail_fast, log)

    summary = {
        "key": key,
        "models": model_ids,
        "recipes": recipes,
        "combos": records,
        "succeeded": sum(1 for record in records if record["status"] == "succeeded"),
        "failed": sum(1 for record in records if record["status"] == "failed"),
        "preflight_failed": sum(1 for record in records if record.get("preflight")),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    _write_result(sweep_dir / "sweep.json", summary)
    (sweep_dir / REPORT_FILE).write_text(render_report(summary), encoding="utf-8")
    return summary


def _sweep_dir(project_dir: Path, key: str) -> Path:
    if not SWEEP_KEY_RE.fullmatch(key):
        raise FtwError(
            f"非法的 sweep 键：{key!r}",
            code=EXIT_CONFIG,
            hint="sweep 键为 8 位小写十六进制",
        )
    target = project_dir / SWEEPS_DIR / key
    paths.assert_no_symlink_chain(target, project_dir)
    return target


def _read_bounded_text(path: Path, max_bytes: int, *, errors: str = "strict") -> str:
    try:
        with path.open("rb") as handle:
            if os.fstat(handle.fileno()).st_size > max_bytes:
                raise FtwError(
                    f"文件体积超过上限 {max_bytes} 字节：{path.name}",
                    code=EXIT_CONFIG,
                )
            raw = handle.read(max_bytes + 1)
    except OSError as exc:
        raise FtwError(f"读取文件失败：{path.name}", code=EXIT_CONFIG) from exc
    if len(raw) > max_bytes:
        raise FtwError(
            f"文件体积超过上限 {max_bytes} 字节：{path.name}",
            code=EXIT_CONFIG,
        )
    try:
        return raw.decode("utf-8", errors=errors)
    except UnicodeDecodeError as exc:
        raise FtwError(f"文件不是有效 UTF-8：{path.name}", code=EXIT_CONFIG) from exc


def load_summary(project_dir: Path, key: str) -> dict[str, Any]:
    path = _sweep_dir(project_dir, key) / "sweep.json"
    paths.assert_no_symlink_chain(path, project_dir)
    if not path.is_file():
        raise FtwError(f"sweep 不存在：{key}", hint="先跑 ftflow sweep <name>")
    raw = _read_bounded_text(path, MAX_SUMMARY_BYTES)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise FtwError(f"sweep 摘要 JSON 损坏：{key}", code=EXIT_CONFIG) from exc
    if not isinstance(data, dict):
        raise FtwError(f"sweep 摘要格式非法：{key}", code=EXIT_CONFIG)
    return data


def load_report(project_dir: Path, key: str) -> str:
    path = _sweep_dir(project_dir, key) / REPORT_FILE
    paths.assert_no_symlink_chain(path, project_dir)
    if not path.is_file():
        return ""
    return _read_bounded_text(path, MAX_REPORT_BYTES, errors="replace")


def list_sweeps(project_dir: Path) -> list[dict[str, Any]]:
    """只读枚举工程下有效 sweep 摘要（过滤非法键与软链）。"""
    sweeps_root = project_dir / SWEEPS_DIR
    if not sweeps_root.is_dir() or sweeps_root.is_symlink():
        return []
    try:
        paths.assert_no_symlink_chain(sweeps_root, project_dir)
    except FtwError:
        return []
    items: list[dict[str, Any]] = []
    for entry in sorted(sweeps_root.iterdir()):
        if not SWEEP_KEY_RE.fullmatch(entry.name) or entry.is_symlink() or not entry.is_dir():
            continue
        try:
            summary = load_summary(project_dir, entry.name)
        except (FtwError, OSError, json.JSONDecodeError):
            continue
        if isinstance(summary, dict):
            summary.setdefault("key", entry.name)
            items.append(summary)
    items.sort(
        key=lambda item: (str(item.get("finished_at") or ""), str(item.get("key") or "")),
        reverse=True,
    )
    return items
