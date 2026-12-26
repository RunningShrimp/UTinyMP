import { useCallback, useEffect, useState } from "react";
import {
  applyRecommend,
  errorText,
  getRecommend,
  type RecommendChoice,
  type RecommendResult,
} from "../lib/api";

// 只读推荐卡（11a / 06-product §4 原则 7 D5 增量）：主选 + 备选与警告 + 应用推荐。
// 可编辑训练表单归 11c：本组件只读展示，target/onApplied 是留给父级的扩展位；
// 「应用推荐」会同步写回 model.id / target / method / precision / lora / efficiency / backend_options.cutoff_len / 超参（含 scheduler、warmup_ratio）。
type RecommendCardProps = {
  token: string;
  name: string;
  target?: string;
  /** 应用成功后由父级刷新工程摘要（Spec 已变）。 */
  onApplied?: () => void;
};

/** 开关的 ✓/✗ 文本：开关语义由后端给，这里只渲染。 */
function flag(on: boolean): string {
  return on ? "✓" : "✗";
}

function ChoiceSummary({ choice }: { choice: RecommendChoice }) {
  const efficiency = choice.hyperparams.efficiency;
  const hyper = choice.hyperparams;
  return (
    <>
      <p className="mono">
        {choice.model} · {choice.method} · {choice.precision} ·{" "}
        {hyper.rank === null ? "全参" : `rank${hyper.rank}/alpha${hyper.alpha}/全线性层`}
      </p>
      <p>
        显存 ≈{choice.vram_est_gb}GB（式：{choice.formula}）· {hyper.bs}×ga
        {hyper.grad_accum} · lr {hyper.lr} · cutoff {hyper.cutoff_len} · epochs{" "}
        {hyper.epochs}
      </p>
      <div className="chips">
        <span className="chip">liger {flag(efficiency.liger)}</span>
        <span className="chip">fa2 {flag(efficiency.flash_attn)}</span>
        <span className="chip">packing {flag(efficiency.packing)}</span>
        <span className="chip">optim8bit {flag(efficiency.offload_optimizer)}</span>
      </div>
      <p className="muted small">
        依据：{choice.basis}（规则：03-selector §3，{choice.rule_id}）
      </p>
    </>
  );
}

export function RecommendCard({ token, name, target, onApplied }: RecommendCardProps) {
  const [recommend, setRecommend] = useState<RecommendResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      setRecommend(await getRecommend(token, name, target));
    } catch (caught) {
      setError(errorText(caught));
    } finally {
      setBusy(false);
    }
  }, [token, name, target]);

  useEffect(() => {
    void load();
  }, [load]);

  async function applyRecommendation(): Promise<void> {
    setBusy(true);
    setError(null);
    try {
      setRecommend(await applyRecommend(token, name, target));
      onApplied?.();
    } catch (caught) {
      setError(errorText(caught));
    } finally {
      setBusy(false);
    }
  }

  const choice = recommend?.choices[0] ?? null;
  return (
    <section className="card">
      <h3>选型推荐</h3>
      <p className="muted small">
        按目标机硬件画像与数据画像出推荐（03-selector §5）；「应用推荐」把
        model.id/target/method/precision/lora/efficiency/backend_options.cutoff_len/超参（含 scheduler、warmup_ratio）写进 project.yaml。
      </p>
      {error ? (
        <p className="banner" style={{ color: "var(--bad)" }}>
          {error}
        </p>
      ) : null}
      {!recommend && !error ? <p className="muted">读取中…</p> : null}
      {recommend && !choice ? (
        <>
          {recommend.unsupported.map((note) => (
            <p className="banner" key={note.message}>
              不支持：{note.message}
            </p>
          ))}
          {recommend.warnings.map((note) => (
            <div className="notice" key={note.message}>
              警告：{note.message}
            </div>
          ))}
          {recommend.unsupported.length === 0 && recommend.warnings.length === 0 ? (
            <p className="muted">没有可行推荐：候选在目标机上都放不下。</p>
          ) : null}
        </>
      ) : null}
      {recommend && choice ? (
        <>
          <p className={`banner ${recommend.applied ? "ok-banner" : ""}`}>
            主推荐（rule {choice.rule_id}）· 目标 {recommend.target}
            {recommend.applied ? " · 已应用" : ""}
          </p>
          <ChoiceSummary choice={choice} />
          {recommend.alternatives.length > 0 ? (
            <div className="banner">
              <ul className="warn-list">
                {recommend.alternatives.map((note) => (
                  <li key={note.message}>{note.message}</li>
                ))}
              </ul>
            </div>
          ) : null}
          {recommend.warnings.length > 0 ? (
            <div className="notice">
              <ul className="warn-list">
                {recommend.warnings.map((note) => (
                  <li key={note.message}>警告：{note.message}</li>
                ))}
              </ul>
            </div>
          ) : null}
          <div className="actions">
            <div className="action">
              <button onClick={() => void applyRecommendation()} disabled={busy}>
                {busy ? "处理中…" : recommend.applied ? "再次应用" : "应用推荐"}
              </button>
              <code className="cli">
                ftflow select {name}
                {target ? ` --target ${target}` : ""}
                {recommend.applied ? " --apply" : ""}
              </code>
            </div>
          </div>
          {recommend.applied && recommend.spec_diff ? (
            <div className="banner ok-banner">
              <ul className="warn-list">
                {recommend.spec_diff.changes.length === 0 ? (
                  <li>本次应用没有产生变化（Spec 已是推荐值）。</li>
                ) : (
                  recommend.spec_diff.changes.map((change) => (
                    <li key={change.loc}>
                      <span className="mono">{change.loc}</span>：{String(change.old)} →{" "}
                      {String(change.new)}
                    </li>
                  ))
                )}
              </ul>
            </div>
          ) : null}
        </>
      ) : null}
    </section>
  );
}
