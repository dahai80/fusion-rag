import { useState } from "react";
import { Database, Plus, RefreshCw } from "lucide-react";
import { ErrorState, SkeletonLines } from "@fusion/web-ui";
import { type KbSummary, createKb } from "../api";
import { t } from "../i18n";

// Vibrancy sidebar: translucent KB list over the app background, macOS
// Finder-style selection rows. Owns the create-KB flow (moved from the old
// KbListPanel); every state per union web UI spec §6.1.
export function Sidebar({
    kbs,
    error,
    selectedId,
    onSelect,
    onReload,
    onCreated,
}: {
    kbs: KbSummary[] | null;
    error: string | null;
    selectedId?: string;
    onSelect: (kb: KbSummary) => void;
    onReload: () => void;
    onCreated: () => void;
}) {
    const [name, setName] = useState("");
    const [creating, setCreating] = useState(false);

    const submit = async () => {
        const n = name.trim();
        if (!n || creating) return;
        setCreating(true);
        try {
            const kb = await createKb(n);
            setName("");
            onCreated();
            onSelect(kb);
        } catch (e) {
            console.error("[rag-web] create kb fail:", e);
        } finally {
            setCreating(false);
        }
    };

    return (
        <aside className="flex w-64 shrink-0 flex-col border-r border-border bg-bg-muted/40 backdrop-blur-xl">
            <div className="flex items-center justify-between px-3 pt-3">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-text-muted">
                    {t("知识库", "Knowledge Bases")}
                </span>
                <button
                    type="button"
                    onClick={onReload}
                    title={t("刷新", "Refresh")}
                    aria-label={t("刷新", "Refresh")}
                    className="flex h-6 w-6 items-center justify-center rounded-md text-text-muted transition-colors hover:bg-bg-muted hover:text-text-primary"
                >
                    <RefreshCw size={12} />
                </button>
            </div>
            <div className="flex gap-1.5 px-3 py-2.5">
                <input
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    onKeyDown={(e) => e.key === "Enter" && submit()}
                    placeholder={t("新知识库名称", "New KB name")}
                    className="w-full min-w-0 flex-1 rounded-lg border border-border bg-bg px-2.5 py-1.5 text-xs outline-none transition-colors placeholder:text-text-muted focus:border-brand"
                />
                <button
                    type="button"
                    disabled={!name.trim() || creating}
                    onClick={submit}
                    title={t("建库", "Create")}
                    aria-label={t("建库", "Create")}
                    className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-brand text-white shadow-sm transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
                >
                    <Plus size={14} />
                </button>
            </div>
            <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-3">
                {error && !kbs ? (
                    <ErrorState
                        message={error}
                        retryLabel={t("重试", "Retry")}
                        onRetry={onReload}
                    />
                ) : !kbs ? (
                    <div className="p-2">
                        <SkeletonLines rows={5} />
                    </div>
                ) : kbs.length === 0 ? (
                    <div className="px-3 py-10 text-center text-xs text-text-muted">
                        {t("暂无知识库，先建一个", "No KBs yet — create one")}
                    </div>
                ) : (
                    <ul className="space-y-0.5">
                        {kbs.map((kb) => {
                            const active = selectedId === kb.id;
                            return (
                                <li key={kb.id}>
                                    <button
                                        type="button"
                                        onClick={() => onSelect(kb)}
                                        className={`flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left transition-colors ${
                                            active
                                                ? "bg-brand/15 text-text-primary"
                                                : "text-text-primary hover:bg-bg-muted/70"
                                        }`}
                                    >
                                        <Database
                                            size={14}
                                            className={active ? "text-brand" : "text-text-muted"}
                                        />
                                        <span className="min-w-0 flex-1">
                                            <span className="block truncate text-xs font-medium">
                                                {kb.name}
                                            </span>
                                            <span className="block truncate text-[10px] text-text-muted">
                                                {kb.file_count ?? 0} {t("个文档", "docs")}
                                            </span>
                                        </span>
                                    </button>
                                </li>
                            );
                        })}
                    </ul>
                )}
            </div>
        </aside>
    );
}
