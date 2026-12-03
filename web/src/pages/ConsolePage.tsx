import { useCallback, useEffect, useState } from "react";
import { LayoutDashboard, Settings } from "lucide-react";
import { StatusBadge, type StatusKind } from "@fusion/web-ui";
import {
    type HealthInfo,
    type KbSummary,
    fetchHealth,
    fetchKbs,
} from "../api";
import { t } from "../i18n";
import { AppWindow } from "../components/AppWindow";
import { Sidebar } from "../components/Sidebar";
import { ThemeToggle } from "../components/ThemeToggle";
import { KbDetail } from "./KbDetail";

// macOS desktop-style console: AppWindow chrome + vibrancy sidebar + detail
// pane. Every data view implements the four mandatory states (loading /
// empty / error+retry / populated) per the union web UI spec §6.1.

export function ConsolePage() {
    const [kbs, setKbs] = useState<KbSummary[] | null>(null);
    const [kbError, setKbError] = useState<string | null>(null);
    const [health, setHealth] = useState<HealthInfo | null>(null);
    const [selected, setSelected] = useState<KbSummary | null>(null);

    const loadKbs = useCallback(async () => {
        try {
            const list = await fetchKbs();
            setKbs(list);
            setKbError(null);
            setSelected((cur) =>
                cur ? (list.find((k) => k.id === cur.id) ?? null) : cur,
            );
        } catch (e) {
            setKbError(e instanceof Error ? e.message : String(e));
        }
    }, []);

    const loadHealth = useCallback(async () => {
        try {
            setHealth(await fetchHealth());
        } catch {
            setHealth(null);
        }
    }, []);

    useEffect(() => {
        loadKbs();
        loadHealth();
        const timer = setInterval(loadHealth, 30000);
        return () => clearInterval(timer);
    }, [loadKbs, loadHealth]);

    return (
        <AppWindow
            title={t("Fusion RAG 控制台", "Fusion RAG Console")}
            subtitle={health?.version ? `v${health.version}` : undefined}
            toolbar={
                <>
                    <StatusBadge
                        status={healthKind(health)}
                        label={
                            health
                                ? t("运行中", "Running")
                                : t("不可达", "Unreachable")
                        }
                    />
                    <a
                        href="#/"
                        title={t("控制台", "Console")}
                        aria-label={t("控制台", "Console")}
                        className="flex h-7 w-7 items-center justify-center rounded-full bg-brand/15 text-brand transition-colors hover:bg-brand/25"
                    >
                        <LayoutDashboard size={14} />
                    </a>
                    <a
                        href="#/admin"
                        title={t("管理", "Admin")}
                        aria-label={t("管理", "Admin")}
                        className="flex h-7 w-7 items-center justify-center rounded-full text-text-secondary transition-colors hover:bg-bg-muted hover:text-text-primary"
                    >
                        <Settings size={14} />
                    </a>
                    <ThemeToggle />
                </>
            }
        >
            <div className="flex min-h-0 flex-1">
                <Sidebar
                    kbs={kbs}
                    error={kbError}
                    selectedId={selected?.id}
                    onSelect={setSelected}
                    onReload={loadKbs}
                    onCreated={loadKbs}
                />
                <main className="min-w-0 flex-1 overflow-y-auto p-4">
                    <div className="mx-auto max-w-4xl">
                        <KbDetail
                            kb={selected}
                            onDeleted={() => {
                                setSelected(null);
                                loadKbs();
                            }}
                        />
                    </div>
                </main>
            </div>
        </AppWindow>
    );
}

function healthKind(h: HealthInfo | null): StatusKind {
    if (!h) return "offline";
    const s = String(h.status ?? "ok").toLowerCase();
    if (s === "ok" || s === "healthy") return "success";
    if (s === "degraded") return "warning";
    if (s === "unhealthy" || s === "error") return "error";
    return "offline";
}
