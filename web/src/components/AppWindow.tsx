import type { ReactNode } from "react";
import { t } from "../i18n";

// macOS window chrome: decorative traffic lights + unified toolbar row.
// Purely presentational — actions arrive as toolbar children.
export function AppWindow({
    title,
    subtitle,
    toolbar,
    children,
}: {
    title: string;
    subtitle?: string;
    toolbar?: ReactNode;
    children: ReactNode;
}) {
    return (
        <div className="flex h-screen flex-col overflow-hidden bg-bg text-text-primary">
            <header className="flex items-center gap-3 border-b border-border bg-bg-elevated/80 px-4 py-2.5 backdrop-blur-xl">
                <div className="flex shrink-0 items-center gap-2" aria-hidden="true">
                    <span className="h-3 w-3 rounded-full bg-[#ff5f57] shadow-inner" />
                    <span className="h-3 w-3 rounded-full bg-[#febc2e] shadow-inner" />
                    <span className="h-3 w-3 rounded-full bg-[#28c840] shadow-inner" />
                </div>
                <div className="min-w-0 flex-1 text-center">
                    <h1 className="truncate text-sm font-semibold tracking-tight">
                        {title}
                        {subtitle ? (
                            <span className="ml-2 font-mono text-xs font-normal text-text-muted">
                                {subtitle}
                            </span>
                        ) : null}
                    </h1>
                </div>
                <div className="flex shrink-0 items-center gap-1.5">{toolbar}</div>
            </header>
            {children}
        </div>
    );
}

export const WINDOW_TITLE = t("Fusion RAG 控制台", "Fusion RAG Console");
