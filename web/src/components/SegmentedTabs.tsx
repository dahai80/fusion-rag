// macOS segmented control: pill track + sliding active segment look.
export function SegmentedTabs<T extends string>({
    tabs,
    value,
    onChange,
}: {
    tabs: Array<{ id: T; label: string }>;
    value: T;
    onChange: (id: T) => void;
}) {
    return (
        <div
            role="tablist"
            className="inline-flex items-center gap-0.5 rounded-lg bg-bg-muted/70 p-0.5"
        >
            {tabs.map((it) => {
                const active = it.id === value;
                return (
                    <button
                        key={it.id}
                        role="tab"
                        type="button"
                        aria-selected={active}
                        onClick={() => onChange(it.id)}
                        className={`rounded-md px-3 py-1 text-xs font-medium transition-all ${
                            active
                                ? "bg-bg-elevated text-text-primary shadow-sm shadow-zinc-900/10"
                                : "text-text-secondary hover:text-text-primary"
                        }`}
                    >
                        {it.label}
                    </button>
                );
            })}
        </div>
    );
}
