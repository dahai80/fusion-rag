import { useEffect, useState } from "react";
import { Moon, Sun } from "lucide-react";
import { t } from "../i18n";

const THEME_KEY = "fusion.rag.theme";

// Theme toggle: flips the `.light` class the fusionPreset darkMode config
// keys on (dark default). Persisted under a module-local key so the shell
// iframe context is unaffected.
export function ThemeToggle() {
    const [light, setLight] = useState(false);

    useEffect(() => {
        const saved = localStorage.getItem(THEME_KEY) === "light";
        setLight(saved);
        document.documentElement.classList.toggle("light", saved);
    }, []);

    const flip = () => {
        const next = !light;
        setLight(next);
        document.documentElement.classList.toggle("light", next);
        localStorage.setItem(THEME_KEY, next ? "light" : "dark");
    };

    return (
        <button
            type="button"
            onClick={flip}
            title={light ? t("切换到深色", "Switch to dark") : t("切换到浅色", "Switch to light")}
            aria-label={light ? t("切换到深色", "Switch to dark") : t("切换到浅色", "Switch to light")}
            className="flex h-7 w-7 items-center justify-center rounded-full text-text-secondary transition-colors hover:bg-bg-muted hover:text-text-primary"
        >
            {light ? <Moon size={14} /> : <Sun size={14} />}
        </button>
    );
}
