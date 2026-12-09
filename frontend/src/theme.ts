// Light, dark or as Windows; applied as data-theme on <html>
import { useEffect, useState } from "react";

export type ThemeChoice = "light" | "dark" | "system";
export type Theme = "light" | "dark";

const DARK = "(prefers-color-scheme: dark)";
let choice: ThemeChoice = "light";

function resolve(chosen: ThemeChoice): Theme {
  if (chosen !== "system") return chosen;
  return window.matchMedia?.(DARK).matches ? "dark" : "light";
}

export function applyTheme(chosen: ThemeChoice): void {
  choice = chosen;
  document.documentElement.dataset.theme = resolve(chosen);
}

window.matchMedia?.(DARK).addEventListener?.("change", () => {
  if (choice === "system") applyTheme("system");
});

export function currentTheme(): Theme {
  return document.documentElement.dataset.theme === "dark" ? "dark" : "light";
}

export function useTheme(): Theme {
  const [theme, setTheme] = useState<Theme>(currentTheme);
  useEffect(() => {
    const observer = new MutationObserver(() => setTheme(currentTheme()));
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => observer.disconnect();
  }, []);
  return theme;
}
