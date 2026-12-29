import { useEffect, useState } from "react";

export type View = "draft" | "check" | "library";
export interface Route {
  view: View;
  id: string | null;
}

/** Hash routes: #/draft[/id] · #/check · #/a/<analysis id> · #/library[/id]. Default: draft. */
export function parseHash(hash: string): Route {
  let m = hash.match(/^#\/a\/([A-Za-z0-9]+)$/);
  if (m) return { view: "check", id: m[1] };
  m = hash.match(/^#\/(draft|library)(?:\/([A-Za-z0-9-]+))?$/);
  if (m) return { view: m[1] as View, id: m[2] ?? null };
  if (hash === "#/check") return { view: "check", id: null };
  return { view: "draft", id: null };
}

export function toHash(view: View, id: string | null): string {
  if (view === "check") return id ? `#/a/${id}` : "#/check";
  return id ? `#/${view}/${id}` : `#/${view}`;
}

export function useRoute(): [Route, (view: View, id?: string | null) => void] {
  const [route, setRoute] = useState<Route>(() => parseHash(window.location.hash));
  useEffect(() => {
    const on = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  const go = (view: View, id: string | null = null) => {
    window.location.hash = toHash(view, id);
    setRoute({ view, id });
  };
  return [route, go];
}
