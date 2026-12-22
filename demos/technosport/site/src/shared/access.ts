const KEY = 'technosport-viewer-session';
export function captureAccess(url = new URL(location.href), storage: Pick<Storage, 'getItem' | 'setItem'> = sessionStorage): string {
  const fragment = new URLSearchParams(url.hash.startsWith('#t=') ? url.hash.slice(1) : '');
  const incoming = fragment.get('t') ?? url.searchParams.get('t');
  try { if (incoming !== null) storage.setItem(KEY, incoming); return incoming ?? storage.getItem(KEY) ?? ''; }
  catch { return incoming ?? ''; }
}
export function clearAccessFromAddress(): void {
  const u = new URL(location.href); u.searchParams.delete('t');
  if (u.hash.startsWith('#t=')) u.hash = '#/';
  history.replaceState(null, '', u.pathname + u.search + u.hash);
}
export function tryonLink(id: string, token = captureAccess()): string {
  const u = new URL('tryon.html', location.href); u.searchParams.set('garment', id);
  if (token) u.hash = new URLSearchParams({ t: token }).toString();
  return u.pathname + u.search + u.hash;
}
