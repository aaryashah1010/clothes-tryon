/** Keep only the selected garment across a queue-page refresh; never camera frames. */
import { GARMENTS, type Garment } from "../garments";

type SavedGarment = { garment: Garment; image?: Blob };
let revision = 0;

function database(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open("fynd-queue-garment", 1);
    request.onupgradeneeded = () => request.result.createObjectStore("selection");
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
    request.onblocked = () => reject(new Error("Garment storage is busy."));
  });
}

export async function rememberQueueGarment(garment: Garment): Promise<void> {
  const current = ++revision;
  try {
    const saved: SavedGarment = { garment: structuredClone(garment) };
    if (garment.id.startsWith("custom-")) saved.image = await (await fetch(garment.file)).blob();
    if (current !== revision) return;
    const db = await database();
    if (current !== revision) { db.close(); return; }
    try {
      await new Promise<void>((resolve, reject) => {
        const transaction = db.transaction("selection", "readwrite");
        transaction.objectStore("selection").put(saved, "current");
        transaction.oncomplete = () => resolve();
        transaction.onerror = () => reject(transaction.error);
        transaction.onabort = () => reject(transaction.error);
      });
    } finally { db.close(); }
  } catch { /* Storage can be disabled; the current page still retains its garment. */ }
}

export async function restoreQueueGarment(): Promise<Garment | null> {
  try {
    const db = await database();
    const saved = await new Promise<SavedGarment | undefined>((resolve, reject) => {
      const transaction = db.transaction("selection", "readonly");
      const request = transaction.objectStore("selection").get("current");
      request.onsuccess = () => resolve(request.result as SavedGarment | undefined);
      request.onerror = () => reject(request.error);
      transaction.oncomplete = () => db.close();
      transaction.onabort = () => { db.close(); reject(transaction.error); };
    });
    if (!saved?.garment) return null;
    if (!saved.garment.id.startsWith("custom-")) return GARMENTS.find((g) => g.id === saved.garment.id) ?? null;
    if (!(saved.image instanceof Blob) || !saved.image.type.startsWith("image/")) return null;
    return { ...saved.garment, file: URL.createObjectURL(saved.image) };
  } catch { return null; }
}
