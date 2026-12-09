// Saving a recording back to the project while the app runs locally.
//
// The deployed app has no such endpoint, so saveSession() rejects there and the
// caller falls back to the normal JSON download. Locally it posts the same
// payload the download would have contained, and the file appears in
// data/sessions/ named by the server. No manual download, no file moving.

const ENDPOINT = "/api/sessions";
const TIMEOUT_MS = 8000;

/**
 * POST an export to the local project folder.
 *
 * @param {object} payload the slr-samples/1 export
 * @param {{purpose: "calibration"|"check", note?: string}} options
 * @returns {Promise<{file: string, path: string, holds: number, counts: object}>}
 * @throws when the local endpoint is unavailable (e.g. the deployed site)
 */
export async function saveSession(payload, { purpose, note = "" } = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const response = await fetch(ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ purpose, note, payload }),
      signal: controller.signal,
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    return await response.json();
  } finally {
    clearTimeout(timer);
  }
}

/** Save to the project if possible, otherwise download. Never throws. */
export async function saveOrDownload(payload, filename, download, options) {
  try {
    const saved = await saveSession(payload, options);
    return { mode: "saved", saved };
  } catch {
    download(filename, JSON.stringify(payload, null, 2), "application/json");
    return { mode: "downloaded" };
  }
}
