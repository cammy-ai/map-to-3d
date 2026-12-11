// Runs the models off the main thread, so the view keeps moving.
import { infer } from './depth-core.js';

onmessage = async e => {
  const id = e.data.id;
  try {
    const r = await infer(e.data, (stage, value) => postMessage({ id, progress: stage, value }));
    postMessage({ id, ...r }, Object.values(r).filter(v => ArrayBuffer.isView(v)).map(v => v.buffer));
  } catch (err) {
    postMessage({ id, error: String(err && err.message ? err.message : err) });
  }
};
