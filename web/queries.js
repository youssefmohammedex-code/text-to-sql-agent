// Runs the visitor's queries on a copy of the shop's database, in a background thread, so a slow one can be stopped.
importScripts("sql-wasm.js");

const MAX_ROWS = 500, MAX_TEXT = 500;

const ready = (async () => {
  const file = fetch("shop.db").then((reply) => {
    if (!reply.ok) throw new Error(`shop.db: ${reply.status}`);
    return reply.arrayBuffer();
  });
  const [SQL, bytes] = await Promise.all([initSqlJs({ locateFile: (name) => name }), file]);
  const db = new SQL.Database(new Uint8Array(bytes));
  return db;
})();
ready.then(() => postMessage({ ready: true }), (error) => {
  console.error(error);
  postMessage({ broken: true });
});

/** A value as the page can show it. */
function shown(value) {
  if (value instanceof Uint8Array) return `binary data, ${value.length} bytes`;
  return typeof value === "string" && value.length > MAX_TEXT ? `${value.slice(0, MAX_TEXT)}…` : value;
}

onmessage = async ({ data: { id, sql } }) => {
  const db = await ready;
  let query;
  try {
    const all = db.iterateStatements(sql);
    query = all.next().value;
    if (!query) throw new Error("Write a query first.");
    if (all.getRemainingSQL().replace(/--[^\n]*|\/\*[^]*?\*\/|[\s;]/g, "")) throw new Error("Run one query at a time.");
    // Locked each time, after preparing: "PRAGMA query_only = OFF" would unlock it while being prepared.
    db.run("PRAGMA query_only = ON");
    const columns = query.getColumnNames();
    if (!columns.length) throw new Error("query_only");
    const rows = [];
    while (rows.length <= MAX_ROWS && query.step()) rows.push(query.get().map(shown));
    postMessage({ id, columns, rows: rows.slice(0, MAX_ROWS), more: rows.length > MAX_ROWS });
  } catch (error) {
    postMessage({ id, error: String(error.message ?? error) });
  } finally {
    query?.free();
  }
};
