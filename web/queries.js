// Runs the visitor's queries on a copy of the shop's database, in a background thread, so a slow one can be stopped.
importScripts("sql-wasm.js");

const MAX_ROWS = 500;

const ready = (async () => {
  const file = fetch("shop.db").then((reply) => {
    if (!reply.ok) throw new Error(`shop.db: ${reply.status}`);
    return reply.arrayBuffer();
  });
  const [SQL, bytes] = await Promise.all([initSqlJs({ locateFile: (name) => name }), file]);
  const db = new SQL.Database(new Uint8Array(bytes));
  db.run("PRAGMA query_only = ON");
  return db;
})();
ready.then(() => postMessage({ ready: true }), (error) => {
  console.error(error);
  postMessage({ broken: true });
});

onmessage = async ({ data: { id, sql } }) => {
  const db = await ready;
  let query;
  try {
    query = db.prepare(sql);
    const rows = [];
    while (rows.length <= MAX_ROWS && query.step()) rows.push(query.get());
    const columns = query.getColumnNames();
    postMessage({ id, columns, rows: rows.slice(0, MAX_ROWS), more: rows.length > MAX_ROWS });
  } catch (error) {
    postMessage({ id, error: String(error.message ?? error) });
  } finally {
    query?.free();
  }
};
