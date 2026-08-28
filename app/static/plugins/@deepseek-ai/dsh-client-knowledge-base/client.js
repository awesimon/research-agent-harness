window.__ModuleLoader__.load({
  id: "@deepseek-ai/dsh-client-knowledge-base",
  factory: (require) => {
    var module = { exports: {} };
    var exports = module.exports;

    const React = require("react");
    const { createPortal } = require("react-dom");
    const {
      useCallback,
      useEffect,
      useMemo,
      useRef,
      useState,
    } = React;

    const SELECTION_KEY = "rag-harness-knowledge-base-selection";
    const USER_KEY = "rag-harness-user";
    const TERMINAL = new Set(["completed", "failed", "cancelled"]);

    function currentUserId() {
      try {
        const value = globalThis.localStorage.getItem(USER_KEY);
        return value || "anonymous";
      } catch {
        return "anonymous";
      }
    }

    function readSelection() {
      try {
        const parsed = JSON.parse(globalThis.localStorage.getItem(SELECTION_KEY) || "[]");
        return Array.isArray(parsed) ? parsed.filter((value) => typeof value === "string") : [];
      } catch {
        return [];
      }
    }

    function writeSelection(ids) {
      const value = [...new Set(ids)];
      try {
        globalThis.localStorage.setItem(SELECTION_KEY, JSON.stringify(value));
      } catch {
        // The UI still works for the current render if storage is unavailable.
      }
      globalThis.dispatchEvent(new CustomEvent("rag-harness-knowledge-base-change", { detail: value }));
      return value;
    }

    async function api(path, init) {
      const response = await globalThis.fetch(path, {
        ...init,
        headers: {
          ...(init && init.headers ? init.headers : {}),
          "x-rag-user": currentUserId(),
        },
      });
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.detail || `Knowledge base request failed (${response.status})`);
      }
      return response.status === 204 ? null : response.json();
    }

    function injectStyles() {
      const id = "rag-harness-knowledge-base-styles";
      if (document.getElementById(id)) return () => {};
      const style = document.createElement("style");
      style.id = id;
      style.textContent = `
        .rag-kb-trigger { display:flex; align-items:center; gap:8px; width:100%; min-height:36px; border:0; border-radius:8px; padding:0 12px; color:inherit; background:transparent; cursor:pointer; font:inherit; text-align:left; }
        .rag-kb-trigger:hover { background:rgba(127,127,127,.13); }
        .rag-kb-trigger[data-rail=true] { width:40px; justify-content:center; padding:0; margin:auto; }
        .rag-kb-trigger-icon { font-size:17px; line-height:1; }
        .rag-kb-trigger-label { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
        .rag-kb-backdrop { position:fixed; inset:0; z-index:1000; display:flex; align-items:center; justify-content:center; padding:24px; background:rgba(0,0,0,.38); }
        .rag-kb-modal { display:flex; flex-direction:column; width:min(900px, 96vw); max-height:min(760px, 90vh); overflow:hidden; border:1px solid rgba(127,127,127,.25); border-radius:16px; background:var(--dsh-color-bg, #fff); color:var(--dsh-color-fg, #1f2328); box-shadow:0 20px 70px rgba(0,0,0,.28); }
        .rag-kb-header { display:flex; align-items:center; justify-content:space-between; gap:16px; padding:18px 22px; border-bottom:1px solid rgba(127,127,127,.18); }
        .rag-kb-title { margin:0; font-size:18px; font-weight:650; }
        .rag-kb-subtitle { margin:4px 0 0; color:rgba(127,127,127,.95); font-size:12px; }
        .rag-kb-close { border:0; border-radius:8px; padding:7px 10px; background:transparent; color:inherit; cursor:pointer; font-size:18px; }
        .rag-kb-close:hover { background:rgba(127,127,127,.13); }
        .rag-kb-body { display:grid; grid-template-columns:minmax(210px, 0.8fr) minmax(360px, 1.7fr); min-height:420px; overflow:hidden; }
        .rag-kb-list { overflow:auto; padding:12px; border-right:1px solid rgba(127,127,127,.18); }
        .rag-kb-detail { overflow:auto; padding:18px 20px; }
        .rag-kb-actions { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:14px; }
        .rag-kb-btn { border:1px solid rgba(127,127,127,.3); border-radius:8px; padding:7px 10px; background:transparent; color:inherit; cursor:pointer; font:inherit; font-size:13px; }
        .rag-kb-btn:hover { background:rgba(127,127,127,.11); }
        .rag-kb-btn[data-primary=true] { border-color:#4f75ff; background:#4f75ff; color:#fff; }
        .rag-kb-btn[data-danger=true] { color:#c0392b; }
        .rag-kb-btn:disabled { opacity:.5; cursor:not-allowed; }
        .rag-kb-item { display:flex; align-items:center; gap:8px; width:100%; margin:2px 0; border:0; border-radius:10px; padding:10px; background:transparent; color:inherit; cursor:pointer; text-align:left; }
        .rag-kb-item:hover { background:rgba(127,127,127,.11); }
        .rag-kb-item[data-active=true] { background:rgba(79,117,255,.15); }
        .rag-kb-check { flex:none; }
        .rag-kb-item-text { min-width:0; flex:1; }
        .rag-kb-item-name { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-size:14px; }
        .rag-kb-item-meta { margin-top:3px; color:rgba(127,127,127,.9); font-size:11px; }
        .rag-kb-section-title { margin:0 0 12px; font-size:15px; }
        .rag-kb-empty { padding:28px 12px; color:rgba(127,127,127,.9); text-align:center; font-size:13px; }
        .rag-kb-file { margin:10px 0; border:1px solid rgba(127,127,127,.22); border-radius:10px; padding:11px 12px; }
        .rag-kb-file-head { display:flex; align-items:start; justify-content:space-between; gap:12px; }
        .rag-kb-file-name { min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-size:13px; }
        .rag-kb-file-meta { color:rgba(127,127,127,.9); font-size:11px; }
        .rag-kb-file-actions { display:flex; flex:none; gap:4px; }
        .rag-kb-icon-btn { border:0; border-radius:6px; padding:3px 5px; background:transparent; color:inherit; cursor:pointer; }
        .rag-kb-icon-btn:hover { background:rgba(127,127,127,.13); }
        .rag-kb-progress { height:6px; margin-top:9px; overflow:hidden; border-radius:999px; background:rgba(127,127,127,.2); }
        .rag-kb-progress > span { display:block; height:100%; border-radius:inherit; background:#4f75ff; transition:width .2s ease; }
        .rag-kb-error { margin-top:6px; color:#c0392b; font-size:11px; white-space:pre-wrap; }
        .rag-kb-upload { position:relative; overflow:hidden; }
        .rag-kb-upload input { position:absolute; inset:0; opacity:0; cursor:pointer; }
        .rag-kb-error-banner { margin-bottom:12px; border-radius:8px; padding:8px 10px; background:rgba(192,57,43,.11); color:#c0392b; font-size:12px; }
        .rag-kb-hint { color:rgba(127,127,127,.9); font-size:12px; line-height:1.5; }
        @media (max-width: 700px) { .rag-kb-body { grid-template-columns:1fr; } .rag-kb-list { max-height:230px; border-right:0; border-bottom:1px solid rgba(127,127,127,.18); } }
      `;
      document.head.appendChild(style);
      return () => style.remove();
    }

    function formatSize(bytes) {
      if (!Number.isFinite(bytes) || bytes < 1024) return `${bytes || 0} B`;
      const units = ["KB", "MB", "GB"];
      let value = bytes / 1024;
      let index = 0;
      while (value >= 1024 && index < units.length - 1) { value /= 1024; index += 1; }
      return `${value.toFixed(value >= 10 ? 0 : 1)} ${units[index]}`;
    }

    function KnowledgeBaseModal({ onClose }) {
      const [bases, setBases] = useState([]);
      const [selectedIds, setSelectedIds] = useState(readSelection);
      const [activeId, setActiveId] = useState(null);
      const [files, setFiles] = useState([]);
      const [loading, setLoading] = useState(true);
      const [working, setWorking] = useState(false);
      const [error, setError] = useState("");
      const [uploading, setUploading] = useState(false);
      const fileInput = useRef(null);

      const active = useMemo(() => bases.find((base) => base.id === activeId) || null, [bases, activeId]);

      const loadBases = useCallback(async (preferredId) => {
        setLoading(true);
        try {
          const next = await api(`/api/knowledge-bases?user_id=${encodeURIComponent(currentUserId())}`);
          setBases(Array.isArray(next) ? next : []);
          const validIds = new Set(next.map((base) => base.id));
          const cleaned = selectedIds.filter((id) => validIds.has(id));
          if (cleaned.length !== selectedIds.length) {
            setSelectedIds(writeSelection(cleaned));
          }
          setActiveId((current) => {
            const candidate = preferredId || current;
            return next.some((base) => base.id === candidate) ? candidate : (next[0]?.id || null);
          });
          setError("");
        } catch (err) {
          setError(err instanceof Error ? err.message : String(err));
        } finally {
          setLoading(false);
        }
      }, [selectedIds]);

      const loadFiles = useCallback(async (baseId) => {
        if (!baseId) { setFiles([]); return; }
        try {
          const next = await api(`/api/knowledge-bases/${encodeURIComponent(baseId)}/files?user_id=${encodeURIComponent(currentUserId())}`);
          setFiles(Array.isArray(next) ? next : []);
        } catch (err) {
          setError(err instanceof Error ? err.message : String(err));
        }
      }, []);

      useEffect(() => { loadBases(); }, []);
      useEffect(() => { loadFiles(activeId); }, [activeId, loadFiles]);
      useEffect(() => {
        if (!activeId) return undefined;
        let timer;
        const poll = async () => {
          try {
            const next = await api(`/api/knowledge-bases/${encodeURIComponent(activeId)}/files?user_id=${encodeURIComponent(currentUserId())}`);
            setFiles(Array.isArray(next) ? next : []);
            const pending = next.some((file) => !TERMINAL.has(file.status));
            if (pending) timer = setTimeout(poll, 1000);
            else if (next.length) loadBases(activeId);
          } catch (err) {
            setError(err instanceof Error ? err.message : String(err));
            timer = setTimeout(poll, 2500);
          }
        };
        timer = setTimeout(poll, 1000);
        return () => clearTimeout(timer);
      }, [activeId, loadBases]);

      const toggleSelected = (id) => {
        setSelectedIds((current) => writeSelection(current.includes(id) ? current.filter((value) => value !== id) : [...current, id]));
      };

      const createBase = async () => {
        const name = globalThis.prompt("知识库名称");
        if (!name || !name.trim()) return;
        const description = globalThis.prompt("知识库描述（可选）", "") || "";
        setWorking(true); setError("");
        try {
          const created = await api(`/api/knowledge-bases?user_id=${encodeURIComponent(currentUserId())}`, {
            method: "POST", headers: { "content-type": "application/json" },
            body: JSON.stringify({ name: name.trim(), description }),
          });
          await loadBases(created.id);
        } catch (err) { setError(err instanceof Error ? err.message : String(err)); }
        finally { setWorking(false); }
      };

      const renameBase = async () => {
        if (!active) return;
        const name = globalThis.prompt("重命名知识库", active.name);
        if (!name || !name.trim() || name.trim() === active.name) return;
        setWorking(true); setError("");
        try {
          await api(`/api/knowledge-bases/${encodeURIComponent(active.id)}?user_id=${encodeURIComponent(currentUserId())}`, {
            method: "PATCH", headers: { "content-type": "application/json" }, body: JSON.stringify({ name: name.trim() }),
          });
          await loadBases(active.id);
        } catch (err) { setError(err instanceof Error ? err.message : String(err)); }
        finally { setWorking(false); }
      };

      const deleteBase = async () => {
        if (!active || !globalThis.confirm(`确定删除知识库“${active.name}”及其全部文件吗？`)) return;
        setWorking(true); setError("");
        try {
          await api(`/api/knowledge-bases/${encodeURIComponent(active.id)}?user_id=${encodeURIComponent(currentUserId())}`, { method: "DELETE" });
          const nextSelection = selectedIds.filter((id) => id !== active.id);
          setSelectedIds(writeSelection(nextSelection));
          setFiles([]);
          await loadBases();
        } catch (err) { setError(err instanceof Error ? err.message : String(err)); }
        finally { setWorking(false); }
      };

      const upload = async (event) => {
        const file = event.target.files?.[0];
        event.target.value = "";
        if (!file || !active) return;
        setUploading(true); setError("");
        try {
          const form = new FormData(); form.append("file", file);
          await api(`/api/knowledge-bases/${encodeURIComponent(active.id)}/files?user_id=${encodeURIComponent(currentUserId())}`, { method: "POST", body: form });
          await loadFiles(active.id); await loadBases(active.id);
        } catch (err) { setError(err instanceof Error ? err.message : String(err)); }
        finally { setUploading(false); }
      };

      const renameFile = async (file) => {
        const name = globalThis.prompt("重命名文件", file.original_filename);
        if (!name || !name.trim() || name.trim() === file.original_filename) return;
        setWorking(true); setError("");
        try {
          await api(`/api/knowledge-bases/${encodeURIComponent(active.id)}/files/${encodeURIComponent(file.id)}?user_id=${encodeURIComponent(currentUserId())}`, {
            method: "PATCH", headers: { "content-type": "application/json" }, body: JSON.stringify({ original_filename: name.trim() }),
          });
          await loadFiles(active.id);
        } catch (err) { setError(err instanceof Error ? err.message : String(err)); }
        finally { setWorking(false); }
      };

      const deleteFile = async (file) => {
        if (!globalThis.confirm(`确定删除文件“${file.original_filename}”吗？`)) return;
        setWorking(true); setError("");
        try {
          await api(`/api/knowledge-bases/${encodeURIComponent(active.id)}/files/${encodeURIComponent(file.id)}?user_id=${encodeURIComponent(currentUserId())}`, { method: "DELETE" });
          await loadFiles(active.id); await loadBases(active.id);
        } catch (err) { setError(err instanceof Error ? err.message : String(err)); }
        finally { setWorking(false); }
      };

      return createPortal(
        React.createElement("div", { className: "rag-kb-backdrop", onMouseDown: (event) => { if (event.target === event.currentTarget) onClose(); } },
          React.createElement("section", { className: "rag-kb-modal", role: "dialog", "aria-modal": "true", "aria-labelledby": "rag-kb-title" },
            React.createElement("header", { className: "rag-kb-header" },
              React.createElement("div", null,
                React.createElement("h2", { id: "rag-kb-title", className: "rag-kb-title" }, "知识库管理"),
                React.createElement("p", { className: "rag-kb-subtitle" }, `已选择 ${selectedIds.length} 个知识库用于聊天检索`),
              ),
              React.createElement("button", { className: "rag-kb-close", type: "button", onClick: onClose, "aria-label": "关闭" }, "×"),
            ),
            React.createElement("div", { className: "rag-kb-body" },
              React.createElement("aside", { className: "rag-kb-list" },
                React.createElement("div", { className: "rag-kb-actions" },
                  React.createElement("button", { className: "rag-kb-btn", type: "button", onClick: createBase, disabled: working }, "+ 新建"),
                  React.createElement("button", { className: "rag-kb-btn", type: "button", onClick: () => loadBases(activeId), disabled: loading }, "刷新"),
                ),
                error ? React.createElement("div", { className: "rag-kb-error-banner" }, error) : null,
                loading ? React.createElement("div", { className: "rag-kb-empty" }, "加载中…") : bases.length === 0 ? React.createElement("div", { className: "rag-kb-empty" }, "还没有知识库") : bases.map((base) =>
                  React.createElement("button", { key: base.id, type: "button", className: "rag-kb-item", "data-active": base.id === activeId, onClick: () => setActiveId(base.id) },
                    React.createElement("input", { className: "rag-kb-check", type: "checkbox", checked: selectedIds.includes(base.id), onChange: () => toggleSelected(base.id), onClick: (event) => event.stopPropagation(), "aria-label": `选择 ${base.name}` }),
                    React.createElement("div", { className: "rag-kb-item-text" },
                      React.createElement("div", { className: "rag-kb-item-name" }, base.name),
                      React.createElement("div", { className: "rag-kb-item-meta" }, `${base.file_count} 个文件${base.status === "archived" ? " · 已归档" : ""}`),
                    ),
                  ),
                ),
              ),
              React.createElement("main", { className: "rag-kb-detail" }, active ? React.createElement(React.Fragment, null,
                React.createElement("div", { className: "rag-kb-actions" },
                  React.createElement("button", { className: "rag-kb-btn", type: "button", onClick: renameBase, disabled: working }, "重命名"),
                  React.createElement("button", { className: "rag-kb-btn", "data-danger": true, type: "button", onClick: deleteBase, disabled: working }, "删除知识库"),
                  React.createElement("label", { className: "rag-kb-btn rag-kb-upload", "data-primary": true }, uploading ? "上传中…" : "上传文件", React.createElement("input", { ref: fileInput, type: "file", accept: ".txt,.md,.markdown,.pdf,.doc,.docx,.ppt,.pptx", disabled: uploading, onChange: upload })),
                ),
                React.createElement("h3", { className: "rag-kb-section-title" }, active.name),
                React.createElement("p", { className: "rag-kb-hint" }, "支持 TXT、Markdown、PDF、DOC/DOCX、PPT/PPTX。PDF 和 Office 文件会先解析为 Markdown，再分块并向量化。"),
                files.length === 0 ? React.createElement("div", { className: "rag-kb-empty" }, "这个知识库还没有文件") : files.map((file) => {
                  const progress = Math.max(0, Math.min(100, file.status === "completed" ? 100 : file.parse_progress >= 100 ? 50 + (file.vector_progress || 0) / 2 : file.parse_progress || 0));
                  return React.createElement("article", { className: "rag-kb-file", key: file.id },
                    React.createElement("div", { className: "rag-kb-file-head" },
                      React.createElement("div", { style: { minWidth: 0 } }, React.createElement("div", { className: "rag-kb-file-name", title: file.original_filename }, file.original_filename), React.createElement("div", { className: "rag-kb-file-meta" }, `${file.status} · ${formatSize(file.size)}${file.chunk_count ? ` · ${file.chunk_count} chunks` : ""}`)),
                      React.createElement("div", { className: "rag-kb-file-actions" },
                        React.createElement("button", { className: "rag-kb-icon-btn", type: "button", onClick: () => renameFile(file), disabled: working, title: "重命名" }, "✎"),
                        React.createElement("button", { className: "rag-kb-icon-btn", type: "button", onClick: () => deleteFile(file), disabled: working, title: "删除" }, "🗑"),
                      ),
                    ),
                    React.createElement("div", { className: "rag-kb-progress", role: "progressbar", "aria-valuenow": progress, "aria-valuemin": 0, "aria-valuemax": 100 }, React.createElement("span", { style: { width: `${progress}%` } })),
                    React.createElement("div", { className: "rag-kb-file-meta" }, file.status === "completed" ? "解析完成，可用于聊天检索" : file.status === "failed" ? "解析失败" : `处理中：${progress}%`),
                    file.error ? React.createElement("div", { className: "rag-kb-error" }, file.error.message || JSON.stringify(file.error)) : null,
                  );
                }),
              ) : React.createElement("div", { className: "rag-kb-empty" }, "请选择一个知识库") ),
            ),
          ),
        ), document.body,
      );
    }

    function KnowledgeBaseButton({ wide }) {
      const [open, setOpen] = useState(false);
      useEffect(injectStyles, []);
      useEffect(() => {
        const close = (event) => { if (event.key === "Escape") setOpen(false); };
        globalThis.addEventListener("keydown", close);
        return () => globalThis.removeEventListener("keydown", close);
      }, []);
      return React.createElement(React.Fragment, null,
        React.createElement("button", { type: "button", className: "rag-kb-trigger", "data-rail": !wide, onClick: () => setOpen(true), title: "知识库管理" },
          React.createElement("span", { className: "rag-kb-trigger-icon", "aria-hidden": "true" }, "▤"),
          wide ? React.createElement("span", { className: "rag-kb-trigger-label" }, "知识库") : null,
        ),
        open ? React.createElement(KnowledgeBaseModal, { onClose: () => setOpen(false) }) : null,
      );
    }

    function apply(ctx) {
      ctx.slots.inject("sidebar.footer.action", () => ctx.slots.register({
        name: "sidebar.footer.action",
        id: "knowledge-base-manager",
        order: 10,
      }, KnowledgeBaseButton));
    }

    module.exports = { inject: ["slots"], apply };
    return module.exports;
  },
});
