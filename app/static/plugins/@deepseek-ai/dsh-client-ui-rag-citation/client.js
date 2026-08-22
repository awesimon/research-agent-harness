window.__ModuleLoader__.load({
	id: "@deepseek-ai/dsh-client-ui-rag-citation",
	factory: (require) => {
		var module = { exports: {} };
		var exports = module.exports;
		Object.defineProperty(exports, Symbol.toStringTag, { value: "Module" });
		let react_jsx_runtime = require("react/jsx-runtime");
		let react = require("react");
		let _deepseek_ai_dsh_client_ui_primitives = require("@deepseek-ai/dsh-client-ui-primitives");
		//#region \0dsh-css:/Users/simon/Desktop/中日友好/dsh-harness-ui/packages/integration/ui-rag-citation/src/client/Brand.module.css.mjs
		const css$2 = ".vfK_GW_mark{object-fit:contain;border-radius:7px;width:100%;height:100%;display:block}.vfK_GW_name{color:var(--dsw-alias-label-primary);font:var(--dsw-font-xs-strong-13);white-space:nowrap;line-height:18px;display:inline-block}";
		const tagId$2 = "@deepseek-ai/dsh-client-ui-rag-citation/Brand.module.css";
		if (typeof document !== "undefined" && document.querySelector("style[data-plugin-css=" + JSON.stringify(tagId$2) + "]") === null) {
			const tag = document.createElement("style");
			tag.dataset.plugin = "@deepseek-ai/dsh-client-ui-rag-citation";
			tag.dataset.pluginCss = tagId$2;
			tag.textContent = css$2;
			document.head.appendChild(tag);
		}
		var Brand_module_css_default = {
			"mark": "vfK_GW_mark",
			"name": "vfK_GW_name"
		};
		//#endregion
		//#region lib/types/client/Brand.js
		const BRAND_IMAGE = "/assets/research-agent-mark.png";
		/** Render the user-provided Research Agent Harness mark at the host size. */
		function ResearchBrandMark({ size, className }) {
			return (0, react_jsx_runtime.jsx)("img", {
				src: BRAND_IMAGE,
				alt: "",
				"aria-hidden": "true",
				className: [Brand_module_css_default.mark, className].filter(Boolean).join(" "),
				width: size,
				height: size,
				style: {
					width: size,
					height: size
				},
				draggable: false
			});
		}
		/** Render the product name in the upstream sidebar brand-name slot. */
		function ResearchBrandName() {
			return (0, react_jsx_runtime.jsx)("span", {
				className: Brand_module_css_default.name,
				children: "Research Agent Harness"
			});
		}
		//#endregion
		//#region \0dsh-css:/Users/simon/Desktop/中日友好/dsh-harness-ui/packages/integration/ui-rag-citation/src/client/RunControls.module.css.mjs
		const css$1 = "._8jSRyW_controls{align-items:center;gap:4px;display:inline-flex}._8jSRyW_control{height:24px;color:var(--dsw-alias-label-secondary);font:var(--dsw-font-xs-13);white-space:nowrap;cursor:pointer;background:0 0;border:0;border-radius:6px;align-items:center;gap:4px;padding:1px 7px;display:inline-flex}._8jSRyW_control:hover{background:var(--dsw-alias-interactive-bg-hover);color:var(--dsw-alias-label-primary)}._8jSRyW_control[data-active]{background:var(--dsw-alias-state-business-tertiary);color:var(--dsw-alias-state-business-primary)}._8jSRyW_control:focus-visible{outline:2px solid var(--dsw-alias-state-business-primary);outline-offset:1px}";
		const tagId$1 = "@deepseek-ai/dsh-client-ui-rag-citation/RunControls.module.css";
		if (typeof document !== "undefined" && document.querySelector("style[data-plugin-css=" + JSON.stringify(tagId$1) + "]") === null) {
			const tag = document.createElement("style");
			tag.dataset.plugin = "@deepseek-ai/dsh-client-ui-rag-citation";
			tag.dataset.pluginCss = tagId$1;
			tag.textContent = css$1;
			document.head.appendChild(tag);
		}
		var RunControls_module_css_default = {
			"control": "_8jSRyW_control",
			"controls": "_8jSRyW_controls"
		};
		//#endregion
		//#region lib/types/client/RunControls.js
		/** Select the orchestration mode and optionally request deeper model reasoning. */
		function RunControls({ readPreferences, writePreferences }) {
			const [preferences, setPreferences] = (0, react.useState)(readPreferences);
			const update = (next) => {
				setPreferences(next);
				writePreferences(next);
			};
			const research = preferences.runMode === "research";
			return (0, react_jsx_runtime.jsxs)("span", {
				className: RunControls_module_css_default.controls,
				children: [(0, react_jsx_runtime.jsxs)("button", {
					type: "button",
					className: RunControls_module_css_default.control,
					"data-active": research || void 0,
					"aria-label": `回答模式：${research ? "深度研究" : "标准"}，点击切换`,
					title: research ? "深度研究：多轮检索与证据综合" : "标准：按需检索，优先速度",
					onClick: () => {
						update({
							...preferences,
							runMode: research ? "standard" : "research"
						});
					},
					children: [(0, react_jsx_runtime.jsx)(_deepseek_ai_dsh_client_ui_primitives.IconSearchOutline16, { size: 14 }), research ? "深度研究" : "标准"]
				}), (0, react_jsx_runtime.jsxs)("button", {
					type: "button",
					className: RunControls_module_css_default.control,
					"data-active": preferences.thinkingMode || void 0,
					"aria-pressed": preferences.thinkingMode,
					"aria-label": "深度思考",
					title: "让 harness 在选择工具和生成答案前进行更审慎的推理",
					onClick: () => {
						update({
							...preferences,
							thinkingMode: !preferences.thinkingMode
						});
					},
					children: [(0, react_jsx_runtime.jsx)(_deepseek_ai_dsh_client_ui_primitives.IconThinkOutline14, { size: 14 }), "深度思考"]
				})]
			});
		}
		//#endregion
		//#region \0dsh-css:/Users/simon/Desktop/中日友好/dsh-harness-ui/packages/integration/ui-rag-citation/src/client/CitationBadge.module.css.mjs
		const css = ".fAHdPa_badge{background:var(--dsw-alias-state-business-tertiary);min-width:1.35rem;height:1.25rem;color:var(--dsw-alias-state-business-primary);font:inherit;vertical-align:.08em;cursor:pointer;border:0;border-radius:999px;justify-content:center;align-items:center;margin:0 .12rem;padding:0 .35rem;font-size:.75rem;font-weight:600;line-height:1;display:inline-flex;position:relative}.fAHdPa_badge:hover,.fAHdPa_badge:focus-visible{background:var(--dsw-alias-interactive-bg-hover-solid);outline:none}.fAHdPa_tooltip{z-index:1000;border:1px solid var(--dsw-alias-border-l2);background:var(--dsw-specific-menu);width:min(22rem,100vw - 2rem);box-shadow:var(--dsw-shadow-lv3);color:var(--dsw-alias-label-primary);text-align:left;white-space:normal;opacity:0;visibility:hidden;pointer-events:none;border-radius:.75rem;padding:.75rem .85rem;transition:opacity .12s,transform .12s,visibility .12s;position:absolute;bottom:calc(100% + .55rem);left:50%;transform:translate(-50%,.25rem)}.fAHdPa_badge:hover .fAHdPa_tooltip,.fAHdPa_badge:focus-visible .fAHdPa_tooltip{opacity:1;visibility:visible;transform:translate(-50%)}.fAHdPa_title{margin-bottom:.3rem;font-size:.82rem;font-weight:650;line-height:1.35;display:block}.fAHdPa_meta{color:var(--dsw-alias-label-tertiary);margin-bottom:.42rem;font-size:.72rem;line-height:1.35;display:block}.fAHdPa_summary{color:var(--dsw-alias-label-secondary);-webkit-line-clamp:5;-webkit-box-orient:vertical;font-size:.76rem;font-weight:400;line-height:1.5;display:-webkit-box;overflow:hidden}@media (prefers-reduced-motion:reduce){.fAHdPa_tooltip{transition:none}}";
		const tagId = "@deepseek-ai/dsh-client-ui-rag-citation/CitationBadge.module.css";
		if (typeof document !== "undefined" && document.querySelector("style[data-plugin-css=" + JSON.stringify(tagId) + "]") === null) {
			const tag = document.createElement("style");
			tag.dataset.plugin = "@deepseek-ai/dsh-client-ui-rag-citation";
			tag.dataset.pluginCss = tagId;
			tag.textContent = css;
			document.head.appendChild(tag);
		}
		var CitationBadge_module_css_default = {
			"badge": "fAHdPa_badge",
			"meta": "fAHdPa_meta",
			"summary": "fAHdPa_summary",
			"title": "fAHdPa_title",
			"tooltip": "fAHdPa_tooltip"
		};
		//#endregion
		//#region lib/types/client/index.js
		/** Inline citation affordances for server-compiled Agentic RAG answers. */
		const MARKER = /\{\{cite:([^}:\s]+):(cit_\d+)\}\}/g;
		const RAW_EVIDENCE_MARKER = /\{\{cite:(?:(?:[^}:\s]+):)?ev_[^}]*\}\}/g;
		const RUN_MODE_STORAGE_KEY = "rag-harness-run-mode";
		const THINKING_MODE_STORAGE_KEY = "rag-harness-thinking-mode";
		/** Cordis plugin name. */
		const name = "client-ui-rag-citation";
		/** This browser enhancer contributes controls through the conversation slot registry. */
		const inject = ["slots"];
		function readPreferences() {
			try {
				return {
					runMode: globalThis.localStorage?.getItem(RUN_MODE_STORAGE_KEY) === "research" ? "research" : "standard",
					thinkingMode: globalThis.localStorage?.getItem(THINKING_MODE_STORAGE_KEY) === "true"
				};
			} catch {
				return {
					runMode: "standard",
					thinkingMode: false
				};
			}
		}
		function writePreferences(preferences) {
			try {
				globalThis.localStorage?.setItem(RUN_MODE_STORAGE_KEY, preferences.runMode);
				globalThis.localStorage?.setItem(THINKING_MODE_STORAGE_KEY, String(preferences.thinkingMode));
			} catch {}
		}
		function registry() {
			return globalThis.__RAG_CITATION_REGISTRY__ ?? /* @__PURE__ */ new Map();
		}
		function badge(document, citation) {
			const button = document.createElement("button");
			button.type = "button";
			button.className = CitationBadge_module_css_default.badge ?? "";
			button.dataset.ragCitation = citation.id;
			button.setAttribute("aria-label", `引用 ${String(citation.display_index)}：${citation.source_title}`);
			button.append(document.createTextNode(`[${String(citation.display_index)}]`));
			const tooltip = document.createElement("span");
			tooltip.className = CitationBadge_module_css_default.tooltip ?? "";
			tooltip.setAttribute("role", "tooltip");
			const title = document.createElement("span");
			title.className = CitationBadge_module_css_default.title ?? "";
			title.textContent = citation.source_title;
			const meta = document.createElement("span");
			meta.className = CitationBadge_module_css_default.meta ?? "";
			meta.textContent = [
				citation.source_type,
				citation.locator_label,
				citation.verification_status
			].filter(Boolean).join(" · ");
			const summary = document.createElement("span");
			summary.className = CitationBadge_module_css_default.summary ?? "";
			summary.textContent = citation.support_summary || citation.claim;
			tooltip.append(title, meta, summary);
			button.append(tooltip);
			if (citation.open_url !== null && citation.open_url !== void 0 && citation.open_url !== "") {
				button.title = "打开来源";
				button.addEventListener("click", () => {
					globalThis.open(citation.open_url ?? "", "_blank", "noopener,noreferrer");
				});
			}
			return button;
		}
		function enhance(root) {
			const document = root.ownerDocument ?? globalThis.document;
			if (document === void 0) return;
			const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
			const candidates = [];
			for (let node = walker.nextNode(); node !== null; node = walker.nextNode()) {
				if (!(node instanceof Text) || !node.data.includes("{{cite:")) continue;
				const parent = node.parentElement;
				if (parent === null || parent.closest("[data-rag-citation]") !== null) continue;
				if (parent.closest("script, style, textarea") !== null) continue;
				candidates.push(node);
			}
			const citations = registry();
			for (const node of candidates) {
				const content = node.data.replace(RAW_EVIDENCE_MARKER, "");
				MARKER.lastIndex = 0;
				let cursor = 0;
				let match;
				const fragment = document.createDocumentFragment();
				let replaced = false;
				while ((match = MARKER.exec(content)) !== null) {
					const answerId = match[1] ?? "";
					const citationId = match[2] ?? "";
					const citation = citations.get(`${answerId}:${citationId}`);
					if (citation === void 0) continue;
					fragment.append(document.createTextNode(content.slice(cursor, match.index)));
					fragment.append(badge(document, citation));
					cursor = match.index + match[0].length;
					replaced = true;
				}
				if (!replaced && content === node.data) continue;
				fragment.append(document.createTextNode(content.slice(cursor)));
				node.replaceWith(fragment);
			}
		}
		/** Enhance only finalized server citation markers; upstream conversation packages stay untouched. */
		function apply(ctx) {
			ctx.slots.inject("sidebar.brand.mark", () => ctx.slots.inject("sidebar.brand.name", () => ctx.slots.inject("conversation.hero.brand.mark", function* () {
				yield ctx.slots.register({ name: "sidebar.brand.mark" }, ResearchBrandMark);
				yield ctx.slots.register({ name: "sidebar.brand.name" }, ResearchBrandName);
				yield ctx.slots.register({ name: "conversation.hero.brand.mark" }, ResearchBrandMark);
			})));
			ctx.slots.inject("conversation.input.left", () => ctx.slots.register({
				name: "conversation.input.left",
				id: "rag-run-controls",
				order: 20,
				inject: () => ({
					readPreferences,
					writePreferences
				})
			}, RunControls));
			ctx.effect(() => {
				let queued = false;
				const schedule = () => {
					if (queued) return;
					queued = true;
					queueMicrotask(() => {
						queued = false;
						enhance(document.body);
					});
				};
				const observer = new MutationObserver(schedule);
				observer.observe(document.body, {
					childList: true,
					subtree: true,
					characterData: true
				});
				globalThis.addEventListener("rag:citations", schedule);
				schedule();
				return () => {
					observer.disconnect();
					globalThis.removeEventListener("rag:citations", schedule);
				};
			}, "ui-rag-citation: inline badges");
		}
		//#endregion
		exports.apply = apply;
		exports.inject = inject;
		exports.name = name;
		return module.exports;
	}
});

//# sourceMappingURL=client.js.map