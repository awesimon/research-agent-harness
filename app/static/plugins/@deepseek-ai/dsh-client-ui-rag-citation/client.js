window.__ModuleLoader__.load({
	id: "@deepseek-ai/dsh-client-ui-rag-citation",
	factory: (require) => {
		var module = { exports: {} };
		var exports = module.exports;
		Object.defineProperty(exports, Symbol.toStringTag, { value: "Module" });
		let react = require("react");
		let react_jsx_runtime = require("react/jsx-runtime");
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
		//#region \0dsh-css:/Users/simon/Desktop/中日友好/dsh-harness-ui/packages/integration/ui-rag-citation/src/client/Citation.module.css.mjs
		const css = ".E9UxZW_pill{box-sizing:border-box;border:1px solid var(--dsw-alias-border-l2);background:var(--dsw-alias-bg-layer-2,var(--dsw-alias-fill-tsp-gray-main));max-width:190px;height:26px;color:var(--dsw-alias-label-secondary);vertical-align:baseline;text-overflow:ellipsis;white-space:nowrap;border-radius:8px;align-items:center;gap:5px;margin:0 2px;padding:0 8px 0 4px;font-size:12px;font-weight:500;line-height:24px;text-decoration:none;transition:border-color .14s,background .14s,color .14s,box-shadow .14s,transform .14s;display:inline-flex;overflow:hidden;box-shadow:0 1px 1px #0000000a}.E9UxZW_pill:hover,.E9UxZW_pill:focus{border-color:var(--dsw-alias-state-business-primary);background:var(--dsw-alias-bg-base);color:var(--dsw-alias-label-primary);outline:none;text-decoration:none;transform:translateY(-1px);box-shadow:0 3px 10px #0000001a}.E9UxZW_pill:focus-visible{box-shadow:0 0 0 2px var(--dsw-alias-state-business-primary), 0 3px 10px #0000001a}.E9UxZW_siteLogo{background:var(--dsw-alias-fill-tsp-blue-main,#e8f1ff);border-radius:5px;flex:none;justify-content:center;align-items:center;width:17px;height:17px;display:inline-flex;position:relative;overflow:hidden}.E9UxZW_siteLogoFallback{color:var(--dsw-alias-state-business-primary);font-size:10px;font-weight:700}.E9UxZW_siteLogoImage{background:var(--dsw-alias-bg-base);object-fit:contain;width:100%;height:100%;position:absolute;inset:0}.E9UxZW_siteLogoLarge{border-radius:7px;width:22px;height:22px}.E9UxZW_siteLogoLarge .E9UxZW_siteLogoFallback{font-size:11px}.E9UxZW_pillLabel{text-overflow:ellipsis;min-width:0;overflow:hidden}.E9UxZW_external{color:var(--dsw-alias-label-tertiary);flex:none;font-size:13px;line-height:1}.E9UxZW_card{border:1px solid var(--dsw-alias-border-l2);background:var(--dsw-alias-bg-base);width:min(380px,100vw - 16px);box-shadow:var(--dsw-shadow-lv3), 0 8px 24px #00000014;border-radius:14px;padding:0;overflow:hidden}.E9UxZW_preview{box-sizing:border-box;width:100%;color:var(--dsw-alias-label-primary);flex-direction:column;gap:7px;padding:15px 16px 13px;text-decoration:none;display:flex}.E9UxZW_preview:hover,.E9UxZW_preview:focus-visible{background:var(--dsw-alias-fill-tsp-gray-main);outline:none}.E9UxZW_source{color:var(--dsw-alias-label-secondary);align-items:center;gap:7px;font-size:13px;line-height:18px;display:flex}.E9UxZW_sourceMeta{color:var(--dsw-alias-label-tertiary);margin-left:auto;font-size:11px}.E9UxZW_title{color:var(--dsw-alias-label-primary);-webkit-line-clamp:2;-webkit-box-orient:vertical;font-size:14px;font-weight:500;line-height:20px;display:-webkit-box;overflow:hidden}.E9UxZW_url{color:var(--dsw-alias-label-tertiary);text-overflow:ellipsis;white-space:nowrap;font-size:12px;line-height:18px;overflow:hidden}.E9UxZW_openHint{color:var(--dsw-alias-state-business-primary);align-items:center;gap:4px;margin-top:2px;font-size:12px;font-weight:500;line-height:18px;display:flex}";
		const tagId = "@deepseek-ai/dsh-client-ui-rag-citation/Citation.module.css";
		if (typeof document !== "undefined" && document.querySelector("style[data-plugin-css=" + JSON.stringify(tagId) + "]") === null) {
			const tag = document.createElement("style");
			tag.dataset.plugin = "@deepseek-ai/dsh-client-ui-rag-citation";
			tag.dataset.pluginCss = tagId;
			tag.textContent = css;
			document.head.appendChild(tag);
		}
		var Citation_module_css_default = {
			"card": "E9UxZW_card",
			"external": "E9UxZW_external",
			"openHint": "E9UxZW_openHint",
			"pill": "E9UxZW_pill",
			"pillLabel": "E9UxZW_pillLabel",
			"preview": "E9UxZW_preview",
			"siteLogo": "E9UxZW_siteLogo",
			"siteLogoFallback": "E9UxZW_siteLogoFallback",
			"siteLogoImage": "E9UxZW_siteLogoImage",
			"siteLogoLarge": "E9UxZW_siteLogoLarge",
			"source": "E9UxZW_source",
			"sourceMeta": "E9UxZW_sourceMeta",
			"title": "E9UxZW_title",
			"url": "E9UxZW_url"
		};
		//#endregion
		//#region lib/types/client/Citation.js
		/** Rich citation presentation owned by the Agentic RAG Cordis plugin. */
		const SOURCE_NAMES = {
			"arxiv.org": "arXiv",
			"doi.org": "DOI",
			"github.com": "GitHub",
			"openai.com": "OpenAI",
			"developers.openai.com": "OpenAI",
			"pubmed.ncbi.nlm.nih.gov": "PubMed"
		};
		function sourceName(href) {
			const hostname = new URL(href).hostname.toLowerCase().replace(/^www\./, "");
			const knownName = SOURCE_NAMES[hostname];
			if (knownName !== void 0) return knownName;
			const label = hostname.split(".")[0] ?? hostname;
			return label.length === 0 ? hostname : `${label[0]?.toUpperCase() ?? ""}${label.slice(1)}`;
		}
		function previewUrl(href) {
			const parsed = new URL(href);
			const path = `${parsed.pathname}${parsed.search}`;
			return path === "/" ? parsed.hostname : `${parsed.hostname}${path}`;
		}
		function faviconUrl(href) {
			return new URL("/favicon.ico", new URL(href).origin).href;
		}
		/** Use source-owned favicon metadata without extending OpenAI's citation schema. */
		function SiteLogo({ href, large = false, source }) {
			return (0, react_jsx_runtime.jsxs)("span", {
				className: large ? `${Citation_module_css_default.siteLogo} ${Citation_module_css_default.siteLogoLarge}` : Citation_module_css_default.siteLogo,
				"aria-hidden": "true",
				children: [(0, react_jsx_runtime.jsx)("span", {
					className: Citation_module_css_default.siteLogoFallback,
					children: source.slice(0, 1).toUpperCase()
				}), (0, react_jsx_runtime.jsx)("img", {
					className: Citation_module_css_default.siteLogoImage,
					src: faviconUrl(href),
					alt: "",
					loading: "lazy",
					decoding: "async",
					referrerPolicy: "no-referrer",
					onError: (event) => {
						event.currentTarget.remove();
					}
				})]
			});
		}
		/** Render one validated OpenAI URL citation as a source pill and linked preview. */
		function Citation({ annotation, displayIndex, href }) {
			const source = sourceName(href);
			return (0, react_jsx_runtime.jsx)(_deepseek_ai_dsh_client_ui_primitives.HoverCard, {
				inline: true,
				placement: "below",
				openDelayMs: 240,
				cardClassName: Citation_module_css_default.card,
				anchor: (0, react_jsx_runtime.jsxs)("a", {
					className: Citation_module_css_default.pill,
					href,
					target: "_blank",
					rel: "noopener noreferrer",
					"aria-label": `Source ${String(displayIndex)}: ${annotation.title}`,
					children: [
						(0, react_jsx_runtime.jsx)(SiteLogo, {
							href,
							source
						}),
						(0, react_jsx_runtime.jsx)("span", {
							className: Citation_module_css_default.pillLabel,
							children: source
						}),
						(0, react_jsx_runtime.jsx)("span", {
							className: Citation_module_css_default.external,
							"aria-hidden": "true",
							children: "↗"
						})
					]
				}),
				content: (0, react_jsx_runtime.jsxs)("a", {
					className: Citation_module_css_default.preview,
					href,
					target: "_blank",
					rel: "noopener noreferrer",
					"aria-label": `Open source ${String(displayIndex)}: ${annotation.title}`,
					children: [
						(0, react_jsx_runtime.jsxs)("span", {
							className: Citation_module_css_default.source,
							children: [
								(0, react_jsx_runtime.jsx)(SiteLogo, {
									href,
									source,
									large: true
								}),
								(0, react_jsx_runtime.jsx)("span", { children: source }),
								(0, react_jsx_runtime.jsxs)("span", {
									className: Citation_module_css_default.sourceMeta,
									children: ["引用 ", displayIndex]
								})
							]
						}),
						(0, react_jsx_runtime.jsx)("span", {
							className: Citation_module_css_default.title,
							children: annotation.title
						}),
						(0, react_jsx_runtime.jsx)("span", {
							className: Citation_module_css_default.url,
							children: previewUrl(href)
						}),
						(0, react_jsx_runtime.jsxs)("span", {
							className: Citation_module_css_default.openHint,
							children: ["打开来源 ", (0, react_jsx_runtime.jsx)("span", {
								"aria-hidden": "true",
								children: "↗"
							})]
						})
					]
				})
			});
		}
		//#endregion
		//#region lib/types/client/index.js
		/** Agentic RAG branding and run controls for the Python Harness profile. */
		const RUN_MODE_STORAGE_KEY = "rag-harness-run-mode";
		const THINKING_MODE_STORAGE_KEY = "rag-harness-thinking-mode";
		/** Cordis plugin name. */
		const name = "client-ui-rag-citation";
		/** This integration contributes RAG branding and controls through UI slots. */
		const inject = ["slots"];
		function readPreferences() {
			try {
				return {
					runMode: globalThis.localStorage.getItem(RUN_MODE_STORAGE_KEY) === "research" ? "research" : "standard",
					thinkingMode: globalThis.localStorage.getItem(THINKING_MODE_STORAGE_KEY) === "true"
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
				globalThis.localStorage.setItem(RUN_MODE_STORAGE_KEY, preferences.runMode);
				globalThis.localStorage.setItem(THINKING_MODE_STORAGE_KEY, String(preferences.thinkingMode));
			} catch {}
		}
		const renderCitation = (props) => (0, react.createElement)(Citation, props);
		/** Register profile branding, controls, and structured-citation presentation. */
		function apply(ctx) {
			const citationPresentation = { render: renderCitation };
			ctx.effect(() => ctx.reflect.provide("chatCitationPresentation", citationPresentation), "ui-rag-citation: citation presentation service");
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
		}
		//#endregion
		exports.apply = apply;
		exports.inject = inject;
		exports.name = name;
		return module.exports;
	}
});

//# sourceMappingURL=client.js.map