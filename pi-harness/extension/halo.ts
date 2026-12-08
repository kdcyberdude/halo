/**
 * RecallBench extension for pi: registers the episode's MCP servers with pi's built-in MCP support, the `done` tool,
 * the context-window guards and an optional log of every provider request.
 *
 * Environment (set by recall_agent/harness/pi_agent.py for each episode):
 *   PI_HALO_MCP          JSON {server name: streamable-HTTP URL, or a stdio server {command, args, cwd} (the
 *                        Playwright MCP server, pi_agent.playwright_mcp_server)}. Each is registered with pi.registerMcpServer and
 *                        exposure "direct": pi declares its tools to the model as mcp__<server>__<tool> (pi's default,
 *                        "codemode", would hide them behind a code tool). Facts the model needs (the browser is signed
 *                        in, the `recall` CLI) are in the servers' tool descriptions.
 *   PI_HALO_REQUEST_LOG  optional path: each provider request payload is appended to it as one JSON line.
 *   PI_HALO_CONTEXT      the server's context window in tokens (default 32768).
 *   PI_HALO_MAX_RESULT_CHARS  cap on the text of one tool result, bash included (default 16000, about 5-7k tokens).
 *   PI_HALO_SANDBOX_BIN, PI_HALO_SANDBOX_SPEC  pi-harness/bin/sandbox and its policy (JSON): every bash command runs
 *                        under it (Landlock: only the episode's folder and system dirs readable, TCP connect only to
 *                        the episode's sites and the harness API; unrestricted where Landlock is missing).
 *
 * bash: pi's own bash tool (same description and prompt lines) with a spawn hook that gives the command only an
 * allowlisted environment (no provider key, no PI_HALO_* settings, no other *_KEY/_TOKEN/_SECRET) and the sandbox.
 * read, write, edit run inside pi (not sandboxed), so they get the sandbox's paths instead: read under its ro and rw
 * paths, write/edit under rw (minus /dev), symlinks resolved; any other path is refused before the tool runs.
 *
 * Fitting the window: pi's own limits assume a large window (bash keeps up to 50 KB, ~20k tokens; MCP text up to
 * 20 KB) and compaction runs between turns, so one big result could push a request past a 32k window (seen: 25k input
 * + 8192 completion). Each tool result's text is cut to PI_HALO_MAX_RESULT_CHARS with a notice, and a request's
 * max_tokens is lowered so input plus completion fit the window (input estimated from chars, at the chars/token ratio the
 * server's own usage reports for this episode, starting at 2.3, the densest content
 * measured; at least 1024).
 *
 * Images: only the newest tool-result image (browser_take_screenshot) stays in the context; older ones are replaced by
 * a one-line note before each model call (research/browser-control-modality.md).
 *
 * pi builds its own default system prompt (no --system-prompt). Facts only, no strategy hints: done's own
 * description, and the MCP servers' tool descriptions.
 */
import { appendFileSync, realpathSync } from "node:fs";
import { basename, dirname, resolve, sep } from "node:path";

import { convertToLlm, createBashToolDefinition, defineTool, type ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

const TOOL_TIMEOUT_S = 180;
const CONTEXT = Number(process.env.PI_HALO_CONTEXT || 32768);
const MAX_RESULT_CHARS = Number(process.env.PI_HALO_MAX_RESULT_CHARS || 16000);
const CHARS_PER_TOKEN = 2.3;
const MIN_COMPLETION = 1024;

// An image is counted as IMAGE_CHARS (a 1280x800 screenshot is ~640-1000 tokens), not as its base64 text, which would
// swamp the chars/token ratio.
const IMAGE_CHARS = 3000;
const noImages = (k: string, v: unknown) =>
	typeof v === "string" && v.length > 10000 && (v.startsWith("data:image") || k === "data" || k === "image_url")
		? "x".repeat(IMAGE_CHARS) : v;

// the only variables a bash command sees (pi adds its PI_SESSION_*/PI_MODEL/... session variables, kept)
const BASH_ENV = ["PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "USER", "LOGNAME", "SHELL", "RECALL_API",
	"PI_SESSION_ID", "PI_SESSION_FILE", "PI_PROVIDER", "PI_MODEL", "PI_REASONING_LEVEL"];

// the real path of p, also when it does not exist yet (its nearest existing ancestor resolved, the rest appended)
function realPath(p: string): string {
	const rest: string[] = [];
	for (let cur = p; ; cur = dirname(cur)) {
		try {
			return resolve(realpathSync(cur), ...rest.reverse());
		} catch {
			if (dirname(cur) === cur) return p;
			rest.push(basename(cur));
		}
	}
}

function within(p: string, roots: string[]): boolean {
	return roots.some((r) => {
		const root = realPath(r);
		return p === root || p.startsWith(root.endsWith(sep) ? root : root + sep);
	});
}

function shq(s: string): string {
	return `'${s.replace(/'/g, `'\\''`)}'`;
}

export default async function (pi: ExtensionAPI) {
	const sandbox = process.env.PI_HALO_SANDBOX_BIN;
	const spec = process.env.PI_HALO_SANDBOX_SPEC;
	if (spec) {
		const policy = JSON.parse(spec) as { ro?: string[]; rw?: string[] };
		const writable = (policy.rw ?? []).filter((p) => p !== "/dev");
		const readable = [...(policy.ro ?? []), ...writable];
		const cwd = process.cwd();
		pi.on("tool_call", (event) => {
			if (!["read", "write", "edit"].includes(event.toolName)) return undefined;
			const input = event.input as { path?: unknown };
			if (typeof input.path !== "string") return undefined;
			let raw = input.path.replace(/^@/, "");
			if (raw === "~" || raw.startsWith("~/")) raw = (process.env.HOME ?? cwd) + raw.slice(1);
			const p = realPath(resolve(cwd, raw));
			if (!within(p, event.toolName === "read" ? readable : writable))
				return { block: true, reason: `${input.path}: outside the folders this task may use` };
			return undefined;
		});
	}
	pi.registerTool(
		createBashToolDefinition(process.cwd(), {
			spawnHook: ({ command, cwd, env }) => {
				const clean: Record<string, string> = {};
				for (const k of BASH_ENV) if (env[k] !== undefined) clean[k] = env[k] as string;
				if (!sandbox || !spec) return { command, cwd, env: clean };
				return { command: `exec ${shq(sandbox)} /bin/bash -c ${shq(command)}`, cwd, env: { ...clean, HALO_SANDBOX: spec } };
			},
		}) as never,
	);

	pi.on("tool_result", (event) => {
		const blocks = (event.content ?? []) as Array<{ type: string; text?: string }>;
		const total = blocks.reduce((n, b) => n + (b.type === "text" ? (b.text ?? "").length : 0), 0);
		if (total <= MAX_RESULT_CHARS) return undefined;
		let left = MAX_RESULT_CHARS;
		const content = blocks.map((b) => {
			if (b.type !== "text") return b;
			const t = (b.text ?? "").slice(0, Math.max(0, left));
			left -= t.length;
			return { ...b, text: t };
		});
		content.push({ type: "text", text: `\n… [output cut to fit the context window: ${total - MAX_RESULT_CHARS} of ${total} chars not shown]` });
		return { content: content as never };
	});

	// Before each model call: (1) only the newest tool-result image stays in the context; (2) if the request would not
	// leave MIN_FREE tokens of room in the window (input measured at this episode's chars/token, see below), the text
	// of the oldest tool results is replaced by a one-line note, oldest first, never the newest KEEP_RESULTS. pi's own
	// compaction counts new content at 4 chars/token, which undercounts dense tokenizers (Inkling: ~2.95), so without
	// this the prompt could fill the window and leave no room to answer. Same rule for every model; it acts only when
	// the window is really about to overflow.
	const MIN_FREE = 6144;
	const KEEP_RESULTS = 2;
	pi.on("context", (event) => {
		const msgs = event.messages as Array<{ role: string; content?: Array<{ type: string; text?: string }> }>;
		let changed = false;
		const withImg = msgs
			.map((m, i) => (m.role === "toolResult" && (m.content ?? []).some((b) => b.type === "image") ? i : -1))
			.filter((i) => i >= 0);
		for (const i of withImg.slice(0, -1)) {
			const m = msgs[i];
			msgs[i] = {
				...m,
				content: (m.content ?? []).map((b) =>
					b.type === "image" ? { type: "text", text: "[older screenshot removed: only the newest is kept]" } : b,
				),
			};
			changed = true;
		}
		// densest ratio seen (defined below), so the budget errs toward fitting; the last ratio ran ~15% high at Inkling max
		const budget = (CONTEXT - MIN_FREE) * Math.min(charsPerToken, densest);
		const results = msgs.map((m, i) => (m.role === "toolResult" ? i : -1)).filter((i) => i >= 0).slice(0, -KEEP_RESULTS);
		let total = toolsChars + JSON.stringify(msgs, noImages).length;
		for (const i of results) {
			if (total <= budget) break;
			const m = msgs[i];
			const before = JSON.stringify(m, noImages).length;
			if (before < 300) continue;
			msgs[i] = { ...m, content: [{ type: "text", text: "[older tool output removed to fit the context window]" }] };
			total -= before - JSON.stringify(msgs[i]).length;
			changed = true;
		}
		// Last resort, when the old results are gone and it still does not fit (a big new result on top of a big pi
		// compaction summary filled Inkling's 32k window): drop the other kept results, then cut the newest one's text.
		const kept = msgs.map((m, i) => (m.role === "toolResult" ? i : -1)).filter((i) => i >= 0).slice(-KEEP_RESULTS);
		const newest = kept.pop();
		for (const i of kept) {
			if (total <= budget) break;
			const before = JSON.stringify(msgs[i], noImages).length;
			if (before < 300) continue;
			msgs[i] = { ...msgs[i], content: [{ type: "text", text: "[older tool output removed to fit the context window]" }] };
			total -= before - JSON.stringify(msgs[i]).length;
			changed = true;
		}
		if (newest !== undefined && total > budget) {
			let cut = Math.ceil((total - budget) * 1.1);  // JSON escaping makes text a bit longer than its chars
			const content = (msgs[newest].content ?? []).map((b) => {
				if (b.type !== "text" || !b.text || cut <= 0) return b;
				const keep = Math.max(0, b.text.length - cut);
				cut -= b.text.length - keep;
				return { ...b, text: b.text.slice(0, keep) + "\n[rest of this output cut to fit the context window]" };
			});
			msgs[newest] = { ...msgs[newest], content };
			changed = true;
		}
		return changed ? { messages: msgs as never } : undefined;
	});

	// Compaction summary (same for every model). pi's default appends to the previous summary ("preserve all
	// information"), so it only grows, and its input shows just the first 2,000 chars of each tool result (on a web page,
	// mostly navigation). Here, as in Codex / Claude Code / OpenHands: the summary is rewritten from scratch each time
	// from the previous summary plus the new messages (tool results up to 6,000 chars), kept short (max_tokens
	// SUMMARY_MAX, no reasoning requested), and a summary cut at the cap is kept rather than failing the compaction.
	// With settings reserveTokens 12288 / keepRecentTokens 2000 (pi_agent.py) the context after compaction stays well
	// below the next trigger. research/compaction-summary.md.
	// The cap bounds reasoning + text; the prompt keeps the text short. 3072 left 20 of 541 Inkling max summaries with no text
	// at all (all reasoning) and cut 88 more. 8192 is pi's own summary budget and still fits a 32k window with the input.
	const SUMMARY_MAX = 8192;
	const RESULT_CHARS = 6000;
	const SUMMARY_PROMPT = `You write the checkpoint an agent uses to continue a web task after its earlier messages are removed.
Rewrite the checkpoint from scratch (do not append to the previous one). Keep only what is still needed to finish the task:
- the goal and its exact constraints;
- facts already collected (values, IDs, names, URLs, counts) and where they came from;
- actions already performed (so they are not repeated), and their results;
- what remains to be done, and the next step.
Drop page layout, navigation text, and anything superseded or finished. Be brief: at most about 300 words.`;
	// The summary request must fit the window too: when the window guard has kept the live context small by cutting old
	// tool outputs, the messages to summarize can be far larger (seen: 58k tokens at a 32k window, 400 from the server).
	// Tool results are then cut shorter, step by step, and as a last resort only the newest part of the conversation is
	// kept. ~2.5 chars per token is below Inkling's ~2.95, so the estimate errs on the safe side.
	const SUMMARY_INPUT_CHARS = Math.floor((CONTEXT - SUMMARY_MAX - 2048) * 2.5);
	const serialize = (msgs: Array<{ role: string; content?: unknown }>, RESULT_CHARS: number) =>
		msgs.map((m) => {
			const blocks = (Array.isArray(m.content) ? m.content : [{ type: "text", text: String(m.content ?? "") }]) as
				Array<{ type: string; text?: string; name?: string; arguments?: unknown }>;
			const text = blocks.filter((b) => b.type === "text" && b.text).map((b) => b.text).join("\n");
			const calls = blocks.filter((b) => b.type === "toolCall").map((b) => `${b.name}(${JSON.stringify(b.arguments ?? {})})`);
			if (m.role === "toolResult") return `[Tool result]: ${text.length > RESULT_CHARS ? text.slice(0, RESULT_CHARS) + `… [${text.length - RESULT_CHARS} more chars]` : text}`;
			if (m.role === "assistant") return [text && `[Assistant]: ${text}`, calls.length && `[Assistant tool calls]: ${calls.join("; ")}`].filter(Boolean).join("\n");
			return text ? `[${m.role === "user" ? "User" : m.role}]: ${text}` : "";
		}).filter(Boolean).join("\n\n");
	pi.on("session_before_compact", async (event, ctx) => {
		const model = ctx.model;
		if (!model) return undefined;
		const p = event.preparation as {
			messagesToSummarize: never[]; turnPrefixMessages?: never[]; previousSummary?: string;
			firstKeptEntryId: string; tokensBefore: number;
		};
		const msgs = convertToLlm([...p.messagesToSummarize, ...(p.turnPrefixMessages ?? [])]) as Array<{ role: string; content?: unknown }>;
		const prev = p.previousSummary ? `<previous-summary>\n${p.previousSummary}\n</previous-summary>\n\n` : "";
		const room = SUMMARY_INPUT_CHARS - prev.length - SUMMARY_PROMPT.length;
		let conv = "";
		for (const cap of [RESULT_CHARS, 2000, 600, 200]) {
			conv = serialize(msgs, cap);
			if (conv.length <= room) break;
		}
		if (conv.length > room) conv = "[earlier messages cut to fit]\n" + conv.slice(conv.length - room);
		let text = `<conversation>\n${conv}\n</conversation>\n\n` + prev;
		text += SUMMARY_PROMPT;
		try {
			const r = await ctx.modelRegistry.complete(model, {
				systemPrompt: "You summarize an agent's progress on a task into a short checkpoint.",
				messages: [{ role: "user", content: [{ type: "text", text }], timestamp: Date.now() }],
			} as never, { maxTokens: SUMMARY_MAX, signal: event.signal } as never) as {
				content: Array<{ type: string; text?: string }>; stopReason?: string; errorMessage?: string; usage?: unknown;
			};
			if (r.stopReason === "error" || r.stopReason === "aborted") throw new Error(r.errorMessage || r.stopReason);
			let summary = r.content.filter((b) => b.type === "text" && b.text).map((b) => b.text).join("\n").trim();
			if (r.stopReason === "length") {
				summary = summary.slice(0, Math.max(0, summary.lastIndexOf("\n"))) + "\n[checkpoint cut at length cap]";
				console.error("halo: compaction summary hit the length cap; kept the cut summary");
			}
			if (!summary) throw new Error("empty summary");
			return { compaction: { summary, firstKeptEntryId: p.firstKeptEntryId, tokensBefore: p.tokensBefore, usage: r.usage as never } };
		} catch (e) {
			console.error(`halo: compaction failed: ${(e as Error)?.message}`);
			return { cancel: true };
		}
	});

	// chars per token: starts at CHARS_PER_TOKEN (densest content measured, so the first request never overflows), then
	// follows the server's own count: after each reply, the last request's chars / its reported input tokens (prompt +
	// cached), clamped to [2, 6]. A fixed 2.3 overestimated Inkling's input (~2.95 chars/token on these pages) and cut
	// max_tokens to the 1024 floor while ~6k tokens were free, so reasoning-only turns hit the length limit.
	let charsPerToken = CHARS_PER_TOKEN;
	let lastChars = 0;
	let toolsChars = 0;
	// Prompt size for max_tokens. When this request only appends to the one the server last counted (same tools, that
	// request's messages are a prefix of this one's), the size is that request's exact input tokens (from its reply,
	// or an overflow 400's "N tokens from the input messages") plus the appended chars at the densest ratio seen.
	// Otherwise (first request, or pi compaction/elision rewrote the history: summaries are denser and the message
	// list shrinks while chars may still grow) it is chars / densest ratio + 12% + 512 (pi compaction summaries ran denser than anything seen before: 2.73). Chars-only estimates were off both
	// ways at Inkling max (2.6-3.4 chars/token in one episode). With an exact base, max_tokens is also raised back up
	// to PI_HALO_MAX_OUTPUT, undoing pi's own clamp (window - its chars estimate - 4096), which ran ~3k tokens high.
	// Only requests that carry max_tokens are touched (openai-codex requests carry none).
	const MAX_OUT = Number(process.env.PI_HALO_MAX_OUTPUT || 0);
	let densest = Infinity;
	let lastMsgs = "";
	let lastTools = "";
	let base = { tokens: 0, chars: 0, msgs: "", tools: "" };
	pi.on("message_end", (event) => {
		const m = event.message as { role?: string; errorMessage?: string; usage?: { input?: number; cacheRead?: number } };
		if (m.role !== "assistant") return;
		const exact = /([\d,]+) tokens from the input messages/.exec(m.errorMessage ?? "");
		const tokens = exact ? Number(exact[1].replace(/,/g, "")) : (m.usage?.input ?? 0) + (m.usage?.cacheRead ?? 0);
		if (lastChars <= 0 || tokens <= 500) return;
		const ratio = Math.min(6, Math.max(2, lastChars / tokens));
		charsPerToken = ratio;
		densest = Math.min(densest, ratio);
		base = { tokens, chars: lastChars, msgs: lastMsgs, tools: lastTools };
	});

	pi.on("before_provider_request", (event) => {
		const p = event.payload as Record<string, unknown>;
		const key = "max_completion_tokens" in p ? "max_completion_tokens" : "max_tokens";
		const want = Number(p[key] ?? 0);
		lastMsgs = JSON.stringify(p.messages ?? [], noImages);
		lastTools = JSON.stringify(p.tools ?? []);
		lastChars = lastMsgs.length + lastTools.length;
		toolsChars = lastTools.length;
		if (!want) return undefined;
		const ratio = Number.isFinite(densest) ? densest : CHARS_PER_TOKEN;
		const appended = base.tokens > 0 && lastTools === base.tools && lastMsgs.length >= base.msgs.length
			&& lastMsgs.startsWith(base.msgs.slice(0, -1));  // drop the closing "]" of the earlier list
		let room: number;
		if (appended) {
			const delta = (lastChars - base.chars) / ratio;
			room = Math.floor(CONTEXT - base.tokens - delta - (512 + 0.1 * delta));
		} else {
			const est = lastChars / ratio;
			room = Math.floor(CONTEXT - est - (512 + 0.12 * est));
		}
		room = Math.max(MIN_COMPLETION, room);
		const cap = appended && MAX_OUT > want ? Math.min(MAX_OUT, room) : Math.min(want, room);
		return cap !== want ? { ...p, [key]: cap } : undefined;
	});

	const log = process.env.PI_HALO_REQUEST_LOG;
	if (log) {
		pi.on("before_provider_request", (event) => {
			appendFileSync(log, JSON.stringify({ t: Date.now(), payload: event.payload }) + "\n");
		});
	}

	const servers = JSON.parse(process.env.PI_HALO_MCP || "{}") as Record<
		string,
		string | { command: string; args?: string[]; cwd?: string }
	>;
	// Playwright MCP core tools never or almost never called in 172 episodes (Inkling max 64k): hidden with pi's own
	// per-tool exposure setting, to cut the fixed tool prefix. The server itself runs unmodified. browser_handle_dialog
	// stays: while a dialog is open Playwright MCP refuses other actions until it is handled. (pi's unused `edit`:
	// --exclude-tools in pi_agent.py.)
	const BROWSER_HIDDEN = ["browser_drag", "browser_drop", "browser_hover", "browser_emulate_media", "browser_resize",
		"browser_file_upload", "browser_press_key", "browser_navigate_back", "browser_console_messages"];
	for (const [server, entry] of Object.entries(servers)) {
		const transport = typeof entry === "string" ? { url: entry } : entry;
		const toolExposure = server === "browser" ? Object.fromEntries(BROWSER_HIDDEN.map((t) => [t, "hidden"])) : undefined;
		pi.registerMcpServer(server, { ...transport, exposure: "direct", toolExposure, timeout: TOOL_TIMEOUT_S } as never);
	}
}
