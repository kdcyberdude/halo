/**
 * RecallBench extension for pi: registers the episode's MCP servers with pi's built-in MCP support, the `done` tool,
 * the context-window guards and an optional log of every provider request.
 *
 * Environment (set by recall_agent/harness/pi_agent.py for each episode):
 *   PI_HALO_MCP          JSON {server name: streamable-HTTP URL}. Each is registered with pi.registerMcpServer and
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
 *
 * Fitting the window: pi's own limits assume a large window (bash keeps up to 50 KB, ~20k tokens; MCP text up to
 * 20 KB) and compaction runs between turns, so one big result could push a request past a 32k window (seen: 25k input
 * + 8192 completion). Each tool result's text is cut to PI_HALO_MAX_RESULT_CHARS with a notice, and a request's
 * max_tokens is lowered so input plus completion fit the window (estimated at 2.3 chars per token, the densest content
 * measured; at least 1024).
 *
 * Images: only the newest tool-result image (browser_take_screenshot) stays in the context; older ones are replaced by
 * a one-line note before each model call (research/browser-control-modality.md).
 *
 * pi builds its own default system prompt (no --system-prompt). Facts only, no strategy hints: done's own
 * description, and the MCP servers' tool descriptions.
 */
import { appendFileSync } from "node:fs";

import { createBashToolDefinition, defineTool, type ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { StringEnum } from "@earendil-works/pi-ai";
import { Type } from "typebox";

const TOOL_TIMEOUT_S = 180;
const CONTEXT = Number(process.env.PI_HALO_CONTEXT || 32768);
const MAX_RESULT_CHARS = Number(process.env.PI_HALO_MAX_RESULT_CHARS || 16000);
const CHARS_PER_TOKEN = 2.3;
const MIN_COMPLETION = 1024;

function payloadChars(payload: { messages?: unknown; tools?: unknown }): number {
	return JSON.stringify(payload.messages ?? []).length + JSON.stringify(payload.tools ?? []).length;
}

const doneTool = defineTool({
	name: "done",
	label: "Done",
	description:
		"End the task: call done when the task is finished. `status` is \"success\" when the task was done or the " +
		"question answered, \"infeasible\" when it cannot be done as stated (then change nothing, and give the reason " +
		"in `answer`). `answer` is the reply to the user: the answer if the task asked a question (text, a number, or a " +
		"list of values), otherwise one line saying what was done or why it could not be done.",
	promptSnippet: "End the task and give the reply to the user",
	parameters: Type.Object({
		status: Type.Optional(StringEnum(["success", "infeasible"] as const)),
		answer: Type.Optional(
			Type.Union([Type.String(), Type.Number(), Type.Array(Type.Union([Type.String(), Type.Number()]))]),
		),
	}),
	async execute(_toolCallId, params) {
		return { content: [{ type: "text", text: "episode finished" }], details: params, terminate: true };
	},
});

// the only variables a bash command sees (pi adds its PI_SESSION_*/PI_MODEL/... session variables, kept)
const BASH_ENV = ["PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "USER", "LOGNAME", "SHELL", "RECALL_API",
	"PI_SESSION_ID", "PI_SESSION_FILE", "PI_PROVIDER", "PI_MODEL", "PI_REASONING_LEVEL"];

function shq(s: string): string {
	return `'${s.replace(/'/g, `'\\''`)}'`;
}

export default async function (pi: ExtensionAPI) {
	pi.registerTool(doneTool);

	const sandbox = process.env.PI_HALO_SANDBOX_BIN;
	const spec = process.env.PI_HALO_SANDBOX_SPEC;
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

	// only the newest tool-result image stays in the context
	pi.on("context", (event) => {
		const msgs = event.messages as Array<{ role: string; content?: Array<{ type: string }> }>;
		const withImg = msgs
			.map((m, i) => (m.role === "toolResult" && (m.content ?? []).some((b) => b.type === "image") ? i : -1))
			.filter((i) => i >= 0);
		if (withImg.length < 2) return undefined;
		for (const i of withImg.slice(0, -1)) {
			const m = msgs[i];
			msgs[i] = {
				...m,
				content: (m.content ?? []).map((b) =>
					b.type === "image" ? { type: "text", text: "[older screenshot removed: only the newest is kept]" } : b,
				),
			};
		}
		return { messages: msgs as never };
	});

	pi.on("before_provider_request", (event) => {
		const p = event.payload as Record<string, unknown>;
		const key = "max_completion_tokens" in p ? "max_completion_tokens" : "max_tokens";
		const want = Number(p[key] ?? 0);
		const room = Math.max(MIN_COMPLETION, Math.floor(CONTEXT - payloadChars(p as never) / CHARS_PER_TOKEN) - 64);
		if (want && want > room) return { ...p, [key]: room };
		return undefined;
	});

	const log = process.env.PI_HALO_REQUEST_LOG;
	if (log) {
		pi.on("before_provider_request", (event) => {
			appendFileSync(log, JSON.stringify({ t: Date.now(), payload: event.payload }) + "\n");
		});
	}

	const servers = JSON.parse(process.env.PI_HALO_MCP || "{}") as Record<string, string>;
	for (const [server, url] of Object.entries(servers)) {
		pi.registerMcpServer(server, { url, exposure: "direct", timeout: TOOL_TIMEOUT_S });
	}
}
