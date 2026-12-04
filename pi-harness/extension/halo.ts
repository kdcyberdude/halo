/**
 * RecallBench extension for pi: the episode's MCP tools under their own names, the `done` tool, and an optional
 * log of every provider request.
 *
 * Environment (set by recall_agent/harness/pi_agent.py for each episode):
 *   PI_HALO_MCP          JSON {server name: streamable-HTTP URL}. Every tool a server lists is registered under the
 *                        name the server gives it (browser_click, recall_replay, ...), not pi's mcp__<server>__<tool>,
 *                        so trajectories use the same tool names as the Python harness and the design doc.
 *   PI_HALO_REQUEST_LOG  optional path: each provider request payload is appended to it as one JSON line.
 *   PI_HALO_CONTEXT      the server's context window in tokens (default 32768).
 *   PI_HALO_MAX_RESULT_CHARS  cap on the text of one tool result, bash included (default 16000, about 5-7k tokens).
 *
 * Fitting the window: pi's own limits assume a large window (bash keeps up to 50 KB, ~20k tokens) and compaction runs
 * between turns, so one big result could push a request past a 32k window (seen: 25k input + 8192 completion). Each
 * tool result's text is cut to PI_HALO_MAX_RESULT_CHARS with a notice, and a request's max_tokens is lowered so input
 * plus completion fit the window (estimated at 2.3 chars per token, the densest content measured; at least 1024).
 *
 * MCP goes through pi's own client (@earendil-works/pi-mcp); only the naming differs from pi's built-in MCP support.
 *
 * pi builds its own default system prompt (no --system-prompt). The facts the model needs are given the standard way,
 * on the tools: a promptSnippet (one line in the prompt's <tools> section: the first sentence of the tool's
 * description) and promptGuidelines (bullets in <rules>) for done, the browser and the `recall` CLI. Facts only, no
 * strategy hints.
 */
import { appendFileSync } from "node:fs";

import { defineTool, type ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { McpClient, normalizeMcpInputSchema, StreamableHttpTransport } from "@earendil-works/pi-mcp";
import { StringEnum } from "@earendil-works/pi-ai";
import { Type } from "typebox";

const TOOL_TIMEOUT_MS = 180_000;
const CONTEXT = Number(process.env.PI_HALO_CONTEXT || 32768);
const MAX_RESULT_CHARS = Number(process.env.PI_HALO_MAX_RESULT_CHARS || 16000);
const CHARS_PER_TOKEN = 2.3;
const MIN_COMPLETION = 1024;

function payloadChars(payload: { messages?: unknown; tools?: unknown }): number {
	return JSON.stringify(payload.messages ?? []).length + JSON.stringify(payload.tools ?? []).length;
}

// <rules> bullets, keyed by the tool that carries them (each names the tools it is about, as pi asks)
const GUIDELINES: Record<string, string[]> = {
	done: [
		"Call done when the task is finished. If the task asks a question, put the answer in done's `answer`.",
		'If the task cannot be done as stated, change nothing and call done with status "infeasible" and the reason in `answer`.',
	],
	browser_navigate: ["The browser used by the browser_* tools is already signed in to the task's sites."],
	recall_lookup: [
		"In bash, the `recall` command uses the browser's signed-in session: `recall lookup` and `recall replay` do what " +
			"recall_lookup and recall_replay do, `recall fetch URL` sends any request from the open tab (`recall --help`).",
	],
};

function snippet(description: string): string {
	const first = description.trim().match(/^.*?[.!?](\s|$)/);
	return (first ? first[0] : description).trim();
}

const doneTool = defineTool({
	name: "done",
	label: "Done",
	description:
		"End the task. `status` is \"success\" when the task was done or the question answered, \"infeasible\" when it " +
		"cannot be done as stated. `answer` is the reply to the user: the answer if the task asked a question (text, a " +
		"number, or a list of values), otherwise one line saying what was done or why it could not be done.",
	promptSnippet: "End the task and give the reply to the user",
	promptGuidelines: GUIDELINES.done,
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

function textOf(result: { content?: Array<{ type: string; text?: string }> }): string {
	return (result.content ?? [])
		.filter((b) => b.type === "text")
		.map((b) => b.text ?? "")
		.join("\n");
}

export default async function (pi: ExtensionAPI) {
	pi.registerTool(doneTool);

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
	const clients: McpClient[] = [];
	for (const [server, url] of Object.entries(servers)) {
		const client = new McpClient({ name: "pi-halo", version: "1" });
		await client.connect(new StreamableHttpTransport({ url, openGetStream: false }));
		clients.push(client);
		for (const tool of await client.listTools()) {
			pi.registerTool({
				name: tool.name,
				label: `${server}/${tool.name}`,
				description: tool.description?.trim() || tool.name,
				promptSnippet: snippet(tool.description || tool.name),
				...(GUIDELINES[tool.name] ? { promptGuidelines: GUIDELINES[tool.name] } : {}),
				parameters: normalizeMcpInputSchema(tool.inputSchema as Record<string, unknown>) as never,
				...(tool.annotations ? { annotations: tool.annotations as never } : {}),
				async execute(_toolCallId, params, signal) {
					const result = await client.callTool(tool.name, (params ?? {}) as Record<string, unknown>, {
						signal,
						timeoutMs: TOOL_TIMEOUT_MS,
					});
					const text = textOf(result as never) || (result.isError ? `error: ${tool.name} failed` : "");
					// images (browser_take_screenshot) go to the model as image content; pi's openai-completions
					// provider sends them in a user message right after the tool results
					const images = ((result.content ?? []) as Array<{ type: string; data?: string; mimeType?: string }>)
						.filter((b) => b.type === "image" && b.data)
						.map((b) => ({ type: "image" as const, data: b.data as string, mimeType: b.mimeType || "image/png" }));
					return {
						content: [...images, { type: "text" as const, text }],
						details: { server, tool: tool.name },
						...(result.isError ? { isError: true } : {}),
					};
				},
			});
		}
	}
	pi.on("session_shutdown", async () => {
		await Promise.allSettled(clients.map((c) => c.close()));
	});
}
